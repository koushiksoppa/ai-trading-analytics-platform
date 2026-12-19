"""DalalOS REST client (httpx) for company profile, financials and shareholding.

* Bearer authentication; the key is only ever placed in the Authorization header. It is
  never logged, never part of an exception message, and never part of a cache key or file.
* Explicit timeouts (``DALALOS_TIMEOUT_SECONDS``, default 15 s).
* 400/401/402/403/404/409/429 map to typed errors. Only 429 is retried, and only when the
  server sends ``Retry-After`` (capped); other errors are never retried, to conserve credits.
* Every response must match the documented envelope; anything else is a ``MalformedResponseError``.
* Successful responses are cached (see ``cache.py``); failures are not.
"""

import json
import logging
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable
from urllib.parse import quote

import httpx
from pydantic import SecretStr

from qtap.fundamentals import exceptions as E
from qtap.fundamentals.cache import ResponseCache, cache_key
from qtap.fundamentals.models import (CompanyProfile, Envelope, Financials, ResponseMeta, Shareholding,
                                      parse_envelope)

logger = logging.getLogger("qtap.fundamentals")

# documented values and defaults of GET /stocks/{q}/financials
PERIOD_TYPES = ("quarterly", "half_yearly", "annual")
STATEMENT_TYPES = ("auto", "consolidated", "standalone")
DEFAULT_PERIOD_TYPE, DEFAULT_STATEMENT_TYPE = "quarterly", "auto"
CREDITS_HEADER = "X-DalalOS-Credits-Charged"
_SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9&\-]{0,19}$")
_MAX_SERVER_MESSAGE = 300


def normalise_symbol(symbol: str) -> str:
    """'tcs', 'TCS.NS' or 'TCS' -> 'TCS'. Indices (^NSEI) and odd strings are refused."""
    s = (symbol or "").strip().upper()
    for suffix in (".NS", ".BO"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    if not _SYMBOL_RE.match(s):
        raise E.BadRequestError(f"{symbol!r} is not an NSE equity symbol (letters, digits, '&' or '-').")
    return s


def _retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
        return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return None


class DalalOSClient:
    def __init__(self, api_key: str | SecretStr, base_url: str = "https://mcp.dalalos.in/v1",
                 timeout_seconds: float = 15.0, cache: ResponseCache | None = None,
                 transport: httpx.BaseTransport | None = None, sleep: Callable[[float], None] = time.sleep,
                 max_rate_limit_retries: int = 1, max_retry_after_seconds: float = 30.0):
        key = api_key.get_secret_value() if isinstance(api_key, SecretStr) else (api_key or "")
        key = key.strip()
        if not key:
            raise E.DalalOSNotConfiguredError("DalalOS is not configured: set DALALOS_API_KEY.")
        if not base_url.startswith("https://"):
            raise E.DalalOSNotConfiguredError("DALALOS_BASE_URL must be an https:// URL.")
        self._key = key
        self.base_url = base_url.rstrip("/")
        self.timeout = httpx.Timeout(timeout_seconds)
        self.cache = cache if cache is not None else ResponseCache(0)
        self._sleep = sleep
        self.max_rate_limit_retries = max(0, int(max_rate_limit_retries))
        self.max_retry_after_seconds = max_retry_after_seconds
        self._http = httpx.Client(base_url=self.base_url, timeout=self.timeout, transport=transport,
                                  headers={"Accept": "application/json", "User-Agent": "qtap-fundamentals"})

    @classmethod
    def from_settings(cls, settings=None, **kwargs) -> "DalalOSClient":
        from qtap.settings import get_settings

        settings = settings or get_settings()
        if settings.dalalos_config_error:
            raise E.DalalOSNotConfiguredError(settings.dalalos_config_error)
        kwargs.setdefault("cache", ResponseCache(settings.dalalos_cache_ttl_hours * 3600, settings.dalalos_cache_dir))
        return cls(settings.dalalos_api_key_value(), settings.dalalos_base_url, settings.dalalos_timeout_seconds,
                   **kwargs)

    def __repr__(self) -> str:  # never show the key
        return f"DalalOSClient(base_url={self.base_url!r}, timeout={self.timeout.read}s)"

    def close(self) -> None:
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -------------------------------------------------------------- public endpoints
    def profile(self, symbol: str) -> CompanyProfile:
        path = f"/stocks/{quote(normalise_symbol(symbol), safe='')}/profile"
        env, meta = self._get(path, {})
        return CompanyProfile.from_response(env.data, meta)

    def financials(self, symbol: str, period_type: str = DEFAULT_PERIOD_TYPE,
                   statement_type: str = DEFAULT_STATEMENT_TYPE, limit: int | None = None,
                   require_scope_match: bool = False) -> Financials:
        """Financial statements: ``period_type`` quarterly | half_yearly | annual and
        ``statement_type`` auto | consolidated | standalone (DalalOS defaults: quarterly, auto).

        Quarterly periods carry the P&L; balance sheets are generally filed half-yearly and cash
        flow comes with annual data, so a quarterly period may have no balance sheet. With
        ``auto`` DalalOS picks the statement type and reports it as the served scope. Each
        statement type is requested, cached and returned separately.

        ``require_scope_match=True`` raises ``StatementScopeMismatchError`` when DalalOS serves a
        different statement type than an explicit consolidated/standalone request; otherwise the
        mismatch is reported on the result.
        """
        statement_type = (statement_type or "").strip().lower()
        if statement_type not in STATEMENT_TYPES:
            raise E.BadRequestError(f"statement_type must be one of {', '.join(STATEMENT_TYPES)}.")
        period_type = (period_type or "").strip().lower()
        if period_type not in PERIOD_TYPES:
            raise E.BadRequestError(f"period_type must be one of {', '.join(PERIOD_TYPES)}.")
        params: dict[str, Any] = {"period_type": period_type, "statement_type": statement_type}
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise E.BadRequestError("limit must be a positive integer.")
            params["limit"] = limit
        path = f"/stocks/{quote(normalise_symbol(symbol), safe='')}/financials"
        env, meta = self._get(path, params)
        result = Financials.from_response(env.data, meta, statement_type, period_type)
        if result.scope_mismatch:
            logger.warning("DalalOS served %s statements for a %s request (%s)", result.served_statement_type,
                           statement_type, path)
            if require_scope_match:
                raise E.StatementScopeMismatchError(
                    f"Requested {statement_type} statements but DalalOS served {result.served_statement_type}"
                    + (f" ({result.statement_scope.reason})" if result.statement_scope.reason else "") + ".")
        return result

    def shareholding(self, symbol: str, limit: int | None = None) -> Shareholding:
        params: dict[str, Any] = {}
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise E.BadRequestError("limit must be a positive integer.")
            params["limit"] = limit
        path = f"/stocks/{quote(normalise_symbol(symbol), safe='')}/shareholding"
        env, meta = self._get(path, params)
        return Shareholding.from_response(env.data, meta)

    # -------------------------------------------------------------- transport
    def _get(self, path: str, params: dict) -> tuple[Envelope, ResponseMeta]:
        key = cache_key(path, params)
        cached = self.cache.get(key)
        if cached is not None:
            env = parse_envelope(cached["body"])
            logger.debug("DalalOS cache hit %s", path)
            return env, ResponseMeta.from_envelope(env, path, from_cache=True, fetched_at=cached.get("fetched_at"))

        response = self._request(path, params)
        try:
            body = response.json()
        except (ValueError, json.JSONDecodeError):
            raise E.MalformedResponseError(f"DalalOS returned a non-JSON response for {path}.",
                                           status_code=response.status_code) from None
        env = parse_envelope(body)
        if env.status != "success":
            raise E.MalformedResponseError(f"DalalOS returned HTTP {response.status_code} with an error envelope "
                                           f"for {path}.", status_code=response.status_code,
                                           reason_code=env.reason_code)
        fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        credits = response.headers.get(CREDITS_HEADER)
        self.cache.set(key, {"body": body, "fetched_at": fetched_at})
        return env, ResponseMeta.from_envelope(env, path, credits_charged=credits, fetched_at=fetched_at)

    def _request(self, path: str, params: dict) -> httpx.Response:
        attempts = 0
        while True:
            attempts += 1
            try:
                response = self._http.get(path, params=params, headers={"Authorization": f"Bearer {self._key}"})
            except httpx.TimeoutException:
                raise E.DalalOSTimeoutError(
                    f"DalalOS did not respond within {self.timeout.read:g} s ({path}).") from None
            except httpx.TransportError as exc:
                raise E.DalalOSConnectionError(
                    f"Could not reach DalalOS ({type(exc).__name__}) for {path}.") from None
            logger.debug("DalalOS GET %s -> HTTP %s", path, response.status_code)
            if response.status_code < 400:
                return response
            error = self._error_for(response, path)
            if (isinstance(error, E.RateLimitError) and error.retry_after is not None
                    and attempts <= self.max_rate_limit_retries
                    and error.retry_after <= self.max_retry_after_seconds):
                logger.info("DalalOS rate limited; retrying %s after %.1f s", path, error.retry_after)
                self._sleep(error.retry_after)
                continue
            raise error

    def _error_for(self, response: httpx.Response, path: str) -> E.DalalOSError:
        status = response.status_code
        reason_code = server_message = None
        try:
            body = response.json()
            if isinstance(body, dict):
                reason_code = body.get("reason_code") if isinstance(body.get("reason_code"), str) else None
                server_message = body.get("error") if isinstance(body.get("error"), str) else None
        except ValueError:
            pass
        cls = E.STATUS_ERRORS.get(status) or (E.ServerError if status >= 500 else E.DalalOSError)
        guidance = E.GUIDANCE.get(status, f"DalalOS returned HTTP {status}.")
        message = f"{guidance} ({path}"
        message += f", reason: {reason_code}" if reason_code else ""
        message += ")"
        if server_message:
            message += f" Server said: {server_message[:_MAX_SERVER_MESSAGE]}"
        retry_after = _retry_after_seconds(response.headers.get("Retry-After")) if status == 429 else None
        if status == 429 and retry_after is not None:
            message += f" Retry after {retry_after:g} s."
        return cls(E.redact(message, self._key), status_code=status, reason_code=reason_code,
                   retry_after=retry_after)
