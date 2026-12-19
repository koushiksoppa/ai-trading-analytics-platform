"""Typed DalalOS API errors with messages that are safe to show and log.

Every error carries the HTTP status and DalalOS ``reason_code`` when known. Messages are
built by this package (plus a truncated server ``error`` string) and are passed through
``redact`` so an API key can never appear in an exception, log line or traceback text.
"""

REDACTED = "[REDACTED]"


def redact(text: object, secret: str | None) -> str:
    """``text`` as a string with every occurrence of ``secret`` removed."""
    s = str(text)
    return s.replace(secret, REDACTED) if secret else s


class DalalOSError(Exception):
    """Base class. ``str(exc)`` is safe to display."""

    status_code: int | None = None

    def __init__(self, message: str, *, status_code: int | None = None, reason_code: str | None = None,
                 retry_after: float | None = None):
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        self.reason_code = reason_code
        self.retry_after = retry_after

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(status_code={self.status_code!r}, reason_code={self.reason_code!r}, "
                f"message={self.message!r})")


class DalalOSNotConfiguredError(DalalOSError):
    """No usable API key or base URL."""


class BadRequestError(DalalOSError):
    status_code = 400


class AuthenticationError(DalalOSError):
    status_code = 401


class QuotaExceededError(DalalOSError):
    """402: the account's API credits are used up."""
    status_code = 402


class PermissionDeniedError(DalalOSError):
    """403: the plan does not include this route, or the account is suspended."""
    status_code = 403


class NotFoundError(DalalOSError):
    """404: the symbol resolves to no company."""
    status_code = 404


class ConflictError(DalalOSError):
    """409: e.g. a pinned snapshot was replaced."""
    status_code = 409


class RateLimitError(DalalOSError):
    """429: rate or concurrency limit; ``retry_after`` holds the server's Retry-After, if sent."""
    status_code = 429


class ServerError(DalalOSError):
    """5xx from DalalOS."""


class DalalOSTimeoutError(DalalOSError):
    """The request exceeded the configured timeout."""


class DalalOSConnectionError(DalalOSError):
    """DalalOS could not be reached."""


class MalformedResponseError(DalalOSError):
    """The response was not JSON or did not match the documented envelope."""


class StatementScopeMismatchError(DalalOSError):
    """Financials were served for a different statement type than requested."""


STATUS_ERRORS: dict[int, type[DalalOSError]] = {
    400: BadRequestError, 401: AuthenticationError, 402: QuotaExceededError, 403: PermissionDeniedError,
    404: NotFoundError, 409: ConflictError, 429: RateLimitError,
}

GUIDANCE = {
    400: "DalalOS rejected the request parameters.",
    401: "DalalOS rejected the API key. Check DALALOS_API_KEY.",
    402: "The DalalOS account has no API credits left. Top up or wait for the quota to reset.",
    403: "The DalalOS plan does not allow this request, or the account is suspended.",
    404: "DalalOS has no company for this symbol.",
    409: "DalalOS reported a conflict (for example a replaced snapshot). Request the data again.",
    429: "DalalOS rate limit reached. Wait before sending more requests.",
}
