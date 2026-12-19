"""DalalOS response envelope and validated models for profile, financials and shareholding.

Field paths follow the DalalOS REST docs (https://dalalos.in/docs/rest-api) and the field
structure observed in the TCS smoke test. Rules:

* Metadata (source, stale, data_age_seconds, cached_at, as_of, freshness, reason_code) is kept.
* Missing figures stay ``None``; nothing is replaced with zero. A value whose shape is not a
  plain number is reported as *unresolved*, not coerced.
* Units come only from the response's ``definitions`` block (``definitions[section][field]
  .unit``). No unit is assumed; an absent definition gives ``unit=None`` / kind ``unknown``.
* Requested vs served statement scope is kept, so consolidated and standalone data never mix
  silently.
* Every model keeps the raw payload (``raw``) so fields not modelled here are not lost.

Unresolved (see docs/FUNDAMENTALS.md): the value types inside ``income`` / ``balance_sheet``
/ ``ratios``, the unit vocabulary used in ``definitions``, and the type and unit of
``identity.face_value``. Banks and NBFCs use company-specific schemas, so field names in
``income`` / ``balance_sheet`` differ by company; a field that is not reported is ``missing``.
"""

import math
import re
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from qtap.fundamentals.exceptions import MalformedResponseError


# ------------------------------------------------------------------ helpers
def number_or_none(value: Any) -> tuple[float | None, str]:
    """(value, status) with status 'ok', 'missing' or 'unresolved'. Never turns missing into 0."""
    if value is None:
        return None, "missing"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, "unresolved"
    try:
        number = float(value)  # an int too large for a float raises OverflowError
    except OverflowError:
        return None, "unresolved"
    if not math.isfinite(number):
        return None, "unresolved"
    return number, "ok"


def parse_date(value: Any) -> date | None:
    if isinstance(value, str):
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None
    return None


def parse_datetime(value: Any) -> datetime | None:
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


# ------------------------------------------------------------------ envelope
class Envelope(BaseModel):
    """The documented DalalOS JSON envelope (success or error)."""

    model_config = ConfigDict(extra="allow")

    status: Literal["success", "error"]
    data: Any = None
    source: str | None = None
    cached_at: str | None = None
    stale: bool | None = None
    error: str | None = None
    reason_code: str | None = None
    data_age_seconds: float | None = None
    as_of: str | None = None
    freshness: dict | None = None

    @property
    def no_data(self) -> bool:
        """A 200 with reason_code 'no_data' is an empty result, not an error."""
        return self.status == "success" and self.reason_code == "no_data"

    @model_validator(mode="after")
    def _success_has_data(self):
        if self.status == "success" and not self.no_data and not isinstance(self.data, dict):
            raise ValueError("a success envelope must carry a 'data' object")
        return self


def parse_envelope(payload: Any) -> Envelope:
    try:
        return Envelope.model_validate(payload)
    except Exception as exc:  # noqa: BLE001 - pydantic errors become one safe, typed error
        raise MalformedResponseError(
            "DalalOS returned a response that does not match the documented envelope "
            f"({type(exc).__name__}).") from None


class ResponseMeta(BaseModel):
    """Provenance and freshness of one response, as reported by DalalOS (plus fetch details)."""

    endpoint: str
    source: str | None = None
    stale: bool | None = None
    data_age_seconds: float | None = None
    cached_at: str | None = None
    as_of: str | None = None
    freshness: dict | None = None
    reason_code: str | None = None
    no_data: bool = False
    credits_charged: str | None = None    # X-DalalOS-Credits-Charged on the original fetch
    from_cache: bool = False              # served from QTAP's local cache (no credits used)
    fetched_at: str | None = None         # when QTAP received it (ISO, UTC)

    @classmethod
    def from_envelope(cls, env: Envelope, endpoint: str, **extra) -> "ResponseMeta":
        return cls(endpoint=endpoint, source=env.source, stale=env.stale, data_age_seconds=env.data_age_seconds,
                   cached_at=env.cached_at, as_of=env.as_of, freshness=env.freshness, reason_code=env.reason_code,
                   no_data=env.no_data, **extra)


# ------------------------------------------------------------------ units and figures
class UnitInfo(BaseModel):
    """A field's unit exactly as DalalOS defines it, plus a coarse classification."""

    section: str
    field: str
    unit: str | None = None          # raw text from definitions; None = not defined in the response
    measure: str | None = None
    basis: str | None = None
    kind: str = "unknown"            # currency | fraction | percent | per_share | count | unrecognised | unknown
    scale: str | None = None         # only when the unit text names one (crore, lakh, million, ...)


_SCALES = ("crore", "lakh", "thousand", "million", "billion")


def classify_unit(unit: str | None) -> tuple[str, str | None]:
    """(kind, scale) from a unit string. Never invents a scale that the text does not state."""
    if not unit:
        return "unknown", None
    u = unit.strip().lower()
    words = set(re.findall(r"[a-z]+", u))
    scale = next((s for s in _SCALES if s in words), None)
    if "per share" in u or "per_share" in u:
        return "per_share", scale
    if words & {"inr", "rs", "rupee", "rupees"} or "₹" in u:
        return "currency", scale
    if "fraction" in u:
        return "fraction", scale
    if "percent" in u or "%" in u or u in ("pct", "pp"):
        return "percent", scale
    if u in ("shares", "count", "number"):
        return "count", scale
    return "unrecognised", scale


def unit_from_definitions(definitions: dict, section: str, field: str) -> UnitInfo:
    entry = _dict(_dict(definitions).get(section)).get(field)
    entry = _dict(entry)
    unit = _str(entry.get("unit"))
    kind, scale = classify_unit(unit)
    return UnitInfo(section=section, field=field, unit=unit, measure=_str(entry.get("measure")),
                    basis=_str(entry.get("basis")), kind=kind, scale=scale)


class Figure(BaseModel):
    """One reported figure with its unit. ``status`` is ok, missing or unresolved."""

    period_end: date | None
    section: str
    field: str
    value: float | None
    status: str
    unit: UnitInfo
    raw: Any = None


# ------------------------------------------------------------------ profile
class CompanyProfile(BaseModel):
    meta: ResponseMeta
    isin: str | None = None
    name: str | None = None
    nse_symbol: str | None = None
    bse_code: Any = None
    sector: str | None = None
    industry: str | None = None
    company_type: str | None = None
    face_value: Any = None                 # unresolved: type and unit not documented
    listing_date: date | None = None
    market_currency: str | None = None
    fundamentals_statement_type: str | None = None
    fundamentals_period_type: str | None = None
    latest_period_end: date | None = None
    latest_fiscal_label: str | None = None
    identity: dict = Field(default_factory=dict)
    market: dict = Field(default_factory=dict)
    fundamentals: dict = Field(default_factory=dict)
    raw: dict = Field(default_factory=dict)

    @classmethod
    def from_response(cls, data: Any, meta: ResponseMeta) -> "CompanyProfile":
        data = _dict(data)
        identity, market, fundamentals = _dict(data.get("identity")), _dict(data.get("market")), \
            _dict(data.get("fundamentals"))
        return cls(meta=meta, isin=_str(identity.get("isin")), name=_str(identity.get("name")),
                   nse_symbol=_str(identity.get("nse_symbol")), bse_code=identity.get("bse_code"),
                   sector=_str(identity.get("sector")), industry=_str(identity.get("industry")),
                   company_type=_str(identity.get("company_type")), face_value=identity.get("face_value"),
                   listing_date=parse_date(identity.get("listing_date")),
                   market_currency=_str(market.get("currency")),
                   fundamentals_statement_type=_str(fundamentals.get("statement_type")),
                   fundamentals_period_type=_str(fundamentals.get("period_type")),
                   latest_period_end=parse_date(fundamentals.get("latest_period_end")),
                   latest_fiscal_label=_str(fundamentals.get("latest_fiscal_label")),
                   identity=identity, market=market, fundamentals=fundamentals, raw=data)


# ------------------------------------------------------------------ financials
class StatementScope(BaseModel):
    requested: str | None = None
    served: str | None = None
    reason: str | None = None
    consolidated_latest: Any = None
    standalone_latest: Any = None


class FinancialPeriod(BaseModel):
    period_end: date | None = None
    period_start: date | None = None
    fiscal_label: str | None = None
    statement_type: str | None = None
    months: Any = None
    audited: Any = None
    filed_at: str | None = None
    source: str | None = None
    source_document_url: str | None = None
    balance_sheet_available: bool | None = None
    cash_flow_available: bool | None = None
    income: dict = Field(default_factory=dict)
    balance_sheet: dict | None = None
    ratios: dict = Field(default_factory=dict)
    raw: dict = Field(default_factory=dict)

    @classmethod
    def from_raw(cls, p: Any) -> "FinancialPeriod":
        p = _dict(p)
        bs = p.get("balance_sheet")
        return cls(period_end=parse_date(p.get("period_end")), period_start=parse_date(p.get("period_start")),
                   fiscal_label=_str(p.get("fiscal_label")), statement_type=_str(p.get("statement_type")),
                   months=p.get("months"), audited=p.get("audited"), filed_at=_str(p.get("filed_at")),
                   source=_str(p.get("source")), source_document_url=_str(p.get("source_document_url")),
                   balance_sheet_available=p.get("balance_sheet_available")
                   if isinstance(p.get("balance_sheet_available"), bool) else None,
                   cash_flow_available=p.get("cash_flow_available")
                   if isinstance(p.get("cash_flow_available"), bool) else None,
                   income=_dict(p.get("income")), balance_sheet=bs if isinstance(bs, dict) else None,
                   ratios=_dict(p.get("ratios")), raw=p)


class Financials(BaseModel):
    meta: ResponseMeta
    requested_statement_type: str
    requested_period_type: str
    isin: str | None = None
    name: str | None = None
    nse_symbol: str | None = None
    statement_type: str | None = None
    period_type: str | None = None
    currency: str | None = None
    statement_scope: StatementScope = Field(default_factory=StatementScope)
    periods: list[FinancialPeriod] = Field(default_factory=list)
    ttm: dict = Field(default_factory=dict)
    definitions: dict = Field(default_factory=dict)
    total_rows: int | None = None
    returned_rows: int | None = None
    truncated: bool | None = None
    raw: dict = Field(default_factory=dict)

    @classmethod
    def from_response(cls, data: Any, meta: ResponseMeta, requested_statement_type: str,
                      requested_period_type: str) -> "Financials":
        data = _dict(data)
        scope = _dict(data.get("statement_scope"))
        periods = data.get("periods") if isinstance(data.get("periods"), list) else []
        return cls(meta=meta, requested_statement_type=requested_statement_type,
                   requested_period_type=requested_period_type, isin=_str(data.get("isin")),
                   name=_str(data.get("name")), nse_symbol=_str(data.get("nse_symbol")),
                   statement_type=_str(data.get("statement_type")), period_type=_str(data.get("period_type")),
                   currency=_str(data.get("currency")),
                   statement_scope=StatementScope(requested=_str(scope.get("requested")),
                                                  served=_str(scope.get("served")),
                                                  reason=_str(scope.get("reason")),
                                                  consolidated_latest=scope.get("consolidated_latest"),
                                                  standalone_latest=scope.get("standalone_latest")),
                   periods=[FinancialPeriod.from_raw(p) for p in periods], ttm=_dict(data.get("ttm")),
                   definitions=_dict(data.get("definitions")),
                   total_rows=data.get("total_rows") if isinstance(data.get("total_rows"), int) else None,
                   returned_rows=data.get("returned_rows") if isinstance(data.get("returned_rows"), int) else None,
                   truncated=data.get("truncated") if isinstance(data.get("truncated"), bool) else None, raw=data)

    # -------------------------------------------------------------- statement scope
    @property
    def served_statement_type(self) -> str | None:
        """What DalalOS says it served: statement_scope.served, else the top-level statement_type."""
        return self.statement_scope.served or self.statement_type

    @property
    def scope_mismatch(self) -> bool:
        """True when an explicit consolidated/standalone request was served with the other type.

        An ``auto`` request lets DalalOS choose, so it never mismatches; the choice is in
        ``served_statement_type``.
        """
        served = self.served_statement_type
        return (self.requested_statement_type != "auto" and served is not None
                and served != self.requested_statement_type)

    @property
    def periods_with_other_statement_type(self) -> list[date | None]:
        """Periods labelled with a statement type other than the served one (should be empty)."""
        served = self.served_statement_type
        return [p.period_end for p in self.periods if p.statement_type and served and p.statement_type != served]

    # -------------------------------------------------------------- figures and units
    def unit(self, section: str, field: str) -> UnitInfo:
        return unit_from_definitions(self.definitions, section, field)

    def figure(self, period_index: int, section: str, field: str) -> Figure:
        """One figure from ``periods[period_index][section][field]`` with its defined unit."""
        period = self.periods[period_index]
        block = _dict(period.raw.get(section))
        raw = block.get(field)
        value, status = number_or_none(raw)
        return Figure(period_end=period.period_end, section=section, field=field, value=value, status=status,
                      unit=self.unit(section, field), raw=raw)


# ------------------------------------------------------------------ shareholding
PERIOD_PCT_FIELDS = ("promoter_pct", "fii_pct", "dii_pct", "public_pct", "retail_and_other_pct", "non_promoter_pct",
                     "public_category_total_pct")


class ShareholdingPeriod(BaseModel):
    period_end: date | None = None
    source: str | None = None
    status: str | None = None
    filed_at: str | None = None
    revised_at: str | None = None
    values: dict[str, float | None] = Field(default_factory=dict)   # field -> percent (None = missing)
    unresolved: list[str] = Field(default_factory=list)
    raw: dict = Field(default_factory=dict)

    @classmethod
    def from_raw(cls, p: Any) -> "ShareholdingPeriod":
        p = _dict(p)
        values, unresolved = {}, []
        for f in PERIOD_PCT_FIELDS:
            if f in p:
                values[f], status = number_or_none(p[f])
                if status == "unresolved":
                    unresolved.append(f)
        return cls(period_end=parse_date(p.get("period_end")), source=_str(p.get("source")),
                   status=_str(p.get("status")), filed_at=_str(p.get("filed_at")),
                   revised_at=_str(p.get("revised_at")), values=values, unresolved=unresolved, raw=p)


class LatestHolding(BaseModel):
    value: float | None = None
    period_end: date | None = None
    status: str = "missing"


class Shareholding(BaseModel):
    """Holdings are percentages of total shares (DalalOS docs; fields end in ``_pct``)."""

    meta: ResponseMeta
    isin: str | None = None
    name: str | None = None
    nse_symbol: str | None = None
    periods: list[ShareholdingPeriod] = Field(default_factory=list)
    latest: dict[str, LatestHolding] = Field(default_factory=dict)
    periods_available: Any = None
    total_rows: int | None = None
    returned_rows: int | None = None
    truncated: bool | None = None
    window_change: dict = Field(default_factory=dict)
    raw: dict = Field(default_factory=dict)

    @classmethod
    def from_response(cls, data: Any, meta: ResponseMeta) -> "Shareholding":
        data = _dict(data)
        periods = data.get("periods") if isinstance(data.get("periods"), list) else []
        latest = {}
        for k, v in _dict(data.get("latest")).items():
            v = _dict(v)
            value, status = number_or_none(v.get("value"))
            latest[k] = LatestHolding(value=value, period_end=parse_date(v.get("period_end")), status=status)
        return cls(meta=meta, isin=_str(data.get("isin")), name=_str(data.get("name")),
                   nse_symbol=_str(data.get("nse_symbol")), periods=[ShareholdingPeriod.from_raw(p) for p in periods],
                   latest=latest, periods_available=data.get("periods_available"),
                   total_rows=data.get("total_rows") if isinstance(data.get("total_rows"), int) else None,
                   returned_rows=data.get("returned_rows") if isinstance(data.get("returned_rows"), int) else None,
                   truncated=data.get("truncated") if isinstance(data.get("truncated"), bool) else None,
                   window_change=_dict(data.get("window_change")), raw=data)
