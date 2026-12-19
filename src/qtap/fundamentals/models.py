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
        # OpenAPI: data is the "Tool payload (object or array)"; /search returns its matches as an array
        if self.status == "success" and not self.no_data and not isinstance(self.data, (dict, list)):
            raise ValueError("a success envelope must carry a 'data' object or array")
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


# ------------------------------------------------------------------ corporate actions, dividends, peers (phase 4)
# Field names follow the DalalOS tool reference (dalalos.in/tools) and the OpenAPI route descriptions
# (source_url / source_url_reason, ttm_basis, null_reasons). The OpenAPI schema leaves `data` untyped, so every
# model also keeps the raw rows; docs/FUNDAMENTALS.md lists the fields that remain unresolved.
CORPORATE_ACTION_TYPES = ("dividend", "bonus", "split", "consolidation", "rights", "buyback", "demerger", "spinoff",
                          "merger", "distribution", "other")


def _next_cursor(data: dict, env_extra: dict | None = None) -> str | None:
    cursor = data.get("next_cursor") if isinstance(data, dict) else None
    if cursor is None and env_extra:
        cursor = env_extra.get("next_cursor")
    return cursor if isinstance(cursor, str) and cursor else None


class CorporateAction(BaseModel):
    event_type: str | None = None
    sub_type: str | None = None
    ex_date: date | None = None
    record_date: date | None = None
    payment_date: date | None = None
    ratio_text: str | None = None          # exactly as reported; never parsed into a split factor
    amount: float | None = None            # as reported; its meaning depends on the event and is not interpreted
    amount_status: str = "missing"
    raw_purpose: str | None = None
    source_url: str | None = None
    source_url_reason: str | None = None
    raw: dict = Field(default_factory=dict)

    @classmethod
    def from_raw(cls, a: Any) -> "CorporateAction":
        a = _dict(a)
        amount, status = number_or_none(a.get("amount"))
        return cls(event_type=_str(a.get("event_type")), sub_type=_str(a.get("sub_type")),
                   ex_date=parse_date(a.get("ex_date")), record_date=parse_date(a.get("record_date")),
                   payment_date=parse_date(a.get("payment_date")), ratio_text=_str(a.get("ratio_text")),
                   amount=amount, amount_status=status, raw_purpose=_str(a.get("raw_purpose")),
                   source_url=_str(a.get("source_url")), source_url_reason=_str(a.get("source_url_reason")), raw=a)


class CorporateActions(BaseModel):
    meta: ResponseMeta
    nse_symbol: str | None = None
    count: int | None = None
    actions: list[CorporateAction] = Field(default_factory=list)
    next_cursor: str | None = None          # more rows exist; QTAP loads the first page only
    history: dict = Field(default_factory=dict)
    raw: dict = Field(default_factory=dict)

    @classmethod
    def from_response(cls, data: Any, meta: ResponseMeta, env_extra: dict | None = None) -> "CorporateActions":
        data = _dict(data)
        rows = data.get("actions") if isinstance(data.get("actions"), list) else []
        return cls(meta=meta, nse_symbol=_str(data.get("nse_symbol")),
                   count=data.get("count") if isinstance(data.get("count"), int) else None,
                   actions=[CorporateAction.from_raw(a) for a in rows], next_cursor=_next_cursor(data, env_extra),
                   history=_dict(_dict(data.get("meta")).get("history")), raw=data)


class Dividend(BaseModel):
    """One cash dividend. ``amount`` is rupees per share (DalalOS docs); a dividend declared only as a
    percentage of face value is flagged ``amount_unavailable`` by DalalOS and is never guessed."""

    ex_date: date | None = None
    record_date: date | None = None
    payment_date: date | None = None
    type: str | None = None                 # e.g. interim, final, special
    amount: float | None = None
    amount_status: str = "missing"          # ok | missing | unresolved | amount_unavailable
    source_url: str | None = None
    source_url_reason: str | None = None
    raw: dict = Field(default_factory=dict)

    @classmethod
    def from_raw(cls, d: Any) -> "Dividend":
        d = _dict(d)
        amount, status = number_or_none(d.get("amount"))
        if d.get("amount_unavailable"):
            amount, status = None, "amount_unavailable"
        return cls(ex_date=parse_date(d.get("ex_date")), record_date=parse_date(d.get("record_date")),
                   payment_date=parse_date(d.get("payment_date")), type=_str(d.get("type")), amount=amount,
                   amount_status=status, source_url=_str(d.get("source_url")),
                   source_url_reason=_str(d.get("source_url_reason")), raw=d)


class AnnualDividendTotal(BaseModel):
    fy: str | None = None
    total: float | None = None
    count: int | None = None
    fy_end_price_date: date | None = None
    raw: dict = Field(default_factory=dict)

    @classmethod
    def from_raw(cls, t: Any) -> "AnnualDividendTotal":
        t = _dict(t)
        fy = t.get("fy")
        return cls(fy=str(fy) if isinstance(fy, (str, int)) and not isinstance(fy, bool) else None,
                   total=number_or_none(t.get("total"))[0],
                   count=t.get("count") if isinstance(t.get("count"), int) else None,
                   fy_end_price_date=parse_date(t.get("fy_end_price_date")), raw=t)


class Dividends(BaseModel):
    meta: ResponseMeta
    nse_symbol: str | None = None
    dividends: list[Dividend] = Field(default_factory=list)
    annual_totals: list[AnnualDividendTotal] = Field(default_factory=list)
    trailing_12m_dividend: float | None = None
    # kept raw: the docs give conflicting units for dividend_yield (fraction vs percent); QTAP never derives a yield
    dividend_yield_raw: Any = None
    payout_ratio_raw: Any = None
    next_cursor: str | None = None
    raw: dict = Field(default_factory=dict)

    @classmethod
    def from_response(cls, data: Any, meta: ResponseMeta, env_extra: dict | None = None) -> "Dividends":
        data = _dict(data)
        rows = data.get("dividends") if isinstance(data.get("dividends"), list) else []
        totals = data.get("annual_totals") if isinstance(data.get("annual_totals"), list) else []
        return cls(meta=meta, nse_symbol=_str(data.get("nse_symbol")), dividends=[Dividend.from_raw(d) for d in rows],
                   annual_totals=[AnnualDividendTotal.from_raw(t) for t in totals],
                   trailing_12m_dividend=number_or_none(data.get("trailing_12m_dividend"))[0],
                   dividend_yield_raw=data.get("dividend_yield"), payout_ratio_raw=data.get("payout_ratio"),
                   next_cursor=_next_cursor(data, env_extra), raw=data)


# peer metrics documented by DalalOS, with their documented units
PEER_METRICS = {"market_cap": "INR", "price": "INR", "pe": "x", "pb": "x", "revenue_ttm": "INR",
                "net_income_ttm": "INR", "net_margin": "fraction", "roe": "fraction", "roa": "fraction",
                "roce": "fraction", "debt_to_equity": "x"}
PEER_IDENTITY = ("name", "nse_symbol", "isin")   # DalalOS identity keys used across its stock routes


class PeerRow(BaseModel):
    name: str | None = None
    nse_symbol: str | None = None
    isin: str | None = None
    is_query: bool = False                  # the company the comparison was requested for
    ttm_basis: str | None = None
    metrics: dict[str, float | None] = Field(default_factory=dict)
    unresolved: list[str] = Field(default_factory=list)
    other_numeric: dict[str, float] = Field(default_factory=dict)   # undocumented numeric keys, kept raw
    null_reasons: dict = Field(default_factory=dict)
    null_reason_texts: dict = Field(default_factory=dict)
    raw: dict = Field(default_factory=dict)

    @classmethod
    def from_raw(cls, row: Any) -> "PeerRow":
        row = _dict(row)
        metrics, unresolved, other = {}, [], {}
        for key in PEER_METRICS:
            if key in row:
                metrics[key], status = number_or_none(row[key])
                if status == "unresolved":
                    unresolved.append(key)
        for key, value in row.items():
            if key in PEER_METRICS or key in PEER_IDENTITY or isinstance(value, bool):
                continue
            number, status = number_or_none(value)
            if status == "ok":
                other[key] = number
        return cls(**{k: _str(row.get(k)) for k in PEER_IDENTITY}, is_query=row.get("is_query") is True,
                   ttm_basis=_str(row.get("ttm_basis")), metrics=metrics, unresolved=unresolved, other_numeric=other,
                   null_reasons=_dict(row.get("null_reasons")), null_reason_texts=_dict(row.get("null_reason_texts")),
                   raw=row)


class Peers(BaseModel):
    meta: ResponseMeta
    rows: list[PeerRow] = Field(default_factory=list)
    peer_medians: dict[str, float | None] = Field(default_factory=dict)
    grain: str | None = None
    grain_value: str | None = None
    grain_widened: bool | None = None
    size_banded: bool | None = None
    peer_count: int | None = None
    next_cursor: str | None = None
    raw: dict = Field(default_factory=dict)

    @classmethod
    def from_response(cls, data: Any, meta: ResponseMeta, env_extra: dict | None = None) -> "Peers":
        data = _dict(data)
        rows = data.get("peers") if isinstance(data.get("peers"), list) else []
        medians = {k: number_or_none(v)[0] for k, v in _dict(data.get("peer_medians")).items()}
        return cls(meta=meta, rows=[PeerRow.from_raw(r) for r in rows], peer_medians=medians,
                   grain=_str(data.get("grain")), grain_value=_str(data.get("grain_value")),
                   grain_widened=data.get("grain_widened") if isinstance(data.get("grain_widened"), bool) else None,
                   size_banded=data.get("size_banded") if isinstance(data.get("size_banded"), bool) else None,
                   peer_count=data.get("peer_count") if isinstance(data.get("peer_count"), int) else None,
                   next_cursor=_next_cursor(data, env_extra), raw=data)

    @property
    def query_row(self) -> PeerRow | None:
        return next((r for r in self.rows if r.is_query), None)


# ------------------------------------------------------------------ company search (full DalalOS universe)
# GET /search?q=&limit= (OpenAPI: free-text name / NSE symbol / BSE code / ISIN; limit default 10). Row fields from the
# DalalOS tool reference: isin, company_id, name, nse_symbol, bse_code, sector, industry, company_type. The OpenAPI
# document leaves `data` untyped, so a list of rows, or an object holding one list of company rows, is accepted.
SEARCH_ROW_KEYS = ("isin", "company_id", "name", "nse_symbol", "bse_code", "sector", "industry", "company_type")


class CompanyMatch(BaseModel):
    isin: str | None = None
    company_id: Any = None
    name: str | None = None
    nse_symbol: str | None = None
    bse_code: str | None = None
    sector: str | None = None
    industry: str | None = None
    company_type: str | None = None
    raw: dict = Field(default_factory=dict)

    @classmethod
    def from_raw(cls, row: Any) -> "CompanyMatch":
        row = _dict(row)
        bse = row.get("bse_code")
        return cls(isin=_str(row.get("isin")), company_id=row.get("company_id"), name=_str(row.get("name")),
                   nse_symbol=_str(row.get("nse_symbol")),
                   bse_code=str(bse) if isinstance(bse, (str, int)) and not isinstance(bse, bool) and str(bse).strip()
                   else None, sector=_str(row.get("sector")), industry=_str(row.get("industry")),
                   company_type=_str(row.get("company_type")), raw=row)

    @property
    def identifier(self) -> str | None:
        """What later requests use: the ISIN (unique, valid for NSE- and BSE-listed companies), else the NSE
        symbol, else the BSE code. DalalOS stock routes accept all three."""
        return self.isin or self.nse_symbol or self.bse_code

    @property
    def listing(self) -> str:
        if self.nse_symbol and self.bse_code:
            return "NSE and BSE"
        return "NSE only" if self.nse_symbol else ("BSE only" if self.bse_code else "listing not reported")


def _search_rows(data: Any) -> tuple[list, bool]:
    """(rows, shape_resolved) from the untyped search payload."""
    if isinstance(data, list):
        return data, True
    if isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list) and v and all(isinstance(r, dict) for r in v)
                 and any(k in v[0] for k in ("isin", "name", "nse_symbol"))]
        if len(lists) == 1:
            return lists[0], True
        if not any(isinstance(v, list) and v for v in data.values()):
            return [], True                     # an object without rows: no matches
    return [], data is None


class CompanySearch(BaseModel):
    meta: ResponseMeta
    query: str
    matches: list[CompanyMatch] = Field(default_factory=list)
    shape_resolved: bool = True               # False: the payload shape was not recognised (no rows guessed)
    raw: Any = None

    @classmethod
    def from_response(cls, data: Any, meta: ResponseMeta, query: str) -> "CompanySearch":
        rows, resolved = _search_rows(data)
        return cls(meta=meta, query=query, matches=[CompanyMatch.from_raw(r) for r in rows], shape_resolved=resolved,
                   raw=data)

    @property
    def typo_suggestion(self) -> bool:
        return self.meta.reason_code == "typo_suggestion"

    @property
    def duplicate_names(self) -> list[str]:
        """Company names that appear more than once (case-insensitive): pick by ISIN or symbol."""
        seen: dict[str, int] = {}
        for m in self.matches:
            if m.name:
                seen[m.name.casefold()] = seen.get(m.name.casefold(), 0) + 1
        return sorted({m.name for m in self.matches if m.name and seen[m.name.casefold()] > 1})
