"""Deterministic fundamental analytics on DalalOS responses (no I/O, no Streamlit, no LLM).

Inputs are the Phase 1 models (:class:`Financials`, :class:`CompanyProfile`,
:class:`Shareholding`). Outputs are lists of :class:`MetricResult`, each tagged with its origin
(provider_reported / qtap_calculated), status, formula, source fields, raw inputs, period,
statement type, unit and provenance.

Rules enforced here:

* Only verified field paths are read (see ``FIELDS`` and docs/FUNDAMENTALS.md). Metrics whose
  inputs are not verified are returned as ``unresolved`` with a reason, never estimated.
* Two periods are compared only on the same basis: same statement type, same period length
  (months), and the same ``flow_basis`` / ``data_basis`` labels when DalalOS provides them.
  Responses are never combined, so consolidated and standalone data cannot mix.
* Quarterly YoY compares the same quarter one year earlier; QoQ compares consecutive quarters;
  annual growth compares consecutive annual periods; CAGR uses the actual elapsed time.
* A missing period or figure gives ``unavailable``; nothing is treated as zero. Growth from a
  zero or negative base is ``not_meaningful``.
* Units come from the response ``definitions``; amounts are combined only when their units are
  defined and compatible (see ``metrics.unit_problem``). Percentages stay percentages.
* Banks and NBFCs: industrial-company metrics are ``not_applicable``.
"""

import math
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from qtap.fundamentals.metrics import (FRACTION, FRACTION_PER_YEAR, MULTIPLE, PERCENT, PERCENTAGE_POINTS,
                                       InputRef, MetricResult, amount_ratio, convert_amount,
                                       unit_problem)
from qtap.fundamentals.models import (CompanyProfile, Financials, FinancialPeriod, Shareholding, number_or_none,
                                      parse_date)

# ------------------------------------------------------------------ verified field paths
# (section, field). Sources: DalalOS company-financials docs (income, balance_sheet, ratios examples)
# and the TCS smoke test (ttm and latest_period_income field names). Nothing else is read.
FIELDS = {
    "revenue": ("income", "revenue_from_operations"),
    "operating_profit": ("income", "operating_income"),
    "ebitda": ("income", "ebitda"),
    "net_profit": ("income", "net_income"),
    "net_profit_owners": ("income", "net_income_owners"),
    "eps": ("income", "eps"),
    "ebit": ("income", "ebit_ex_other_income"),       # observed in ttm; used only when a period has it
    "total_assets": ("balance_sheet", "total_assets"),
    "equity": ("balance_sheet", "stockholders_equity"),
    "total_debt": ("balance_sheet", "total_debt"),
}
# provider-reported ratios inside periods[].ratios, documented as fractions
PROVIDER_RATIOS = ("ebitda_margin", "operating_margin", "net_margin")
GROWTH_METRICS = ("revenue", "operating_profit", "net_profit", "eps")

CompanyClass = Literal["financial", "non_financial", "unknown"]
_FINANCIAL_WORDS = ("bank", "nbfc", "non-banking", "non banking", "financial services", "finance", "lending",
                    "insurance", "housing finance")
FINANCIAL_NOT_APPLICABLE = {"operating_margin", "ebitda_margin", "gross_margin", "debt_to_equity", "current_ratio",
                            "roce", "interest_coverage", "free_cash_flow"}


def classify_company(company_type: str | None = None, sector: str | None = None, industry: str | None = None,
                     override: CompanyClass | None = None) -> CompanyClass:
    """financial (bank/NBFC/insurer), non_financial, or unknown, from DalalOS's own labels.

    A keyword match on the provider's ``company_type`` / ``sector`` / ``industry`` text; pass
    ``override`` when the classification is known.
    """
    if override:
        return override
    labels = [s for s in (company_type, sector, industry) if isinstance(s, str) and s.strip()]
    if not labels:
        return "unknown"
    text = " ".join(labels).lower()
    return "financial" if any(w in text for w in _FINANCIAL_WORDS) else "non_financial"


# ------------------------------------------------------------------ period helpers
def _month_index(d: date) -> int:
    return d.year * 12 + d.month


def period_months(p: FinancialPeriod) -> int | None:
    """Length of the reporting period: DalalOS ``months`` if given, else from start and end dates."""
    if isinstance(p.months, int) and not isinstance(p.months, bool) and p.months > 0:
        return p.months
    if p.period_start and p.period_end and p.period_end > p.period_start:
        return _month_index(p.period_end) - _month_index(p.period_start) + 1
    return None


def _statement_type(fin: Financials, p: FinancialPeriod) -> str | None:
    return p.statement_type or fin.served_statement_type


def _balance_date(p: FinancialPeriod) -> date | None:
    return parse_date(p.raw.get("balance_sheet_as_of")) or p.period_end


def basis_difference(fin: Financials, a: FinancialPeriod, b: FinancialPeriod, flows=True) -> str | None:
    """Why two periods cannot be compared, or None. ``flows=False`` skips the period-length check
    (balance sheets are point-in-time)."""
    sa, sb = _statement_type(fin, a), _statement_type(fin, b)
    if not sa or not sb:
        return "statement type (consolidated/standalone) is not reported for both periods"
    if sa != sb:
        return f"statement types differ ({sa} vs {sb})"
    if flows:
        ma, mb = period_months(a), period_months(b)
        if ma is None or mb is None:
            return "period length is not reported for both periods"
        if ma != mb:
            return f"period lengths differ ({ma} vs {mb} months)"
        for key in ("flow_basis", "data_basis"):
            va, vb = a.raw.get(key), b.raw.get(key)
            if va != vb:
                return f"{key} differs ({va!r} vs {vb!r})"
    return None


def _ordered(fin: Financials) -> list[int]:
    """Period indices sorted by period end, oldest first (periods without a date are skipped)."""
    return sorted((i for i, p in enumerate(fin.periods) if p.period_end), key=lambda i: fin.periods[i].period_end)


def _partner(fin: Financials, i: int, months_back: int, length: int | None = None,
             date_of=lambda p: p.period_end) -> int | None:
    """Index of the period ending exactly ``months_back`` months before period ``i``."""
    target = date_of(fin.periods[i])
    if target is None:
        return None
    for j, p in enumerate(fin.periods):
        d = date_of(p)
        if j != i and d and _month_index(target) - _month_index(d) == months_back:
            if length is None or period_months(p) == length:
                return j
    return None


def _context(fin: Financials, p: FinancialPeriod, **kw) -> dict:
    return {"period_end": p.period_end, "period_label": p.fiscal_label, "period_months": period_months(p),
            "statement_type": _statement_type(fin, p), "currency": fin.currency, "source": p.source or fin.meta.source,
            "as_of": fin.meta.as_of, "stale": fin.meta.stale, "filed_at": p.filed_at, **kw}


def _input(fin: Financials, i: int, key: str):
    section, field = FIELDS[key]
    f = fin.figure(i, section, field)
    return f, InputRef(field=f"{section}.{field}", period_end=f.period_end, value=f.raw, unit=f.unit.unit)


def _result(name, status, fin, p, *, origin="qtap_calculated", **kw) -> MetricResult:
    if status == "ok" and not _finite(kw.get("value")):
        status, kw["value"] = "not_meaningful", None
        kw["explanation"] = "the calculation did not produce a finite number"
    return MetricResult(name=name, origin=origin, status=status, **_context(fin, p), **kw)


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# ------------------------------------------------------------------ growth
def growth_ratio_problem(current: float, previous: float) -> str | None:
    """Why ``current / previous - 1`` would be economically misleading, or None.

    A percentage change is only reported between two positive values. From a zero or negative
    base (e.g. loss to profit) or across a sign change (profit to loss) the percentage has no
    conventional meaning; the absolute change is reported instead.
    """
    if previous == 0:
        return "the earlier value is zero"
    if previous < 0 and current >= 0:
        return "loss (or negative value) to profit: a percentage change is not meaningful; see the absolute change"
    if previous < 0:
        return "both values are negative: a percentage change is not meaningful; see the absolute change"
    if current < 0:
        return "profit (or positive value) to loss: a percentage change is not meaningful; see the absolute change"
    return None


def _growth(fin: Financials, key: str, i: int, j: int | None, name: str, formula: str,
            missing_partner: str) -> list[MetricResult]:
    """The percentage growth and, separately, the absolute change between periods i and j."""
    p = fin.periods[i]
    section, field = FIELDS[key]
    change_name = name.replace("_growth_", "_change_")
    cur, cur_ref = _input(fin, i, key)
    common = dict(formula=formula, unit=FRACTION, source_fields=[f"{section}.{field}"])
    change_common = dict(formula="current value - earlier value (same unit)", source_fields=[f"{section}.{field}"])

    def both(status, explanation, **kw):
        return [_result(name, status, fin, p, explanation=explanation, **common, **kw),
                _result(change_name, status, fin, p, explanation=explanation, **change_common, **kw)]

    if j is None:
        return both("unavailable", missing_partner, inputs=[cur_ref])
    q = fin.periods[j]
    prev, prev_ref = _input(fin, j, key)
    ctx = dict(compared_period_end=q.period_end, inputs=[cur_ref, prev_ref])
    if problem := basis_difference(fin, p, q):
        return both("unavailable", f"not comparable: {problem}", **ctx)
    if cur.status != "ok" or prev.status != "ok":
        bad = [r.field + f" ({r.period_end})" for r, f in ((cur_ref, cur), (prev_ref, prev)) if f.status != "ok"]
        status = "unresolved" if "unresolved" in (cur.status, prev.status) else "unavailable"
        return both(status, f"{status} input: {', '.join(bad)}", **ctx)
    if not cur.unit.unit:
        return both("unresolved", f"unit of {section}.{field} is not defined", **ctx)
    change = _result(change_name, "ok", fin, p, value=cur.value - prev.value, **change_common, **ctx,
                     notes=["absolute change in the reported unit; valid for losses as well as profits"])
    change.unit = cur.unit.unit if change.status == "ok" else None
    if problem := growth_ratio_problem(cur.value, prev.value):
        return [_result(name, "not_meaningful", fin, p, explanation=problem, **common, **ctx), change]
    return [_result(name, "ok", fin, p, value=cur.value / prev.value - 1, **common, **ctx), change]


def growth(fin: Financials, key: str, comparison: Literal["yoy", "qoq", "annual"]) -> list[MetricResult]:
    """Growth of ``key`` (revenue, operating_profit, net_profit, eps) for every applicable period.

    Each comparison yields two results: ``<key>_growth_<comparison>`` (percentage, only between
    two positive values) and ``<key>_change_<comparison>`` (absolute change in the reported unit,
    valid for losses too).

    * yoy: the same period length ending 12 months earlier (quarterly: the same quarter last year).
    * qoq: the immediately preceding quarter (3-month periods only).
    * annual: consecutive 12-month periods.
    """
    if key not in GROWTH_METRICS:
        raise ValueError(f"growth metric must be one of {GROWTH_METRICS}")
    out = []
    for i in reversed(_ordered(fin)):
        p, months = fin.periods[i], period_months(fin.periods[i])
        if comparison == "qoq":
            if months != 3:
                continue
            j = _partner(fin, i, 3, length=3)
            out += _growth(fin, key, i, j, f"{key}_growth_qoq", "current quarter / previous quarter - 1",
                           "the preceding quarter is not in the response")
        elif comparison == "yoy":
            j = _partner(fin, i, 12, length=months)
            out += _growth(fin, key, i, j, f"{key}_growth_yoy", "period / same-length period 12 months earlier - 1",
                           "no period of the same length ending 12 months earlier is in the response")
        elif comparison == "annual":
            if months != 12:
                continue
            j = _partner(fin, i, 12, length=12)
            out += _growth(fin, key, i, j, f"{key}_growth_annual", "fiscal year / previous fiscal year - 1",
                           "the previous annual period is not in the response")
        else:
            raise ValueError("comparison must be yoy, qoq or annual")
    return out


def cagr(fin: Financials, key: str, years: int | None = None) -> MetricResult:
    """Compound annual growth between the latest period and an earlier one of the same length.

    ``years`` picks the start period ending exactly that many years earlier; otherwise the
    earliest comparable period is used. Elapsed time = actual days between period ends / 365.25.
    """
    if key not in GROWTH_METRICS:
        raise ValueError(f"growth metric must be one of {GROWTH_METRICS}")
    section, field = FIELDS[key]
    order = _ordered(fin)
    name = f"{key}_cagr" + (f"_{years}y" if years else "")
    formula = "(end / start) ** (1 / elapsed_years) - 1, elapsed_years = days between period ends / 365.25"
    common = dict(unit=FRACTION_PER_YEAR, formula=formula, source_fields=[f"{section}.{field}"])
    if not order:
        return MetricResult(name=name, origin="qtap_calculated", status="unavailable",
                            explanation="no dated periods in the response", currency=fin.currency, **common)
    i = order[-1]
    p = fin.periods[i]
    if years:
        j = _partner(fin, i, 12 * years, length=period_months(p))
    else:
        j = next((k for k in order[:-1] if basis_difference(fin, p, fin.periods[k]) is None), None)
    cur, cur_ref = _input(fin, i, key)
    if j is None:
        return _result(name, "unavailable", fin, p, inputs=[cur_ref], explanation=(
            f"no comparable period {years} years earlier" if years else "no earlier comparable period"), **common)
    q = fin.periods[j]
    start, start_ref = _input(fin, j, key)
    ctx = dict(compared_period_end=q.period_end, inputs=[cur_ref, start_ref], **common)
    if problem := basis_difference(fin, p, q):
        return _result(name, "unavailable", fin, p, explanation=f"not comparable: {problem}", **ctx)
    if cur.status != "ok" or start.status != "ok":
        return _result(name, "unavailable", fin, p, explanation="start or end value is missing", **ctx)
    if not cur.unit.unit:
        return _result(name, "unresolved", fin, p, explanation=f"unit of {section}.{field} is not defined", **ctx)
    elapsed = (p.period_end - q.period_end).days / 365.25
    if elapsed <= 0:
        return _result(name, "unavailable", fin, p, explanation="start and end periods are not in time order", **ctx)
    if start.value <= 0 or cur.value <= 0:
        return _result(name, "not_meaningful", fin, p, explanation="CAGR needs positive start and end values",
                       **ctx)
    try:
        value = (cur.value / start.value) ** (1 / elapsed) - 1
    except OverflowError:
        value = math.inf  # turned into not_meaningful by _result
    return _result(name, "ok", fin, p, value=value, notes=[f"elapsed {elapsed:.4f} years"], **ctx)


# ------------------------------------------------------------------ profitability
def _ratio_of_amounts(fin, i, name, num_key, den_key, formula, unit=FRACTION, positive_denominator=True,
                      nonnegative_numerator=False):
    p = fin.periods[i]
    num, num_ref = _input(fin, i, num_key)
    den, den_ref = _input(fin, i, den_key)
    ctx = dict(formula=formula, unit=unit, inputs=[num_ref, den_ref], source_fields=[num_ref.field, den_ref.field])
    if num.status != "ok" or den.status != "ok":
        missing = [r.field for r, f in ((num_ref, num), (den_ref, den)) if f.status != "ok"]
        status = "unresolved" if "unresolved" in (num.status, den.status) else "unavailable"
        return _result(name, status, fin, p, explanation=f"{status} component(s): {', '.join(missing)}", **ctx)
    if problem := unit_problem(num.unit, den.unit):
        return _result(name, "unresolved", fin, p, explanation=problem, **ctx)
    if den.value == 0 or (positive_denominator and den.value < 0):
        return _result(name, "not_meaningful", fin, p, explanation=f"{den_ref.field} is zero or negative", **ctx)
    if nonnegative_numerator and num.value < 0:
        return _result(name, "not_meaningful", fin, p, explanation=f"{num_ref.field} is negative", **ctx)
    return _result(name, "ok", fin, p, value=amount_ratio(num.value, num.unit, den.value, den.unit), **ctx)


def _not_applicable(fin, p, name, formula=None, fields=()):
    return _result(name, "not_applicable", fin, p, formula=formula, source_fields=list(fields),
                   explanation="industrial-company metric; not applicable to banks and NBFCs")


def profitability(fin: Financials, company_class: CompanyClass = "unknown") -> list[MetricResult]:
    """Per period: QTAP-calculated margins plus DalalOS-reported ratios (kept separate)."""
    specs = (("operating_margin", "operating_profit", "income.operating_income / income.revenue_from_operations"),
             ("ebitda_margin", "ebitda", "income.ebitda / income.revenue_from_operations"),
             ("net_margin", "net_profit", "income.net_income / income.revenue_from_operations"))
    out = []
    for i in reversed(_ordered(fin)):
        p = fin.periods[i]
        for name, num_key, formula in specs:
            if company_class == "financial" and name in FINANCIAL_NOT_APPLICABLE:
                out.append(_not_applicable(fin, p, name, formula))
            else:
                r = _ratio_of_amounts(fin, i, name, num_key, "revenue", formula)
                if company_class == "unknown" and r.status == "ok":
                    r.notes.append("company type unknown: confirm the margin suits this business")
                out.append(r)
        out.append(_result("gross_margin", "not_applicable" if company_class == "financial" else "unresolved",
                           fin, p, formula="(revenue - cost of goods sold) / revenue",
                           explanation="not applicable to banks and NBFCs" if company_class == "financial" else
                           "no verified cost-of-goods-sold field in DalalOS financials"))
        for ratio in PROVIDER_RATIOS:
            raw = p.ratios.get(ratio)
            value, status = number_or_none(raw)
            out.append(_result(f"provider_{ratio}", "ok" if status == "ok" else
                               ("unresolved" if status == "unresolved" else "unavailable"), fin, p,
                               origin="provider_reported", value=value, unit=FRACTION if status == "ok" else None,
                               source_fields=[f"ratios.{ratio}"],
                               inputs=[InputRef(field=f"ratios.{ratio}", period_end=p.period_end, value=raw,
                                                unit=fin.unit("ratios", ratio).unit)],
                               explanation=None if status == "ok" else f"ratios.{ratio} is {status}",
                               notes=["DalalOS documents ratios as fractions"] if status == "ok" else []))
    return out


# ------------------------------------------------------------------ financial health
def _balance_periods(fin: Financials) -> list[int]:
    """Periods with a balance sheet, newest first."""
    with_bs = [i for i in _ordered(fin) if fin.periods[i].balance_sheet]
    return list(reversed(with_bs))


def _average_ratio(fin, i, j, name, num_key, den_keys, formula, explanation_missing):
    """num(period i) / average(sum(den_keys) at balance dates of i and j). Annual periods only."""
    p = fin.periods[i]
    refs, values, units = [], [], []
    num, num_ref = _input(fin, i, num_key)
    refs.append(num_ref)
    units.append(num.unit)
    if j is None:
        return _result(name, "unavailable", fin, p, formula=formula, unit=FRACTION, inputs=refs,
                       source_fields=[num_ref.field] + [".".join(FIELDS[k]) for k in den_keys],
                       explanation=explanation_missing)
    q = fin.periods[j]
    sums = []
    for idx in (i, j):
        total, missing = 0.0, False
        for k in den_keys:
            f, ref = _input(fin, idx, k)
            refs.append(ref)
            units.append(f.unit)
            if f.status != "ok":
                missing = True
            else:
                values.append(f)
                total += f.value
        sums.append(None if missing else total)
    ctx = dict(formula=formula, unit=FRACTION, inputs=refs, compared_period_end=q.period_end,
               source_fields=list(dict.fromkeys(r.field for r in refs)))
    if problem := basis_difference(fin, p, q, flows=False):
        return _result(name, "unavailable", fin, p, explanation=f"not comparable: {problem}", **ctx)
    if num.status != "ok" or None in sums:
        return _result(name, "unavailable", fin, p, explanation="a required input is missing", **ctx)
    if problem := unit_problem(*units):
        return _result(name, "unresolved", fin, p, explanation=problem, **ctx)
    if len({(u.unit or "") for u in units}) > 1:
        return _result(name, "unresolved", fin, p, explanation="inputs use different units", **ctx)
    if sums[0] <= 0 or sums[1] <= 0:
        return _result(name, "not_meaningful", fin, p, explanation=(
            "the denominator is zero or negative at the start or end of the year, so the ratio is not meaningful"),
            **ctx)
    average = (sums[0] + sums[1]) / 2
    return _result(name, "ok", fin, p, value=num.value / average, **ctx)


def _balance_growth(fin, i, key, name):
    p = fin.periods[i]
    section, field = FIELDS[key]
    j = _partner(fin, i, 12, date_of=_balance_date)
    cur, cur_ref = _input(fin, i, key)
    common = dict(formula=f"{field} / {field} 12 months earlier - 1", unit=FRACTION,
                  source_fields=[f"{section}.{field}"])
    if j is None:
        return _result(name, "unavailable", fin, p, inputs=[cur_ref], **common,
                       explanation="no balance sheet dated 12 months earlier in the response")
    q = fin.periods[j]
    prev, prev_ref = _input(fin, j, key)
    ctx = dict(compared_period_end=q.period_end, inputs=[cur_ref, prev_ref], **common)
    if problem := basis_difference(fin, p, q, flows=False):
        return _result(name, "unavailable", fin, p, explanation=f"not comparable: {problem}", **ctx)
    if cur.status != "ok" or prev.status != "ok":
        return _result(name, "unavailable", fin, p, explanation="a balance-sheet value is missing", **ctx)
    if not cur.unit.unit:
        return _result(name, "unresolved", fin, p, explanation=f"unit of {section}.{field} is not defined", **ctx)
    if problem := growth_ratio_problem(cur.value, prev.value):
        return _result(name, "not_meaningful", fin, p, explanation=problem, **ctx)
    return _result(name, "ok", fin, p, value=cur.value / prev.value - 1, **ctx)


def financial_health(fin: Financials, company_class: CompanyClass = "unknown") -> list[MetricResult]:
    out = []
    for i in _balance_periods(fin):
        p = fin.periods[i]
        if company_class == "financial":
            out.append(_not_applicable(fin, p, "debt_to_equity", "balance_sheet.total_debt / balance_sheet."
                                       "stockholders_equity"))
        else:
            r = _ratio_of_amounts(fin, i, "debt_to_equity", "total_debt", "equity",
                                  "balance_sheet.total_debt / balance_sheet.stockholders_equity (same date)",
                                  unit=MULTIPLE, nonnegative_numerator=True)
            r.notes.append("debt = total_debt (borrowings), not total liabilities")
            out.append(r)
        out.append(_balance_growth(fin, i, "total_assets", "asset_growth_yoy"))
        out.append(_balance_growth(fin, i, "equity", "equity_growth_yoy"))
    for i in reversed(_ordered(fin)):
        p = fin.periods[i]
        if period_months(p) != 12:
            continue
        j = _partner(fin, i, 12, length=12, date_of=_balance_date)
        roe = _average_ratio(fin, i, j, "roe", "net_profit_owners", ["equity"],
                             "income.net_income_owners (fiscal year) / average(balance_sheet.stockholders_equity "
                             "at the start and end of the year)",
                             "the opening balance sheet (previous annual period) is not in the response")
        roe.notes.append("assumes stockholders_equity is attributable to owners, matching net_income_owners; "
                         "confirm against the provider definition")
        out.append(roe)
        if company_class == "financial":
            out.append(_not_applicable(fin, p, "roce"))
        else:
            out.append(_average_ratio(fin, i, j, "roce", "ebit", ["equity", "total_debt"],
                                      "income.ebit_ex_other_income (fiscal year) / average(stockholders_equity + "
                                      "total_debt at the start and end of the year)",
                                      "the opening balance sheet (previous annual period) is not in the response"))
    latest = fin.periods[_ordered(fin)[-1]] if _ordered(fin) else None
    for name, reason in (("current_ratio", "no verified current-assets / current-liabilities fields"),
                         ("interest_coverage", "no verified interest-expense field; the value field of "
                                               "interest_coverage_history is not documented")):
        status = "not_applicable" if company_class == "financial" else "unresolved"
        out.append(MetricResult(name=name, origin="qtap_calculated", status=status, explanation=reason
                                if status == "unresolved" else "not applicable to banks and NBFCs",
                                **(_context(fin, latest) if latest else {"currency": fin.currency})))
    return out


# ------------------------------------------------------------------ cash flow
class CashFlowFields(BaseModel):
    """Where the annual cash-flow figures live. Nothing is verified yet, so every path is None."""

    section: str | None = None
    operating: str | None = None
    investing: str | None = None
    financing: str | None = None
    capex: str | None = None
    # how capex is signed in the response: an outflow reported as a negative or a positive number
    capex_sign: Literal["negative_outflow", "positive_outflow"] | None = None


VERIFIED_CASH_FLOW_FIELDS = CashFlowFields()
_UNVERIFIED_CF = ("DalalOS documents that annual data includes operating cash flow, capex and free cash flow, "
                  "but the field paths have not been verified")


def cash_flow(fin: Financials, fields: CashFlowFields = VERIFIED_CASH_FLOW_FIELDS,
              company_class: CompanyClass = "unknown") -> list[MetricResult]:
    """Annual cash-flow figures, OCF vs net income and free cash flow (only with verified paths)."""
    out = []
    for i in reversed(_ordered(fin)):
        p = fin.periods[i]
        if period_months(p) != 12:
            continue
        base = dict(origin="provider_reported")
        if p.cash_flow_available is False:
            for name in ("operating_cash_flow", "investing_cash_flow", "financing_cash_flow"):
                out.append(_result(name, "unavailable", fin, p, explanation="cash_flow_available is false", **base))
            continue
        figs = {}
        for name, attr in (("operating_cash_flow", "operating"), ("investing_cash_flow", "investing"),
                           ("financing_cash_flow", "financing"), ("capex", "capex")):
            path = getattr(fields, attr)
            if not fields.section or not path:
                figs[attr] = None
                if attr != "capex":
                    out.append(_result(name, "unresolved", fin, p, explanation=_UNVERIFIED_CF, **base))
                continue
            f = fin.figure(i, fields.section, path)
            figs[attr] = f
            ref = InputRef(field=f"{fields.section}.{path}", period_end=p.period_end, value=f.raw, unit=f.unit.unit)
            if attr == "capex":
                continue
            ok = f.status == "ok" and f.unit.unit
            out.append(_result(name, "ok" if ok else ("unresolved" if f.status == "ok" or f.status == "unresolved"
                                                      else "unavailable"), fin, p, value=f.value if ok else None,
                               unit=f.unit.unit if ok else None, source_fields=[ref.field], inputs=[ref],
                               explanation=None if ok else (f"unit of {ref.field} is not defined"
                                                            if f.status == "ok" else f"{ref.field} is {f.status}"),
                               notes=["sign as reported: negative = net outflow"] if ok else [], **base))
        # OCF vs net income
        ocf = figs.get("operating")
        ni, ni_ref = _input(fin, i, "net_profit")
        name, formula = "ocf_to_net_income", "operating cash flow / income.net_income"
        if ocf is None:
            out.append(_result(name, "unresolved", fin, p, formula=formula, explanation=_UNVERIFIED_CF))
        elif ocf.status != "ok" or ni.status != "ok":
            out.append(_result(name, "unavailable", fin, p, formula=formula, inputs=[ni_ref],
                               explanation="operating cash flow or net income is missing"))
        elif problem := unit_problem(ocf.unit, ni.unit):
            out.append(_result(name, "unresolved", fin, p, formula=formula, explanation=problem))
        elif ni.value <= 0:
            out.append(_result(name, "not_meaningful", fin, p, formula=formula, inputs=[ni_ref],
                               explanation="net income is zero or negative"))
        else:
            out.append(_result(name, "ok", fin, p, formula=formula, unit=MULTIPLE, inputs=[ni_ref],
                               source_fields=[f"{fields.section}.{fields.operating}", ni_ref.field],
                               value=amount_ratio(ocf.value, ocf.unit, ni.value, ni.unit)))
        out.append(_free_cash_flow(fin, p, figs, fields, company_class))
    return out


def _free_cash_flow(fin, p, figs, fields, company_class) -> MetricResult:
    name, formula = "free_cash_flow", "operating cash flow - capital expenditure (outflow as a positive amount)"
    if company_class == "financial":
        return _not_applicable(fin, p, name, formula)
    ocf, capex = figs.get("operating"), figs.get("capex")
    if ocf is None or capex is None or fields.capex_sign is None:
        return _result(name, "unresolved", fin, p, formula=formula, explanation=(
            _UNVERIFIED_CF if ocf is None or capex is None else "capex sign convention is not confirmed") +
            "; investing cash flow is never used as a substitute for capex")
    if ocf.status != "ok" or capex.status != "ok":
        return _result(name, "unavailable", fin, p, formula=formula, explanation="OCF or capex is missing")
    if problem := unit_problem(ocf.unit, capex.unit):
        return _result(name, "unresolved", fin, p, formula=formula, explanation=problem)
    if fields.capex_sign == "negative_outflow":
        if capex.value > 0:
            return _result(name, "unresolved", fin, p, formula=formula,
                           explanation="capex is positive although outflows are documented as negative")
        outflow = -capex.value
    else:
        if capex.value < 0:
            return _result(name, "unresolved", fin, p, formula=formula,
                           explanation="capex is negative although outflows are documented as positive")
        outflow = capex.value
    outflow = convert_amount(outflow, capex.unit, ocf.unit)
    refs = [InputRef(field=f"{fields.section}.{fields.operating}", period_end=p.period_end, value=ocf.raw,
                     unit=ocf.unit.unit),
            InputRef(field=f"{fields.section}.{fields.capex}", period_end=p.period_end, value=capex.raw,
                     unit=capex.unit.unit)]
    return _result(name, "ok", fin, p, formula=formula, value=ocf.value - outflow, unit=ocf.unit.unit, inputs=refs,
                   source_fields=[r.field for r in refs], notes=[f"capex sign convention: {fields.capex_sign}"])


# ------------------------------------------------------------------ valuation
def valuation(profile: CompanyProfile) -> list[MetricResult]:
    """Provider-reported valuation and per-share data from the profile; nothing is recalculated."""
    market, identity = profile.market, profile.identity
    meta = dict(source=market.get("source") if isinstance(market.get("source"), str) else profile.meta.source,
                as_of=profile.meta.as_of, stale=profile.meta.stale, currency=profile.market_currency)
    trade_date = parse_date(market.get("trade_date"))
    out = []

    def provider(name, path, raw, unit, note=None, reason=None):
        value, status = number_or_none(raw)
        ok = status == "ok" and unit is not None
        status_out = "ok" if ok else ("unresolved" if status == "ok" or status == "unresolved" else "unavailable")
        expl = None
        if not ok:
            expl = reason or (f"{path} is {status}" if status != "ok" else f"unit of {path} is not documented")
        out.append(MetricResult(name=name, origin="provider_reported", status=status_out,
                                value=value if ok else None, unit=unit if ok else None, period_end=trade_date,
                                source_fields=[path], inputs=[InputRef(field=path, period_end=trade_date, value=raw)],
                                explanation=expl, notes=[note] if note and ok else [], **meta))

    def reason(key):  # DalalOS explains a missing P/E or P/B in <key>_reason_text
        text = market.get(f"{key}_reason_text")
        return text if isinstance(text, str) else None

    provider("pe", "market.pe", market.get("pe"), MULTIPLE, reason=reason("pe"),
             note=f"EPS basis: {market.get('pe_eps_basis')}" if market.get("pe_eps_basis") else None)
    provider("pb", "market.pb", market.get("pb"), MULTIPLE, reason=reason("pb"))
    currency = profile.market_currency
    provider("market_cap", "market.market_cap", market.get("market_cap"), currency,
             note="DalalOS documents market_cap in rupees", reason=None if currency else "market currency not reported")
    provider("price", "market.price", market.get("price"), currency, note="DalalOS documents price in rupees",
             reason=None if currency else "market currency not reported")
    provider("face_value", "identity.face_value", identity.get("face_value"), None,
             reason="face value is reported but its unit is not documented")
    bse = market.get("bse_reported") if isinstance(market.get("bse_reported"), dict) else {}
    for key in ("roe", "operating_margin", "net_margin"):
        provider(f"bse_reported_{key}", f"market.bse_reported.{key}", bse.get(key), FRACTION,
                 note="BSE-reported via DalalOS; documented as a fraction")
    for name, why in (("roa", "not in the DalalOS profile response"), ("roce_reported", "not in the DalalOS profile "
                      "response"), ("ev_ebitda", "not in the DalalOS profile response"),
                      ("sector_benchmarks", "DalalOS profile does not report sector benchmark ratios")):
        out.append(MetricResult(name=name, origin="provider_reported", status="unavailable", explanation=why, **meta))
    return out


# ------------------------------------------------------------------ shareholding
SHAREHOLDING_CATEGORIES = ("promoter_pct", "fii_pct", "dii_pct", "public_pct", "retail_and_other_pct",
                           "non_promoter_pct")
PROVIDER_CHANGE_FIELDS = ("promoter_pct_change_pp", "fii_pct_change_pp", "dii_pct_change_pp",
                          "retail_and_other_pct_change_pp", "non_promoter_pct_change_pp", "pledged_pct_change_pp")
_SH_NOTE = ("categories are reported by DalalOS and never added together; mutual funds (mf_pct) are reported "
            "separately and are not added to DII")


def shareholding(sh: Shareholding) -> list[MetricResult]:
    """Latest holdings, percentage-point changes (QoQ, 1y, 3y), relative changes, provider-reported changes."""
    dated = sorted((p for p in sh.periods if p.period_end), key=lambda p: p.period_end, reverse=True)
    meta = dict(source=sh.meta.source, as_of=sh.meta.as_of, stale=sh.meta.stale)
    out = []
    if not dated:
        out.append(MetricResult(name="shareholding", origin="provider_reported", status="unavailable",
                                explanation="no dated shareholding periods in the response", **meta))
        return out
    latest = dated[0]

    def find(months_back):
        target = _month_index(latest.period_end) - months_back
        return next((p for p in dated if _month_index(p.period_end) == target), None)

    for cat in SHAREHOLDING_CATEGORIES:
        if cat not in latest.values and cat not in latest.raw:
            continue
        cur = latest.values.get(cat)
        ref = InputRef(field=f"periods[].{cat}", period_end=latest.period_end, value=latest.raw.get(cat), unit=PERCENT)
        status = "ok" if cur is not None else ("unresolved" if cat in latest.unresolved else "unavailable")
        out.append(MetricResult(name=cat, origin="provider_reported", status=status, value=cur,
                                unit=PERCENT if cur is not None else None, period_end=latest.period_end,
                                filed_at=latest.filed_at, source_fields=[ref.field], inputs=[ref],
                                explanation=None if cur is not None else f"{cat} is {status}",
                                notes=[_SH_NOTE], **meta))
        for label, months in (("qoq", 3), ("1y", 12), ("3y", 36)):
            prev = find(months)
            name = f"{cat}_change_{label}_pp"
            formula = f"{cat}(latest) - {cat}({months} months earlier), in percentage points"
            common = dict(name=name, origin="qtap_calculated", period_end=latest.period_end, formula=formula,
                          source_fields=[ref.field], **meta)
            if prev is None:
                out.append(MetricResult(status="unavailable", explanation=f"no period {months} months earlier "
                                        "in the response", inputs=[ref], **common))
                continue
            old = prev.values.get(cat)
            refs = [ref, InputRef(field=f"periods[].{cat}", period_end=prev.period_end, value=prev.raw.get(cat),
                                  unit=PERCENT)]
            if cur is None or old is None:
                out.append(MetricResult(status="unavailable", explanation="a holding value is missing",
                                        compared_period_end=prev.period_end, inputs=refs, **common))
                continue
            out.append(MetricResult(status="ok", value=cur - old, unit=PERCENTAGE_POINTS,
                                    compared_period_end=prev.period_end, inputs=refs, **common))
            if label == "1y":
                rel = dict(common, name=f"{cat}_relative_change_1y",
                           formula=f"({cat}(latest) - {cat}(12 months earlier)) / {cat}(12 months earlier)")
                if old <= 0:
                    out.append(MetricResult(status="not_meaningful", explanation="base holding is zero",
                                            compared_period_end=prev.period_end, inputs=refs, **rel))
                else:
                    out.append(MetricResult(status="ok", value=(cur - old) / old, unit=FRACTION,
                                            compared_period_end=prev.period_end, inputs=refs,
                                            notes=["relative change, not percentage points"], **rel))
    mf = sh.latest.get("mf_pct")
    if mf is not None:
        out.append(MetricResult(name="mf_pct", origin="provider_reported", status="ok" if mf.value is not None else
                                "unavailable", value=mf.value, unit=PERCENT if mf.value is not None else None,
                                period_end=mf.period_end, source_fields=["latest.mf_pct.value"],
                                explanation=None if mf.value is not None else "latest.mf_pct is missing",
                                notes=[_SH_NOTE, "per-period mutual-fund holdings are not in the response, so no "
                                                 "change is calculated"], **meta))
    out.append(MetricResult(name="pledged_pct", origin="provider_reported", status="unavailable",
                            explanation="a per-period pledged percentage field has not been verified; DalalOS's "
                                        "own pledged_pct_change_pp is reported below", **meta))
    for field in PROVIDER_CHANGE_FIELDS:
        if field not in latest.raw:
            continue
        value, status = number_or_none(latest.raw.get(field))
        out.append(MetricResult(name=f"provider_{field}", origin="provider_reported",
                                status="ok" if status == "ok" else ("unresolved" if status == "unresolved"
                                                                    else "unavailable"),
                                value=value, unit=PERCENTAGE_POINTS if status == "ok" else None,
                                period_end=latest.period_end, source_fields=[f"periods[].{field}"],
                                inputs=[InputRef(field=f"periods[].{field}", period_end=latest.period_end,
                                                 value=latest.raw.get(field))],
                                explanation=None if status == "ok" else f"{field} is {status}",
                                notes=["DalalOS-reported change; its comparison period is not documented"], **meta))
    return out


# ------------------------------------------------------------------ report
class FundamentalAnalysis(BaseModel):
    company_class: CompanyClass
    growth: list[MetricResult] = Field(default_factory=list)
    profitability: list[MetricResult] = Field(default_factory=list)
    financial_health: list[MetricResult] = Field(default_factory=list)
    cash_flow: list[MetricResult] = Field(default_factory=list)
    valuation: list[MetricResult] = Field(default_factory=list)
    shareholding: list[MetricResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def all_metrics(self) -> list[MetricResult]:
        return [*self.growth, *self.profitability, *self.financial_health, *self.cash_flow, *self.valuation,
                *self.shareholding]


def _financials_warnings(label: str, fin: Financials) -> list[str]:
    w = []
    if fin.scope_mismatch:
        w.append(f"{label}: requested {fin.requested_statement_type} statements but DalalOS served "
                 f"{fin.served_statement_type}")
    if fin.periods_with_other_statement_type:
        w.append(f"{label}: some periods carry a different statement type and are not compared with the others")
    if fin.meta.stale:
        w.append(f"{label}: DalalOS marks the data as stale")
    if fin.truncated:
        w.append(f"{label}: the response is truncated ({fin.returned_rows} of {fin.total_rows} periods)")
    return w


def analyze(quarterly: Financials | None = None, annual: Financials | None = None,
            profile: CompanyProfile | None = None, holdings: Shareholding | None = None,
            company_class: CompanyClass | None = None,
            cash_flow_fields: CashFlowFields = VERIFIED_CASH_FLOW_FIELDS, *,
            half_yearly: Financials | None = None) -> FundamentalAnalysis:
    """Run every analysis on whatever inputs are given. Each response is analysed on its own.

    Balance-sheet metrics run on every response that has balance sheets (DalalOS files them
    mostly half-yearly); ROE, ROCE and cash flow need annual periods.
    """
    fin_type = next((f.raw.get("company_type") for f in (annual, half_yearly, quarterly)
                     if f and f.raw.get("company_type")), None)
    cls = classify_company((profile.company_type if profile else None) or fin_type,
                           profile.sector if profile else None, profile.industry if profile else None,
                           override=company_class)
    report = FundamentalAnalysis(company_class=cls)
    if quarterly:
        report.warnings += _financials_warnings("quarterly", quarterly)
        for key in GROWTH_METRICS:
            report.growth += growth(quarterly, key, "yoy") + growth(quarterly, key, "qoq")
        report.profitability += profitability(quarterly, cls)
        report.financial_health += financial_health(quarterly, cls)
    if half_yearly:
        report.warnings += _financials_warnings("half-yearly", half_yearly)
        for key in GROWTH_METRICS:
            report.growth += growth(half_yearly, key, "yoy")
        report.profitability += profitability(half_yearly, cls)
        report.financial_health += financial_health(half_yearly, cls)
    if annual:
        report.warnings += _financials_warnings("annual", annual)
        for key in GROWTH_METRICS:
            report.growth += growth(annual, key, "annual") + [cagr(annual, key)]
        report.profitability += profitability(annual, cls)
        report.financial_health += financial_health(annual, cls)
        report.cash_flow += cash_flow(annual, cash_flow_fields, cls)
    if quarterly and annual and quarterly.served_statement_type != annual.served_statement_type:
        report.warnings.append(f"quarterly data is {quarterly.served_statement_type} but annual data is "
                               f"{annual.served_statement_type}; they are analysed separately")
    if profile:
        report.valuation += valuation(profile)
    if holdings:
        report.shareholding += shareholding(holdings)
    if cls == "unknown":
        report.warnings.append("company type unknown: industrial metrics were calculated; confirm they apply")
    return report
