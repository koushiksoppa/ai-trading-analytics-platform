"""Fundamental analytics engine (phase 2). Offline, deterministic.

ALL FIXTURES ARE SYNTHETIC: made-up companies and round numbers chosen so every expected value
can be checked by hand. They follow the DalalOS field paths used by the engine and are not
market data. Expected values are written out in the comments next to each assertion.
"""

import copy
import random
from datetime import date

import pytest

from qtap.fundamentals import analytics as A
from qtap.fundamentals.metrics import (FRACTION, MULTIPLE, PERCENTAGE_POINTS, MetricResult, amount_ratio,
                                       convert_amount, unit_problem)
from qtap.fundamentals.models import (CompanyProfile, Financials, ResponseMeta, Shareholding, UnitInfo,
                                      unit_from_definitions)

DEFS_INR = {"income": {k: {"measure": k, "unit": "INR"} for k in (
    "revenue_from_operations", "operating_income", "ebitda", "net_income", "net_income_owners",
    "ebit_ex_other_income")} | {"eps": {"measure": "EPS", "unit": "INR per share"}},
    "balance_sheet": {k: {"measure": k, "unit": "INR"} for k in ("total_assets", "stockholders_equity",
                                                                  "total_debt", "cash")},
    "ratios": {"net_margin": {"unit": "fraction"}}}


def meta(endpoint="/stocks/SYN/financials", **kw):
    return ResponseMeta(endpoint=endpoint, source="bse-xbrl", stale=False, as_of="2026-09-30",
                        cached_at="2026-10-01T00:00:00Z", data_age_seconds=60, **kw)


def period(end, months, statement="consolidated", income=None, bs=None, ratios=None, **extra):
    return {"period_end": end, "months": months, "statement_type": statement, "fiscal_label": f"P {end}",
            "source": "bse-xbrl", "filed_at": f"{end}T18:00:00Z", "income": income or {}, "balance_sheet": bs,
            "ratios": ratios or {}, **extra}


def financials(periods, statement="consolidated", period_type="quarterly", definitions=None, requested=None,
               **data):
    body = {"isin": "INE000S01010", "name": "Synthetic Industries Ltd", "nse_symbol": "SYN",
            "statement_type": statement, "period_type": period_type, "currency": "INR",
            "statement_scope": {"requested": requested or statement, "served": statement},
            "periods": periods, "definitions": DEFS_INR if definitions is None else definitions, **data}
    return Financials.from_response(body, meta(), requested or statement, period_type)


# ---- synthetic quarterly statements (INR) --------------------------------------------------------------
Q = [period("2026-09-30", 3, income={"revenue_from_operations": 1200.0, "operating_income": 300.0, "ebitda": 360.0,
                                     "net_income": 240.0, "eps": 12.0}, ratios={"net_margin": 0.19}),
     period("2026-06-30", 3, income={"revenue_from_operations": 1100.0, "operating_income": 264.0,
                                     "net_income": 220.0, "eps": 11.0}),
     period("2026-03-31", 3, income={"revenue_from_operations": 1050.0}),
     period("2025-12-31", 3, income={"revenue_from_operations": 1000.0}),
     period("2025-09-30", 3, income={"revenue_from_operations": 1000.0, "operating_income": 250.0,
                                     "net_income": 200.0, "eps": 10.0})]

# ---- synthetic annual statements (INR), fiscal years ending 31 March ----------------------------------
Y = [period("2026-03-31", 12, income={"revenue_from_operations": 4400.0, "operating_income": 1000.0,
                                      "net_income": 900.0, "net_income_owners": 880.0,
                                      "ebit_ex_other_income": 1200.0, "eps": 44.0},
            bs={"total_assets": 9000.0, "stockholders_equity": 5000.0, "total_debt": 1000.0}),
     period("2025-03-31", 12, income={"revenue_from_operations": 4000.0, "net_income": 800.0,
                                      "net_income_owners": 780.0, "ebit_ex_other_income": 1100.0, "eps": 40.0},
            bs={"total_assets": 8000.0, "stockholders_equity": 4600.0, "total_debt": 1200.0}),
     period("2024-03-31", 12, income={"revenue_from_operations": 3600.0, "eps": 36.0}),
     period("2023-03-31", 12, income={"revenue_from_operations": 3025.0, "eps": 30.0})]


def by_name(results, name, period_end=None):
    hits = [r for r in results if r.name == name and (period_end is None or r.period_end == date.fromisoformat(
        period_end))]
    assert len(hits) == 1, f"{name} {period_end}: {len(hits)} results"
    return hits[0]


# ------------------------------------------------------------------ growth
def test_quarterly_yoy_compares_the_same_quarter_last_year():
    r = by_name(A.growth(financials(Q), "revenue", "yoy"), "revenue_growth_yoy", "2026-09-30")
    assert r.status == "ok" and r.value == pytest.approx(0.20)          # 1200 / 1000 - 1
    assert r.compared_period_end == date(2025, 9, 30) and r.unit == FRACTION
    assert r.origin == "qtap_calculated" and r.source_fields == ["income.revenue_from_operations"]
    assert [i.value for i in r.inputs] == [1200.0, 1000.0] and r.inputs[0].unit == "INR"
    assert (r.statement_type, r.period_months, r.currency, r.source, r.as_of, r.stale) == (
        "consolidated", 3, "INR", "bse-xbrl", "2026-09-30", False)
    assert r.filed_at == "2026-09-30T18:00:00Z" and r.period_label == "P 2026-09-30"


def test_quarterly_yoy_unavailable_when_last_years_quarter_is_missing():
    r = by_name(A.growth(financials(Q), "revenue", "yoy"), "revenue_growth_yoy", "2026-06-30")
    assert r.status == "unavailable" and r.value is None and "12 months earlier" in r.explanation


def test_qoq_compares_consecutive_quarters_only():
    res = A.growth(financials(Q), "revenue", "qoq")
    assert by_name(res, "revenue_growth_qoq", "2026-09-30").value == pytest.approx(1200 / 1100 - 1)  # 0.0909...
    assert by_name(res, "revenue_growth_qoq", "2026-03-31").value == pytest.approx(0.05)            # 1050/1000-1
    gap = financials([p for p in Q if p["period_end"] != "2026-06-30"])
    r = by_name(A.growth(gap, "revenue", "qoq"), "revenue_growth_qoq", "2026-09-30")
    assert r.status == "unavailable" and r.value is None  # not compared with 2026-03-31 across the gap


@pytest.mark.parametrize("key, expected", [("revenue", 0.2), ("operating_profit", 0.2), ("net_profit", 0.2),
                                           ("eps", 0.2)])
def test_revenue_earnings_and_eps_growth(key, expected):
    # 1200/1000, 300/250, 240/200, 12/10 - 1 = 0.2 each
    r = by_name(A.growth(financials(Q), key, "yoy"), f"{key}_growth_yoy", "2026-09-30")
    assert r.status == "ok" and r.value == pytest.approx(expected)


def test_eps_growth_uses_the_eps_unit_from_definitions():
    r = by_name(A.growth(financials(Q), "eps", "yoy"), "eps_growth_yoy", "2026-09-30")
    assert r.inputs[0].unit == "INR per share"


def test_annual_growth_compares_consecutive_fiscal_years():
    res = A.growth(financials(Y, period_type="annual"), "revenue", "annual")
    assert by_name(res, "revenue_growth_annual", "2026-03-31").value == pytest.approx(0.10)   # 4400/4000-1
    assert by_name(res, "revenue_growth_annual", "2025-03-31").value == pytest.approx(4000 / 3600 - 1)
    assert by_name(res, "revenue_growth_annual", "2023-03-31").status == "unavailable"
    assert A.growth(financials(Q), "revenue", "annual") == []   # quarterly periods are never annualised


def test_cagr_uses_actual_elapsed_time():
    r = A.cagr(financials(Y, period_type="annual"), "revenue")
    days = 365 + 366 + 365                                   # 2023-03-31 -> 2026-03-31 includes 29 Feb 2024
    assert r.status == "ok" and r.value == pytest.approx((4400 / 3025) ** (365.25 / days) - 1)
    assert r.value == pytest.approx(0.1330, abs=5e-4)         # by hand: 1.4545 ** (1/3.0007) - 1
    assert r.compared_period_end == date(2023, 3, 31) and r.unit == "fraction per year"
    two = A.cagr(financials(Y, period_type="annual"), "revenue", years=2)
    assert two.compared_period_end == date(2024, 3, 31)
    assert two.value == pytest.approx((4400 / 3600) ** (365.25 / 730) - 1)   # 2024-03-31 -> 2026-03-31: 730 days
    assert A.cagr(financials(Y, period_type="annual"), "revenue", years=5).status == "unavailable"


def test_growth_from_zero_or_negative_base_is_not_meaningful():
    fin = financials([period("2026-09-30", 3, income={"net_income": 50.0}),
                      period("2025-09-30", 3, income={"net_income": -20.0})])
    r = by_name(A.growth(fin, "net_profit", "yoy"), "net_profit_growth_yoy", "2026-09-30")
    assert r.status == "not_meaningful" and r.value is None


def test_missing_figure_is_not_zero():
    fin = financials([period("2026-09-30", 3, income={"revenue_from_operations": 1200.0}),
                      period("2025-09-30", 3, income={"revenue_from_operations": None})])
    r = by_name(A.growth(fin, "revenue", "yoy"), "revenue_growth_yoy", "2026-09-30")
    assert r.status == "unavailable" and r.value is None and "2025-09-30" in r.explanation


def test_unresolved_value_shape_is_reported():
    fin = financials([period("2026-09-30", 3, income={"eps": {"basic": 12.0}}),
                      period("2025-09-30", 3, income={"eps": 10.0})])
    assert by_name(A.growth(fin, "eps", "yoy"), "eps_growth_yoy", "2026-09-30").status == "unresolved"


# ------------------------------------------------------------------ comparability
def test_consolidated_and_standalone_periods_are_never_compared():
    mixed = copy.deepcopy(Q)
    mixed[4]["statement_type"] = "standalone"
    r = by_name(A.growth(financials(mixed), "revenue", "yoy"), "revenue_growth_yoy", "2026-09-30")
    assert r.status == "unavailable" and "statement types differ" in r.explanation


def test_annual_and_quarterly_periods_are_never_compared():
    mixed = [period("2026-03-31", 12, income={"revenue_from_operations": 4400.0}),
             period("2025-03-31", 3, income={"revenue_from_operations": 1000.0})]
    r = by_name(A.growth(financials(mixed), "revenue", "yoy"), "revenue_growth_yoy", "2026-03-31")
    assert r.status == "unavailable"


def test_different_flow_basis_is_not_compared():
    a = [period("2026-09-30", 6, income={"revenue_from_operations": 2300.0}, flow_basis="cumulative"),
         period("2025-09-30", 6, income={"revenue_from_operations": 2000.0}, flow_basis="discrete")]
    r = by_name(A.growth(financials(a), "revenue", "yoy"), "revenue_growth_yoy", "2026-09-30")
    assert r.status == "unavailable" and "flow_basis" in r.explanation


def test_period_length_is_inferred_from_dates_when_months_is_absent():
    a = [period("2026-09-30", None, income={"revenue_from_operations": 110.0}, period_start="2026-07-01"),
         period("2025-09-30", None, income={"revenue_from_operations": 100.0}, period_start="2025-07-01")]
    r = by_name(A.growth(financials(a), "revenue", "yoy"), "revenue_growth_yoy", "2026-09-30")
    assert r.status == "ok" and r.period_months == 3 and r.value == pytest.approx(0.1)


def test_separate_responses_are_analysed_separately_with_a_warning():
    q = financials(Q, statement="consolidated")
    y_standalone = [dict(p, statement_type="standalone") for p in copy.deepcopy(Y)]
    y = financials(y_standalone, statement="standalone", period_type="annual")
    report = A.analyze(quarterly=q, annual=y, company_class="non_financial")
    assert any("analysed separately" in w for w in report.warnings)
    assert {r.statement_type for r in report.growth if r.period_months == 3} == {"consolidated"}
    assert {r.statement_type for r in report.growth if r.period_months == 12} == {"standalone"}


def test_scope_mismatch_is_reported_as_a_warning():
    body_fin = financials(Q, statement="standalone", requested="consolidated")
    report = A.analyze(quarterly=body_fin, company_class="non_financial")
    assert any("requested consolidated" in w and "served standalone" in w for w in report.warnings)


# ------------------------------------------------------------------ profitability
def test_margins_and_provider_ratios_are_kept_separate():
    res = A.profitability(financials(Q), "non_financial")
    assert by_name(res, "operating_margin", "2026-09-30").value == pytest.approx(0.25)   # 300 / 1200
    assert by_name(res, "ebitda_margin", "2026-09-30").value == pytest.approx(0.30)      # 360 / 1200
    calc = by_name(res, "net_margin", "2026-09-30")
    prov = by_name(res, "provider_net_margin", "2026-09-30")
    assert calc.value == pytest.approx(0.20) and calc.origin == "qtap_calculated"     # 240 / 1200
    assert prov.value == 0.19 and prov.origin == "provider_reported" and prov.unit == FRACTION
    assert calc.formula == "income.net_income / income.revenue_from_operations"


def test_missing_margin_component_is_named():
    r = by_name(A.profitability(financials(Q), "non_financial"), "ebitda_margin", "2026-06-30")
    assert r.status == "unavailable" and "income.ebitda" in r.explanation and r.value is None


def test_gross_margin_is_unresolved_without_a_verified_cogs_field():
    r = by_name(A.profitability(financials(Q), "non_financial"), "gross_margin", "2026-09-30")
    assert r.status == "unresolved" and "cost-of-goods-sold" in r.explanation


def test_margin_with_undefined_unit_is_unresolved():
    defs = copy.deepcopy(DEFS_INR)
    del defs["income"]["operating_income"]
    r = by_name(A.profitability(financials(Q, definitions=defs), "non_financial"), "operating_margin", "2026-09-30")
    assert r.status == "unresolved" and "not defined" in r.explanation


def test_negative_revenue_margin_is_not_meaningful():
    fin = financials([period("2026-09-30", 3, income={"revenue_from_operations": -5.0, "net_income": 1.0})])
    assert by_name(A.profitability(fin, "non_financial"), "net_margin").status == "not_meaningful"


# ------------------------------------------------------------------ financial health
def test_known_answer_health_ratios():
    res = A.financial_health(financials(Y, period_type="annual"), "non_financial")
    de = by_name(res, "debt_to_equity", "2026-03-31")
    assert de.value == pytest.approx(0.2) and de.unit == MULTIPLE               # 1000 / 5000
    assert "not total liabilities" in de.notes[0]
    assert by_name(res, "debt_to_equity", "2025-03-31").value == pytest.approx(1200 / 4600)
    roe = by_name(res, "roe", "2026-03-31")
    assert roe.value == pytest.approx(880 / 4800)                               # owners' NI / avg(5000, 4600)
    roce = by_name(res, "roce", "2026-03-31")
    assert roce.value == pytest.approx(1200 / 5900)                             # EBIT / avg(6000, 5800)
    assert by_name(res, "asset_growth_yoy", "2026-03-31").value == pytest.approx(0.125)      # 9000/8000-1
    assert by_name(res, "equity_growth_yoy", "2026-03-31").value == pytest.approx(5000 / 4600 - 1)


def test_roe_needs_an_opening_balance_sheet():
    res = A.financial_health(financials(Y, period_type="annual"), "non_financial")
    r = by_name(res, "roe", "2025-03-31")       # FY24 has no balance sheet
    assert r.status == "unavailable" and r.value is None


def test_debt_to_equity_never_uses_total_liabilities():
    fin = financials([period("2026-03-31", 12, bs={"total_liabilities": 4000.0, "stockholders_equity": 5000.0})],
                     period_type="annual")
    r = by_name(A.financial_health(fin, "non_financial"), "debt_to_equity")
    assert r.status == "unavailable" and "total_debt" in r.explanation


def test_unverified_health_metrics_are_unresolved():
    res = A.financial_health(financials(Y, period_type="annual"), "non_financial")
    assert by_name(res, "current_ratio").status == "unresolved"
    assert by_name(res, "interest_coverage").status == "unresolved"


def test_quarterly_balance_sheets_missing_gives_no_ratios():
    res = A.financial_health(financials(Q), "non_financial")      # no balance sheets in quarterly periods
    assert [r.name for r in res] == ["current_ratio", "interest_coverage"]


# ------------------------------------------------------------------ units
def test_supported_scale_conversion_is_applied():
    defs = copy.deepcopy(DEFS_INR)
    defs["balance_sheet"]["stockholders_equity"]["unit"] = "INR crore"
    fin = financials([period("2026-03-31", 12, bs={"total_debt": 1_000_000_000.0, "stockholders_equity": 500.0})],
                     period_type="annual", definitions=defs)
    r = by_name(A.financial_health(fin, "non_financial"), "debt_to_equity")
    assert r.value == pytest.approx(0.2)        # 1e9 INR / (500 crore = 5e9 INR)
    assert {i.unit for i in r.inputs} == {"INR", "INR crore"}  # each input keeps its own unit


@pytest.mark.parametrize("unit", [None, "USD", "INR gazillion", "percent"])
def test_unsupported_units_are_unresolved(unit):
    defs = copy.deepcopy(DEFS_INR)
    if unit is None:
        del defs["balance_sheet"]["total_debt"]
    else:
        defs["balance_sheet"]["total_debt"]["unit"] = unit
    fin = financials([period("2026-03-31", 12, bs={"total_debt": 1.0, "stockholders_equity": 5.0})],
                     period_type="annual", definitions=defs)
    r = by_name(A.financial_health(fin, "non_financial"), "debt_to_equity")
    assert r.status == "unresolved" and r.value is None


def test_unit_helpers():
    inr = UnitInfo(section="s", field="a", unit="INR", kind="currency")
    crore = UnitInfo(section="s", field="b", unit="INR crore", kind="currency", scale="crore")
    lakh = UnitInfo(section="s", field="c", unit="INR lakh", kind="currency", scale="lakh")
    pct = UnitInfo(section="s", field="d", unit="percent", kind="percent")
    assert convert_amount(1.0, crore, inr) == 1e7 and convert_amount(100.0, lakh, crore) == pytest.approx(1.0)
    assert convert_amount(5.0, pct, inr) is None and convert_amount(5.0, inr, pct) is None
    assert amount_ratio(1.0, crore, 1e7, inr) == pytest.approx(1.0)
    assert unit_problem(inr, crore) is None and "not a recognised currency" in unit_problem(inr, pct)
    assert unit_from_definitions(DEFS_INR, "income", "missing").unit is None


def test_growth_without_unit_definition_is_unresolved():
    r = by_name(A.growth(financials(Q, definitions={}), "revenue", "yoy"), "revenue_growth_yoy", "2026-09-30")
    assert r.status == "unresolved" and "not defined" in r.explanation


# ------------------------------------------------------------------ cash flow
CF_FIELDS = A.CashFlowFields(section="cash_flow", operating="operating", investing="investing",
                             financing="financing", capex="capex", capex_sign="negative_outflow")
CF_DEFS = DEFS_INR | {"cash_flow": {k: {"unit": "INR"} for k in ("operating", "investing", "financing", "capex")}}


def cf_fin(capex=-300.0, sign="negative_outflow", cash_flow_available=True):
    p = period("2026-03-31", 12, income={"net_income": 900.0},
               cash_flow={"operating": 1000.0, "investing": -450.0, "financing": -200.0, "capex": capex},
               cash_flow_available=cash_flow_available)
    return financials([p], period_type="annual", definitions=CF_DEFS), CF_FIELDS.model_copy(update={"capex_sign": sign})


def test_cash_flow_is_unresolved_until_field_paths_are_verified():
    res = A.cash_flow(financials(Y, period_type="annual"))
    latest = [r for r in res if r.period_end == date(2026, 3, 31)]
    assert {r.name: r.status for r in latest} == {
        "operating_cash_flow": "unresolved", "investing_cash_flow": "unresolved",
        "financing_cash_flow": "unresolved", "ocf_to_net_income": "unresolved", "free_cash_flow": "unresolved"}
    assert all(r.value is None for r in latest)


def test_free_cash_flow_with_negative_capex_convention():
    fin, fields = cf_fin(-300.0, "negative_outflow")
    res = A.cash_flow(fin, fields, "non_financial")
    fcf = by_name(res, "free_cash_flow")
    assert fcf.value == pytest.approx(700.0) and fcf.unit == "INR"              # 1000 - 300
    assert by_name(res, "operating_cash_flow").origin == "provider_reported"
    assert by_name(res, "investing_cash_flow").value == -450.0                  # sign as reported
    assert by_name(res, "ocf_to_net_income").value == pytest.approx(1000 / 900)


def test_free_cash_flow_with_positive_capex_convention():
    fin, fields = cf_fin(300.0, "positive_outflow")
    assert by_name(A.cash_flow(fin, fields, "non_financial"), "free_cash_flow").value == pytest.approx(700.0)


@pytest.mark.parametrize("capex, sign", [(300.0, "negative_outflow"), (-300.0, "positive_outflow")])
def test_inconsistent_capex_sign_is_unresolved(capex, sign):
    fin, fields = cf_fin(capex, sign)
    r = by_name(A.cash_flow(fin, fields, "non_financial"), "free_cash_flow")
    assert r.status == "unresolved" and "capex is" in r.explanation


def test_investing_cash_flow_is_never_used_as_capex():
    fin, _ = cf_fin()
    no_capex = CF_FIELDS.model_copy(update={"capex": None})
    r = by_name(A.cash_flow(fin, no_capex, "non_financial"), "free_cash_flow")
    assert r.status == "unresolved" and "never used as a substitute" in r.explanation


def test_unknown_capex_sign_convention_blocks_fcf():
    fin, _ = cf_fin()
    r = by_name(A.cash_flow(fin, CF_FIELDS.model_copy(update={"capex_sign": None}), "non_financial"),
                "free_cash_flow")
    assert r.status == "unresolved" and "sign convention" in r.explanation


def test_cash_flow_unavailable_flag_is_respected():
    fin, fields = cf_fin(cash_flow_available=False)
    res = A.cash_flow(fin, fields, "non_financial")
    assert by_name(res, "operating_cash_flow").status == "unavailable"


# ------------------------------------------------------------------ banks and NBFCs
@pytest.mark.parametrize("labels", [{"industry": "Banks"}, {"company_type": "NBFC"},
                                    {"sector": "Financial Services"}, {"industry": "Housing Finance"}])
def test_financial_companies_are_detected(labels):
    assert A.classify_company(**labels) == "financial"


def test_classification_defaults():
    assert A.classify_company(sector="Information Technology") == "non_financial"
    assert A.classify_company() == "unknown"
    assert A.classify_company(industry="Banks", override="non_financial") == "non_financial"


def test_industrial_metrics_are_not_applicable_to_banks():
    y = financials(Y, period_type="annual")
    health = A.financial_health(y, "financial")
    assert by_name(health, "debt_to_equity", "2026-03-31").status == "not_applicable"
    assert by_name(health, "roce", "2026-03-31").status == "not_applicable"
    assert by_name(health, "current_ratio").status == "not_applicable"
    assert by_name(health, "roe", "2026-03-31").status == "ok"        # ROE still applies to lenders
    prof = A.profitability(y, "financial")
    for name in ("operating_margin", "ebitda_margin", "gross_margin"):
        assert by_name(prof, name, "2026-03-31").status == "not_applicable"
    fin, fields = cf_fin()
    assert by_name(A.cash_flow(fin, fields, "financial"), "free_cash_flow").status == "not_applicable"


# ------------------------------------------------------------------ valuation
PROFILE = {"identity": {"isin": "INE000S01010", "name": "Synthetic Industries Ltd", "nse_symbol": "SYN",
                        "sector": "Information Technology", "industry": "Software", "face_value": 1},
           "market": {"price": 1000.0, "market_cap": 1.0e12, "pe": 25.0, "pb": 10.0, "currency": "INR",
                      "source": "nse-bhavcopy", "trade_date": "2026-12-18", "pe_eps_basis": "ttm",
                      "bse_reported": {"roe": 0.45, "operating_margin": 0.26, "net_margin": None}}}


def profile(**market_overrides):
    body = copy.deepcopy(PROFILE)
    body["market"].update(market_overrides)
    return CompanyProfile.from_response(body, meta("/stocks/SYN/profile", reason_code=None))


def test_provider_valuation_is_preserved_not_recalculated():
    res = A.valuation(profile())
    pe = by_name(res, "pe")
    assert pe.value == 25.0 and pe.origin == "provider_reported" and pe.unit == MULTIPLE
    assert pe.period_end == date(2026, 12, 18) and pe.source == "nse-bhavcopy" and pe.as_of == "2026-09-30"
    assert "EPS basis: ttm" in pe.notes
    assert by_name(res, "market_cap").value == 1.0e12 and by_name(res, "market_cap").unit == "INR"
    assert by_name(res, "bse_reported_roe").value == 0.45
    assert by_name(res, "bse_reported_net_margin").status == "unavailable"
    for name in ("roa", "roce_reported", "ev_ebitda", "sector_benchmarks"):
        assert by_name(res, name).status == "unavailable"


def test_face_value_is_kept_but_unit_is_unresolved():
    r = by_name(A.valuation(profile()), "face_value")
    assert r.status == "unresolved" and r.value is None and r.inputs[0].value == 1


def test_missing_pe_uses_provider_reason():
    r = by_name(A.valuation(profile(pe=None, pe_reason_text="loss-making: P/E not meaningful")), "pe")
    assert r.status == "unavailable" and r.explanation == "loss-making: P/E not meaningful"


def test_market_cap_without_currency_is_unresolved():
    assert by_name(A.valuation(profile(currency=None)), "market_cap").status == "unresolved"


# ------------------------------------------------------------------ shareholding
def sh_period(end, promoter, fii, dii, public, **extra):
    return {"period_end": end, "source": "bse-shp", "status": "original", "promoter_pct": promoter,
            "fii_pct": fii, "dii_pct": dii, "public_pct": public, **extra}


QUARTERS = ["2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31", "2025-09-30", "2025-06-30", "2025-03-31",
            "2024-12-31", "2024-09-30", "2024-06-30", "2024-03-31", "2023-12-31", "2023-09-30"]


def holdings(n=13, mf=7.0):
    periods = []
    for k, end in enumerate(QUARTERS[:n]):
        promoter = {0: 71.0, 1: 71.5, 4: 72.0, 12: 73.0}.get(k, 72.5)
        fii = {0: 12.0, 4: 10.0}.get(k, 11.0)
        extra = {"promoter_pct_change_pp": -0.5, "pledged_pct_change_pp": 0.0} if k == 0 else {}
        periods.append(sh_period(end, promoter, fii, 10.0, 29.0, **extra))
    body = {"isin": "INE000S01010", "name": "Synthetic Industries Ltd", "nse_symbol": "SYN", "periods": periods,
            "latest": {"mf_pct": {"value": mf, "period_end": QUARTERS[0]},
                       "dii_pct": {"value": 10.0, "period_end": QUARTERS[0]}}}
    return Shareholding.from_response(body, meta("/stocks/SYN/shareholding"))


def test_percentage_point_changes():
    res = A.shareholding(holdings())
    assert by_name(res, "promoter_pct").value == 71.0
    assert by_name(res, "promoter_pct_change_qoq_pp").value == pytest.approx(-0.5)   # 71.0 - 71.5
    assert by_name(res, "promoter_pct_change_1y_pp").value == pytest.approx(-1.0)    # 71.0 - 72.0
    assert by_name(res, "promoter_pct_change_3y_pp").value == pytest.approx(-2.0)    # 71.0 - 73.0
    assert by_name(res, "promoter_pct_change_1y_pp").unit == PERCENTAGE_POINTS
    assert by_name(res, "promoter_pct_change_1y_pp").compared_period_end == date(2025, 9, 30)


def test_percentage_points_and_relative_change_are_distinct():
    res = A.shareholding(holdings())
    pp = by_name(res, "fii_pct_change_1y_pp")
    rel = by_name(res, "fii_pct_relative_change_1y")
    assert pp.value == pytest.approx(2.0) and pp.unit == PERCENTAGE_POINTS      # 12 - 10
    assert rel.value == pytest.approx(0.2) and rel.unit == FRACTION              # (12 - 10) / 10


def test_three_year_change_needs_enough_periods():
    res = A.shareholding(holdings(n=6))
    assert by_name(res, "promoter_pct_change_3y_pp").status == "unavailable"
    assert by_name(res, "promoter_pct_change_1y_pp").status == "ok"


def test_mutual_funds_are_not_added_to_dii():
    res = A.shareholding(holdings(mf=7.0))
    assert by_name(res, "dii_pct").value == 10.0 and by_name(res, "mf_pct").value == 7.0
    assert all(r.value != pytest.approx(17.0) for r in res if r.value is not None)   # 10 + 7 never appears
    assert not any("mf" in r.name and "change" in r.name for r in res)               # no per-period MF data
    assert "not added to DII" in by_name(res, "dii_pct").notes[0]


def test_provider_reported_changes_and_pledges():
    res = A.shareholding(holdings())
    prov = by_name(res, "provider_promoter_pct_change_pp")
    assert prov.value == -0.5 and prov.origin == "provider_reported" and prov.unit == PERCENTAGE_POINTS
    assert by_name(res, "provider_pledged_pct_change_pp").value == 0.0             # a reported zero is kept
    assert by_name(res, "pledged_pct").status == "unavailable"


def test_missing_holding_value_gives_unavailable_change():
    h = holdings()
    h.periods[4].values["fii_pct"] = None
    assert by_name(A.shareholding(h), "fii_pct_change_1y_pp").status == "unavailable"


# ------------------------------------------------------------------ results, report, determinism
def test_unavailable_metric_cannot_carry_a_value():
    with pytest.raises(ValueError):
        MetricResult(name="x", origin="qtap_calculated", status="unavailable", value=0.0)
    with pytest.raises(ValueError):
        MetricResult(name="x", origin="qtap_calculated", status="ok", value=None)


def test_classification_of_results():
    res = A.valuation(profile())
    assert by_name(res, "pe").classification == "provider_reported"
    assert by_name(res, "roa").classification == "unavailable"
    calc = by_name(A.growth(financials(Q), "revenue", "yoy"), "revenue_growth_yoy", "2026-09-30")
    assert calc.classification == "qtap_calculated"


def test_full_report_and_no_value_without_ok_status():
    report = A.analyze(quarterly=financials(Q), annual=financials(Y, period_type="annual"), profile=profile(),
                       holdings=holdings())
    assert report.company_class == "non_financial"                 # from the profile sector
    metrics = report.all_metrics()
    assert len(metrics) > 100
    assert all((m.value is None) == (m.status != "ok") for m in metrics)
    assert {m.origin for m in metrics} == {"provider_reported", "qtap_calculated"}


def test_results_are_deterministic_and_independent_of_period_order():
    y_shuffled = copy.deepcopy(Y)
    random.Random(0).shuffle(y_shuffled)
    q_shuffled = copy.deepcopy(Q)
    random.Random(1).shuffle(q_shuffled)
    a = A.analyze(quarterly=financials(Q), annual=financials(Y, period_type="annual"), profile=profile(),
                  holdings=holdings()).model_dump()
    b = A.analyze(quarterly=financials(Q), annual=financials(Y, period_type="annual"), profile=profile(),
                  holdings=holdings()).model_dump()
    c = A.analyze(quarterly=financials(q_shuffled), annual=financials(y_shuffled, period_type="annual"),
                  profile=profile(), holdings=holdings()).model_dump()
    assert a == b == c


@pytest.mark.parametrize("text, code", [("INR", "INR"), ("INR crore", "INR"), ("rupees in lakh", "INR"),
                                        ("₹ million", "INR"), ("INR gazillion", None), ("INR per share", None),
                                        ("USD", None), (None, None)])
def test_only_fully_recognised_amount_units_are_combined(text, code):
    from qtap.fundamentals.metrics import currency_code
    from qtap.fundamentals.models import classify_unit

    kind, scale = classify_unit(text)
    assert currency_code(UnitInfo(section="s", field="f", unit=text, kind=kind, scale=scale)) == code


# ================================================================== financial edge cases
# Synthetic known-answer cases; expected values are worked out in the comments.
def two_quarters(cur, prev, field="net_income", **inc):
    return financials([period("2026-09-30", 3, income={field: cur, "revenue_from_operations": 1000.0, **inc}),
                       period("2025-09-30", 3, income={field: prev, "revenue_from_operations": 1000.0})])


def test_zero_revenue_margin_is_not_meaningful():
    fin = financials([period("2026-09-30", 3, income={"revenue_from_operations": 0.0, "net_income": 10.0,
                                                      "operating_income": 5.0, "ebitda": 8.0})])
    res = A.profitability(fin, "non_financial")
    for name in ("net_margin", "operating_margin", "ebitda_margin"):
        r = by_name(res, name)
        assert r.status == "not_meaningful" and r.value is None and "zero or negative" in r.explanation


def test_negative_margin_with_positive_revenue_is_valid():
    fin = financials([period("2026-09-30", 3, income={"revenue_from_operations": 1000.0, "net_income": -50.0,
                                                      "ebitda": -20.0})])
    res = A.profitability(fin, "non_financial")
    assert by_name(res, "net_margin").value == pytest.approx(-0.05)     # -50 / 1000
    assert by_name(res, "ebitda_margin").value == pytest.approx(-0.02)  # -20 / 1000


def test_loss_to_profit_is_not_presented_as_growth():
    res = A.growth(two_quarters(50.0, -100.0), "net_profit", "yoy")
    g = by_name(res, "net_profit_growth_yoy", "2026-09-30")
    c = by_name(res, "net_profit_change_yoy", "2026-09-30")
    assert g.status == "not_meaningful" and g.value is None and "loss" in g.explanation
    assert c.status == "ok" and c.value == pytest.approx(150.0) and c.unit == "INR"   # 50 - (-100)
    assert c.compared_period_end == date(2025, 9, 30)


def test_profit_to_loss_is_not_presented_as_a_percentage():
    res = A.growth(two_quarters(-50.0, 100.0), "net_profit", "yoy")
    g = by_name(res, "net_profit_growth_yoy", "2026-09-30")
    c = by_name(res, "net_profit_change_yoy", "2026-09-30")
    assert g.status == "not_meaningful" and g.value is None and "profit" in g.explanation  # not -150 %
    assert c.value == pytest.approx(-150.0)                                                # -50 - 100


def test_narrower_loss_has_a_change_but_no_growth():
    res = A.growth(two_quarters(-50.0, -100.0), "net_profit", "yoy")
    assert by_name(res, "net_profit_growth_yoy", "2026-09-30").status == "not_meaningful"
    assert by_name(res, "net_profit_change_yoy", "2026-09-30").value == pytest.approx(50.0)  # -50 - (-100)


def test_growth_from_zero_base_keeps_the_absolute_change():
    res = A.growth(two_quarters(40.0, 0.0), "net_profit", "yoy")
    assert by_name(res, "net_profit_growth_yoy", "2026-09-30").status == "not_meaningful"
    assert by_name(res, "net_profit_change_yoy", "2026-09-30").value == pytest.approx(40.0)


def test_positive_growth_and_change_together():
    res = A.growth(two_quarters(120.0, 100.0), "net_profit", "yoy")
    assert by_name(res, "net_profit_growth_yoy", "2026-09-30").value == pytest.approx(0.2)   # 120/100 - 1
    assert by_name(res, "net_profit_change_yoy", "2026-09-30").value == pytest.approx(20.0)  # 120 - 100


def test_profit_falling_to_zero_is_minus_one_hundred_percent():
    res = A.growth(two_quarters(0.0, 100.0), "net_profit", "yoy")
    assert by_name(res, "net_profit_growth_yoy", "2026-09-30").value == pytest.approx(-1.0)  # 0/100 - 1


def test_eps_change_keeps_the_per_share_unit():
    fin = financials([period("2026-09-30", 3, income={"eps": -1.5}), period("2025-09-30", 3, income={"eps": 2.0})])
    res = A.growth(fin, "eps", "yoy")
    assert by_name(res, "eps_growth_yoy", "2026-09-30").status == "not_meaningful"
    c = by_name(res, "eps_change_yoy", "2026-09-30")
    assert c.value == pytest.approx(-3.5) and c.unit == "INR per share"                     # -1.5 - 2.0


def test_change_is_unavailable_when_growth_is():
    res = A.growth(financials(Q), "revenue", "yoy")
    c = by_name(res, "revenue_change_yoy", "2026-06-30")       # no same quarter last year
    assert c.status == "unavailable" and c.value is None and c.unit is None


def annual(values, field="revenue_from_operations", ends=("2026-03-31", "2023-03-31")):
    return financials([period(e, 12, income={field: v}) for e, v in zip(ends, values)], period_type="annual")


@pytest.mark.parametrize("start, end", [(0.0, 100.0), (-50.0, 100.0), (100.0, -20.0), (100.0, 0.0)])
def test_cagr_with_zero_or_negative_values_is_not_meaningful(start, end):
    r = A.cagr(annual([end, start]), "revenue")
    assert r.status == "not_meaningful" and r.value is None


def test_cagr_with_identical_dates_is_unavailable():
    fin = annual([110.0, 100.0], ends=("2026-03-31", "2026-03-31"))
    r = A.cagr(fin, "revenue")
    assert r.status == "unavailable" and "time order" in r.explanation


def test_cagr_overflow_and_infinity_are_not_meaningful():
    # two 12-month periods one month apart: elapsed 31/365.25 years
    huge_power = annual([1e200, 1.0], ends=("2026-03-31", "2026-02-28"))   # 1e200 ** 11.8 overflows
    infinite_ratio = annual([1e300, 1e-300], ends=("2026-03-31", "2026-02-28"))  # 1e300 / 1e-300 = inf
    for fin in (huge_power, infinite_ratio):
        r = A.cagr(fin, "revenue")
        assert r.status == "not_meaningful" and r.value is None and "finite" in r.explanation


def bs_years(eq_end, eq_start, debt_end=100.0, debt_start=100.0, owners=50.0, ebit=80.0):
    return financials([
        period("2026-03-31", 12, income={"net_income_owners": owners, "ebit_ex_other_income": ebit},
               bs={"stockholders_equity": eq_end, "total_debt": debt_end}),
        period("2025-03-31", 12, bs={"stockholders_equity": eq_start, "total_debt": debt_start})],
        period_type="annual")


@pytest.mark.parametrize("eq_end, eq_start", [(0.0, 0.0), (-100.0, -300.0), (-100.0, 300.0), (300.0, 0.0)])
def test_roe_with_zero_or_negative_equity_is_not_meaningful(eq_end, eq_start):
    # (-100, 300) averages to +100 but equity was negative at year end: still not meaningful
    r = by_name(A.financial_health(bs_years(eq_end, eq_start), "non_financial"), "roe", "2026-03-31")
    assert r.status == "not_meaningful" and r.value is None


def test_roe_with_a_loss_is_a_valid_negative_return():
    r = by_name(A.financial_health(bs_years(1000.0, 1000.0, owners=-100.0), "non_financial"), "roe", "2026-03-31")
    assert r.status == "ok" and r.value == pytest.approx(-0.1)          # -100 / avg(1000, 1000)


@pytest.mark.parametrize("eq_end, debt_end, eq_start, debt_start", [
    (-200.0, 200.0, 500.0, 100.0),      # capital employed 0 at year end
    (-500.0, 100.0, 500.0, 100.0),      # negative at year end
    (0.0, 0.0, 0.0, 0.0)])
def test_roce_with_zero_or_negative_capital_employed_is_not_meaningful(eq_end, debt_end, eq_start, debt_start):
    fin = bs_years(eq_end, eq_start, debt_end, debt_start)
    r = by_name(A.financial_health(fin, "non_financial"), "roce", "2026-03-31")
    assert r.status == "not_meaningful" and r.value is None


def test_roce_known_answer_with_operating_loss():
    fin = bs_years(400.0, 300.0, 100.0, 200.0, ebit=-50.0)
    r = by_name(A.financial_health(fin, "non_financial"), "roce", "2026-03-31")
    assert r.value == pytest.approx(-0.1)                               # -50 / avg(500, 500)


@pytest.mark.parametrize("equity, debt", [(0.0, 100.0), (-50.0, 100.0), (500.0, -10.0)])
def test_invalid_debt_to_equity_inputs_are_not_meaningful(equity, debt):
    fin = financials([period("2026-03-31", 12, bs={"stockholders_equity": equity, "total_debt": debt})],
                     period_type="annual")
    r = by_name(A.financial_health(fin, "non_financial"), "debt_to_equity")
    assert r.status == "not_meaningful" and r.value is None


def test_debt_free_company_has_a_genuine_zero_debt_to_equity():
    fin = financials([period("2026-03-31", 12, bs={"stockholders_equity": 500.0, "total_debt": 0.0})],
                     period_type="annual")
    r = by_name(A.financial_health(fin, "non_financial"), "debt_to_equity")
    assert r.status == "ok" and r.value == 0.0                          # reported zero debt, not a placeholder


def test_equity_turning_negative_has_no_growth_percentage():
    fin = bs_years(-50.0, 100.0)
    r = by_name(A.financial_health(fin, "non_financial"), "equity_growth_yoy", "2026-03-31")
    assert r.status == "not_meaningful" and r.value is None


def test_ocf_to_net_income_with_a_loss_is_not_meaningful():
    p = period("2026-03-31", 12, income={"net_income": -10.0}, cash_flow={"operating": 100.0, "capex": -10.0})
    fin = financials([p], period_type="annual", definitions=CF_DEFS)
    r = by_name(A.cash_flow(fin, CF_FIELDS, "non_financial"), "ocf_to_net_income")
    assert r.status == "not_meaningful" and r.value is None


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), 10 ** 400])
def test_non_finite_and_overflowing_inputs_are_unresolved(bad):
    res = A.growth(two_quarters(bad, 100.0), "net_profit", "yoy")
    assert by_name(res, "net_profit_growth_yoy", "2026-09-30").status == "unresolved"
    assert by_name(res, "net_profit_change_yoy", "2026-09-30").status == "unresolved"
    prof = A.profitability(financials([period("2026-09-30", 3, income={"revenue_from_operations": bad,
                                                                       "net_income": 1.0})]), "non_financial")
    assert by_name(prof, "net_margin").status == "unresolved"


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_metric_result_refuses_non_finite_ok_values(value):
    with pytest.raises(ValueError):
        MetricResult(name="x", origin="qtap_calculated", status="ok", value=value)


def test_every_non_ok_result_has_no_value_across_edge_cases():
    fins = [two_quarters(50.0, -100.0), two_quarters(-50.0, 100.0), two_quarters(float("nan"), 1.0),
            bs_years(0.0, 0.0), bs_years(-100.0, 300.0), annual([1e200, 1.0], ends=("2026-03-31", "2026-02-28"))]
    metrics = []
    for fin in fins:
        report = A.analyze(quarterly=fin if fin.period_type == "quarterly" else None,
                           annual=fin if fin.period_type == "annual" else None, company_class="non_financial")
        metrics += report.all_metrics()
    assert metrics and all((m.value is None) == (m.status != "ok") for m in metrics)
    assert all(m.value is None or (m.value == m.value and abs(m.value) != float("inf")) for m in metrics)


def test_analyze_half_yearly_runs_growth_margins_and_balance_sheet_metrics():
    h = [period("2026-09-30", 6, income={"revenue_from_operations": 2200.0, "net_income": 440.0},
                bs={"stockholders_equity": 5000.0, "total_debt": 1000.0, "total_assets": 9000.0}),
         period("2025-09-30", 6, income={"revenue_from_operations": 2000.0, "net_income": 400.0},
                bs={"stockholders_equity": 4000.0, "total_debt": 1000.0, "total_assets": 8000.0})]
    report = A.analyze(half_yearly=financials(h, period_type="half_yearly"), company_class="non_financial")
    assert by_name(report.growth, "revenue_growth_yoy", "2026-09-30").value == pytest.approx(0.1)   # 2200/2000-1
    assert by_name(report.profitability, "net_margin", "2026-09-30").value == pytest.approx(0.2)     # 440/2200
    assert by_name(report.financial_health, "debt_to_equity", "2026-09-30").value == pytest.approx(0.2)
    assert by_name(report.financial_health, "equity_growth_yoy", "2026-09-30").value == pytest.approx(0.25)
    assert by_name(report.financial_health, "current_ratio").status == "unresolved"
