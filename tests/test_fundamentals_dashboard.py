"""Fundamental Analysis page (Streamlit AppTest). Offline: the DalalOS client talks to an httpx.MockTransport.

ALL PAYLOADS ARE SYNTHETIC (made-up company, round numbers) and follow the DalalOS field paths used by
the client. Each test counts the requests the page sends, so credit usage is checked explicitly.
"""

import copy
from datetime import date
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from qtap import services
from qtap.fundamentals.client import DalalOSClient
from qtap.settings import get_settings

APP = Path(__file__).resolve().parents[1] / "src" / "qtap" / "dashboard" / "app.py"
PAGE = "Fundamental Analysis"
FAKE_KEY = "isk_test_" + "notARealKey0" * 3   # not a real credential
META = {"source": "indian-stock-mcp", "cached_at": "2026-12-18T10:00:00Z", "stale": False, "error": None,
        "reason_code": None, "data_age_seconds": 90, "as_of": "2026-12-18"}

PROFILE = {"status": "success", **META, "data": {
    "identity": {"isin": "INE000S01010", "name": "Synthetic Software Ltd", "nse_symbol": "TCS",
                 "sector": "Information Technology", "industry": "Software", "face_value": 1},
    "market": {"price": 3500.0, "change": 12.5, "pct_change": 0.36, "market_cap": 1.25e13, "pe": 25.0, "pb": 10.0,
               "currency": "INR", "source": "nse-bhavcopy", "trade_date": "2026-12-18",
               "week52_high": 4000.0, "week52_low": 3000.0,
               "bse_reported": {"roe": 0.45, "operating_margin": 0.25, "net_margin": 0.2}},
    "fundamentals": {"statement_type": "consolidated", "period_type": "quarterly",
                     "latest_period_end": "2026-09-30", "latest_fiscal_label": "Q2 FY27"}}}

DEFS = {"income": {"revenue_from_operations": {"unit": "INR"}, "operating_income": {"unit": "INR"},
                   "ebitda": {"unit": "INR"}, "net_income": {"unit": "INR"}, "net_income_owners": {"unit": "INR"},
                   "eps": {"unit": "INR per share"}},
        "balance_sheet": {k: {"unit": "INR"} for k in ("total_assets", "total_liabilities", "stockholders_equity",
                                                        "total_debt")}}


def fin_body(statement="consolidated", requested=None, periods=None, period_type="quarterly"):
    periods = periods if periods is not None else [
        {"period_end": "2026-09-30", "months": 3, "fiscal_label": "Q2 FY27", "statement_type": statement,
         "filed_at": "2026-10-10", "source": "bse-xbrl", "balance_sheet": None, "balance_sheet_available": False,
         "income": {"revenue_from_operations": 650e9, "operating_income": 162.5e9, "ebitda": 195e9,
                    "net_income": 130e9, "eps": 36.0}, "ratios": {"net_margin": 0.2}},
        {"period_end": "2026-06-30", "months": 3, "fiscal_label": "Q1 FY27", "statement_type": statement,
         "income": {"revenue_from_operations": 630e9, "net_income": None}},
        {"period_end": "2025-09-30", "months": 3, "fiscal_label": "Q2 FY26", "statement_type": statement,
         "income": {"revenue_from_operations": 600e9, "operating_income": 150e9, "net_income": 120e9, "eps": 33.0}}]
    return {"status": "success", **META, "source": "bse-xbrl", "as_of": "2026-09-30", "data": {
        "isin": "INE000S01010", "name": "Synthetic Software Ltd", "nse_symbol": "TCS", "statement_type": statement,
        "period_type": period_type, "currency": "INR",
        "statement_scope": {"requested": requested or statement, "served": statement},
        "periods": periods, "definitions": DEFS, "total_rows": 20, "returned_rows": len(periods), "truncated": True}}


QUARTERS = ["2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31", "2025-09-30", "2025-06-30", "2025-03-31",
            "2024-12-31", "2024-09-30", "2024-06-30", "2024-03-31", "2023-12-31", "2023-09-30"]


def holdings_body():
    periods = []
    for k, end in enumerate(QUARTERS):
        periods.append({"period_end": end, "source": "bse-shp", "status": "original",
                        "promoter_pct": {0: 71.0, 1: 71.5, 4: 72.0, 12: 73.0}.get(k, 72.5),
                        "fii_pct": {0: 12.0, 4: 10.0}.get(k, 11.0), "dii_pct": 10.0, "public_pct": 29.0,
                        "retail_and_other_pct": 7.0})
    return {"status": "success", **META, "source": "bse-shp", "as_of": "2026-09-30", "data": {
        "isin": "INE000S01010", "name": "Synthetic Software Ltd", "nse_symbol": "TCS", "periods": periods,
        "latest": {"mf_pct": {"value": 7.5, "period_end": QUARTERS[0]}}}}


ACTIONS = {"status": "success", **META, "source": "bse-announcements", "data": {"nse_symbol": "TCS", "count": 4,
    "actions": [
        {"event_type": "dividend", "sub_type": "final", "amount": 24.0, "ex_date": "2026-06-15",
         "record_date": "2026-06-16", "raw_purpose": "Final Dividend - Rs 24 Per Share",
         "source_url": "https://example.invalid/a1"},
        {"event_type": "split", "ratio_text": "10:1", "ex_date": "2025-03-10", "raw_purpose": "Stock split",
         "source_url": None, "source_url_reason": "no_matching_announcement"},
        {"event_type": "bonus", "ratio_text": "1:1", "ex_date": "2024-09-02", "raw_purpose": "Bonus 1:1"},
        {"event_type": "rights", "ratio_text": "1:5", "amount": 150.0, "ex_date": "2023-01-20"}]}}
DIVIDENDS = {"status": "success", **META, "source": "bse-announcements", "data": {
    "nse_symbol": "TCS", "trailing_12m_dividend": 34.0, "dividend_yield": 0.0097,
    "dividends": [{"ex_date": "2026-06-15", "type": "final", "amount": 24.0},
                  {"ex_date": "2026-01-10", "type": "interim", "amount": 10.0},
                  {"ex_date": "2025-06-14", "type": "final", "amount": None, "amount_unavailable": True}],
    "annual_totals": [{"fy": "FY26", "total": 34.0, "count": 2}]}}
PEERS = {"status": "success", **META, "source": "dalalos-peers", "data": {
    "grain": "isubgroup", "grain_value": "Software", "peer_count": 2, "peer_medians": {"pe": 24.0, "roe": 0.3},
    "peers": [
        {"name": "Synthetic Software Ltd", "nse_symbol": "TCS", "is_query": True, "ttm_basis": "consolidated",
         "market_cap": 1.25e13, "pe": 25.0, "pb": 10.0, "revenue_ttm": 2.5e12, "net_margin": 0.2, "roe": 0.45},
        {"name": "Peer One Ltd", "nse_symbol": "PONE", "ttm_basis": "consolidated", "market_cap": 5e12, "pe": 22.0,
         "revenue_ttm": 1.0e12, "net_margin": 0.15, "roe": None,
         "null_reason_texts": {"roe": "Equity is negative, so ROE is not meaningful."}},
        {"name": "Peer Two Ltd", "nse_symbol": "PTWO", "ttm_basis": "standalone", "pe": 30.0, "revenue_ttm": 8e11,
         "net_margin": 0.1}]}}


SEARCH_ROW = {"isin": "INE000S01010", "company_id": 101, "name": "Synthetic Software Ltd", "nse_symbol": "TCS",
              "bse_code": "532540", "sector": "Information Technology", "industry": "Software",
              "company_type": "company"}


def search_body(rows, reason_code=None):
    return {"status": "success", **META, "source": "dalalos-search", "reason_code": reason_code, "data": rows}


class Router:
    """Answers DalalOS paths from fixtures; ``errors`` maps an endpoint to an httpx.Response.

    Search requests are recorded in ``searches`` and data requests in ``requests``, so data-request counts are
    unaffected by searching. ``search_results`` maps a query (case-insensitive) to its rows."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.searches: list[httpx.Request] = []
        self.search_results: dict[str, list] = {}
        self.search_reason: str | None = None
        self.profile, self.holdings = PROFILE, holdings_body()
        self.financials = {"consolidated": fin_body("consolidated"), "standalone": fin_body("standalone"),
                           "auto": fin_body("consolidated", requested="auto")}
        self.errors: dict[str, httpx.Response] = {}
        self.actions, self.dividends, self.peers = ACTIONS, DIVIDENDS, PEERS

    def __call__(self, request: httpx.Request) -> httpx.Response:
        endpoint = request.url.path.rsplit("/", 1)[-1]
        if endpoint == "search":
            self.searches.append(request)
            rows = self.search_results.get(request.url.params["q"].casefold(), [SEARCH_ROW])
            return httpx.Response(200, json=search_body(rows, self.search_reason),
                                  headers={"X-DalalOS-Credits-Charged": "1"})
        self.requests.append(request)
        if endpoint in self.errors:
            return self.errors[endpoint]
        body = {"profile": self.profile, "shareholding": self.holdings, "corporate-actions": self.actions,
                "dividends": self.dividends, "peers": self.peers}.get(endpoint)
        if endpoint == "financials":
            body = self.financials[request.url.params.get("statement_type", "auto")]
        return httpx.Response(200, json=body, headers={"X-DalalOS-Credits-Charged": "1"})


@pytest.fixture
def dalalos(monkeypatch, tmp_path):
    """A configured (fake) key, a per-test cache folder and a mocked DalalOS."""
    monkeypatch.setenv("DALALOS_API_KEY", FAKE_KEY)
    monkeypatch.setenv("DALALOS_CACHE_DIR", str(tmp_path / "cache"))
    get_settings.cache_clear()
    router = Router()
    monkeypatch.setattr(services, "make_fundamentals_client",
                        lambda: DalalOSClient.from_settings(transport=httpx.MockTransport(router)))
    yield router
    monkeypatch.undo()
    get_settings.cache_clear()


def open_page():
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    at.sidebar.radio[0].set_value(PAGE).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def search(at, query, limit=None):
    at.text_input(key="fa_query").set_value(query)
    if limit:
        at.selectbox(key="fa_search_limit").set_value(limit)
    at.button(key="fa_search_submit").click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def load(at, symbol=None, typed=None, period=None, statement=None, pick=None):
    """Search (when a query is given), optionally pick a match by identifier, then press Load."""
    query = typed if typed is not None else symbol
    if query is not None:
        search(at, query)
        if not [r for r in at.radio if r.key == "fa_pick"]:
            return at                                   # nothing selectable (refused or empty search)
    if pick:
        at.radio(key="fa_pick").set_value(pick).run()
    if period:
        at.selectbox(key="fa_period").set_value(period)
    if statement:
        at.selectbox(key="fa_statement").set_value(statement)
    at.button(key="fa_load").click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def text(at) -> str:
    parts = [str(x.value) for x in list(at.markdown) + list(at.caption) + list(at.info) + list(at.warning)
             + list(at.success)
             + list(at.error)]
    parts += [f"{m.label}: {m.value}" for m in at.metric]
    parts += [df.value.to_string() for df in [*at.dataframe, *at.table]]
    parts += [h.proto.body for h in at.get("html")]
    return "\n".join(parts)


def metric(at, label_part: str) -> str:
    hits = [m for m in at.metric if label_part in m.label]
    assert hits, f"no metric with {label_part!r}"
    return hits[0].value


def frame(at, column: str):
    """A table on the page by one of its columns (DalalOS data is rendered as static st.table)."""
    return next(df.value for df in [*at.dataframe, *at.table] if column in df.value.columns)


# ------------------------------------------------------------------ access
def test_page_without_key_shows_setup_message():
    at = open_page()
    assert at.header[0].value == PAGE
    assert "DALALOS_API_KEY" in text(at) and not at.button


def test_public_deployment_blocks_all_data(dalalos, monkeypatch):
    monkeypatch.setenv("PUBLIC_DEPLOYMENT", "true")
    get_settings.cache_clear()
    at = open_page()
    assert "private and local only" in text(at).lower()
    assert not at.button and dalalos.requests == []


def test_blocked_service_refuses_to_load(dalalos, monkeypatch):
    monkeypatch.setenv("PUBLIC_DEPLOYMENT", "true")
    get_settings.cache_clear()
    with pytest.raises(services.ServiceError, match="private"):
        services.load_fundamentals("TCS")
    assert dalalos.requests == []


# ------------------------------------------------------------------ loading and credits
def test_nothing_is_fetched_until_the_load_button(dalalos):
    at = open_page()
    assert at.button(key="fa_load") and dalalos.requests == []
    assert "press **Load Fundamental Analysis**" in text(at)


def test_explicit_load_fetches_three_endpoints(dalalos):
    at = load(open_page(), symbol="TCS")
    paths = [r.url.path for r in dalalos.requests]
    assert paths == [f"/v1/stocks/INE000S01010/{e}" for e in ("profile", "financials", "shareholding")]
    assert dict(dalalos.requests[1].url.params) == {"period_type": "quarterly", "statement_type": "auto",
                                                    "limit": "8"}
    assert dalalos.requests[2].url.params["limit"] == "13"        # enough quarters for a 3-year change
    assert "NSE: TCS" in text(at) and "ISIN: INE000S01010" in text(at) and "BSE: 532540" in text(at)
    assert len(dalalos.searches) == 1 and dalalos.searches[0].url.params["q"] == "TCS"


def test_reruns_and_widget_changes_send_no_requests(dalalos):
    at = load(open_page(), symbol="TCS")
    at.run()
    at.toggle(key="fa_crore").set_value(False).run()
    assert len(dalalos.requests) == 3


def test_repeated_load_is_served_from_the_cache(dalalos):
    at = load(open_page(), symbol="TCS")
    load(at)
    assert len(dalalos.requests) == 3
    assert "served from QTAP cache (no credits)" in text(at)


def test_changing_only_the_statement_basis_refetches_only_financials(dalalos):
    at = load(open_page(), symbol="TCS")
    at.selectbox(key="fa_statement").set_value("standalone").run()
    assert "Selections changed" in text(at) and len(dalalos.requests) == 3   # no fetch before the click
    load(at)
    assert len(dalalos.requests) == 4 and dalalos.requests[3].url.path.endswith("/financials")
    assert dalalos.requests[3].url.params["statement_type"] == "standalone"


@pytest.mark.parametrize("typed", ["^NSEI", "dataset:abc"])
def test_indices_and_datasets_are_never_searched_or_sent(dalalos, typed):
    at = search(open_page(), typed)
    assert "have no fundamentals" in text(at) and dalalos.requests == [] and dalalos.searches == []


def test_fundamentals_search_is_independent_of_the_backtesting_universe():
    from qtap.config import UNIVERSE

    assert len(UNIVERSE) == 32 and not hasattr(services, "fundamental_symbols")
    assert "^NSEI" in services.snapshot_tickers()                      # backtesting instruments unchanged


# ------------------------------------------------------------------ errors
def test_authentication_error_stops_further_requests_and_hides_the_key(dalalos):
    dalalos.errors["profile"] = httpx.Response(401, json={"status": "error", "reason_code": "unauthorized",
                                                          "error": f"bad key {FAKE_KEY}"})
    at = load(open_page(), symbol="TCS")
    page = text(at)
    assert "rejected the API key" in page and FAKE_KEY not in page
    assert len(dalalos.requests) == 1               # financials and shareholding were not requested


def test_quota_error_is_reported(dalalos):
    dalalos.errors["profile"] = httpx.Response(402, json={"status": "error", "reason_code": "quota_exceeded",
                                                          "error": "out of credits"})
    at = load(open_page(), symbol="TCS")
    assert "no API credits left" in text(at) and len(dalalos.requests) == 1


def test_one_failing_section_does_not_hide_the_others(dalalos):
    dalalos.errors["shareholding"] = httpx.Response(404, json={"status": "error", "reason_code": "not_found",
                                                               "error": "no shareholding"})
    at = load(open_page(), symbol="TCS")
    page = text(at)
    assert "Holdings: DalalOS has no company for this symbol" in page
    assert metric(at, "P/E") == "25.00x"             # profile still shown


# ------------------------------------------------------------------ figures, units and statuses
def test_statements_show_units_and_missing_values(dalalos):
    at = load(open_page(), symbol="TCS")
    at.toggle(key="fa_crore").set_value(False).run()                       # values exactly as reported
    income = frame(at, "Line item").set_index("Line item")
    assert income.loc["Revenue from operations", "Unit"] == "INR"
    assert income.loc["EPS", "Unit"] == "INR per share"
    assert income.loc["Revenue from operations", "Q2 FY27"] == "6,50,00,00,00,000.00"   # Indian grouping
    assert income.loc["Net income", "Q1 FY27"] == "Unavailable"           # missing, not 0
    assert income.loc["EBITDA", "Q1 FY27"] == "Unavailable"
    assert "currency **INR**" in text(at)


def test_crore_display_is_the_labelled_default(dalalos):
    at = load(open_page(), symbol="TCS")
    income = frame(at, "Line item").set_index("Line item")
    assert income.loc["Revenue from operations", "Unit"] == "INR crore (converted)"
    assert income.loc["Revenue from operations", "Q2 FY27"] == "65,000.00"   # 650e9 INR / 1e7
    assert income.loc["EPS", "Unit"] == "INR per share"                     # per-share values untouched
    assert income.loc["EPS", "Q2 FY27"] == "36.00"


def test_statement_basis_labels(dalalos):
    dalalos.financials["consolidated"] = fin_body("standalone", requested="consolidated")
    at = load(open_page(), symbol="TCS", statement="consolidated")
    page = text(at)
    assert "Requested **consolidated**, served **standalone**" in page
    assert "DalalOS served standalone statements although consolidated was requested" in page


def test_metric_statuses_and_origins_are_shown(dalalos):
    at = load(open_page(), symbol="TCS")
    assert metric(at, "P/E") == "25.00x" and "📄" in [m.label for m in at.metric if "P/E" in m.label][0]
    assert metric(at, "Revenue YoY") == "8.3%"                     # 650 / 600 - 1
    assert "🧮" in [m.label for m in at.metric if "Revenue YoY" in m.label][0]
    assert metric(at, "Reported net margin") == "20.0%"
    assert metric(at, "Op. margin") == "25.0%"                        # 162.5 / 650
    assert metric(at, "ROE · QTAP") == "Unavailable"                 # quarterly data: no ROE
    assert metric(at, "EV/EBITDA") == "Unavailable"
    assert metric(at, "Current ratio") == "Unresolved"
    page = text(at)
    assert 'Face value</div><div class="fa-value">1</div>' in page             # exactly as reported
    assert 'class="fa-value">₹12,50,000 Cr</div>' in page                     # 1.25e13 INR / 1e7, Indian grouping


def test_loss_to_profit_growth_is_not_meaningful(dalalos):
    body = fin_body()
    body["data"]["periods"][0]["income"]["net_income"] = 50e9
    body["data"]["periods"][2]["income"]["net_income"] = -20e9
    dalalos.financials["auto"] = body
    at = load(open_page(), symbol="TCS")
    assert metric(at, "Net profit YoY") == "Not meaningful"


def test_bank_presentation(dalalos):
    profile = copy.deepcopy(PROFILE)
    profile["data"]["identity"].update(sector="Financial Services", industry="Banks")
    dalalos.profile = profile
    annual = [{"period_end": end, "months": 12, "statement_type": "consolidated", "fiscal_label": label,
               "income": {"revenue_from_operations": rev, "net_income_owners": ni},
               "balance_sheet": {"total_assets": 9e12, "stockholders_equity": eq, "total_debt": 5e12}}
              for end, label, rev, ni, eq in (("2026-03-31", "FY26", 1.2e12, 2e11, 1.1e12),
                                              ("2025-03-31", "FY25", 1.0e12, 1.8e11, 0.9e12))]
    dalalos.financials["auto"] = fin_body(periods=annual, period_type="annual")
    at = load(open_page(), symbol="TCS", period="annual")
    assert "Bank / NBFC" in text(at)
    assert metric(at, "Debt-to-equity") == "Not applicable"
    assert metric(at, "ROCE, annual") == "Not applicable"
    assert metric(at, "Op. margin") == "Not applicable"
    assert metric(at, "ROE, annual") == "20.0%"                             # 2e11 / avg(1.1e12, 0.9e12)


def test_shareholding_is_not_double_counted(dalalos):
    at = load(open_page(), symbol="TCS")
    table = frame(at, "Category").set_index("Category")
    assert table.loc["📄 DII", "Latest"] == "10.00%" and table.loc["📄 Mutual funds", "Latest"] == "7.50%"
    assert "17.50%" not in text(at)                                          # DII + MF never shown
    assert "not added to DII" in text(at)
    assert table.loc["📄 Promoter", "🧮 Change 1y (pp)"] == "-1.00 pp"        # 71.0 - 72.0
    assert table.loc["📄 Promoter", "🧮 Change 3y (pp)"] == "-2.00 pp"        # 71.0 - 73.0
    assert table.loc["📄 FII", "🧮 Change 1y (pp)"] == "+2.00 pp"             # 12 - 10
    assert table.loc["📄 FII", "🧮 Relative change 1y (%)"] == "20.0%"        # (12 - 10) / 10
    assert table.loc["📄 Mutual funds", "🧮 Change 1y (pp)"] == "Unavailable"  # no per-period MF data
    assert table.loc["📄 Promoter pledged", "Latest"] == "Unavailable"
    assert "Latest reporting quarter: **2026-09-30**" in text(at)


def test_sources_and_freshness(dalalos):
    dalalos.holdings = copy.deepcopy(holdings_body())
    dalalos.holdings["stale"] = True
    at = load(open_page(), symbol="TCS")
    sources = frame(at, "Section").set_index("Section")
    assert sources.loc["Shareholding", "Status"] == "stale"
    assert sources.loc["Financial statements", "Source"] == "bse-xbrl"
    assert sources.loc["Company profile", "Credits charged"] == "1"
    assert "marks the shareholding data as **stale**" in text(at)


def test_key_never_appears_on_the_page(dalalos):
    at = load(open_page(), symbol="TCS")
    assert FAKE_KEY not in text(at)


# ------------------------------------------------------------------ header and layout
def test_company_header_shows_identity_and_freshness(dalalos):
    at = load(open_page(), symbol="TCS")
    page = text(at)
    for badge in ("NSE: TCS", "ISIN: INE000S01010", "Information Technology", "Fresh data", "As of 2026-12-18",
                  "Private · local only"):
        assert badge in page
    assert at.subheader[0].value == "Synthetic Software Ltd"


def test_stale_section_turns_the_header_badge_orange(dalalos):
    dalalos.holdings = copy.deepcopy(holdings_body())
    dalalos.holdings["stale"] = True
    assert "Stale data" in text(load(open_page(), symbol="TCS"))


# ------------------------------------------------------------------ corporate actions and dividends
def test_corporate_actions_are_loaded_only_on_request(dalalos):
    at = load(open_page(), symbol="TCS")
    assert len(dalalos.requests) == 3 and at.button(key="fa_events_load")
    at.button(key="fa_events_load").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert [r.url.path.rsplit("/", 1)[-1] for r in dalalos.requests[3:]] == ["corporate-actions", "dividends"]
    assert dict(dalalos.requests[3].url.params) == {"years": "5"}
    at.run()                                                                  # rerun: no new request
    assert len(dalalos.requests) == 5


def test_corporate_actions_table_and_filters(dalalos):
    at = load(open_page(), symbol="TCS")
    at.button(key="fa_events_load").click().run()
    actions = frame(at, "Ratio (as reported)")
    assert list(actions["Event"]) == ["dividend", "split", "bonus", "rights"]
    assert list(actions["Ratio (as reported)"])[1] == "10:1"                   # exactly as reported
    assert actions["Source"].iloc[1] == "no link: no_matching_announcement"
    at.multiselect(key="fa_ca_types").set_value(["split", "bonus"]).run()
    assert list(frame(at, "Ratio (as reported)")["Event"]) == ["split", "bonus"]
    at.date_input(key="fa_ca_dates").set_value((date(2025, 1, 1), date(2026, 12, 31))).run()
    assert list(frame(at, "Ratio (as reported)")["Event"]) == ["split"]
    assert len(dalalos.requests) == 5                                         # filtering never calls the API


def test_dividends_section(dalalos):
    at = load(open_page(), symbol="TCS")
    at.button(key="fa_events_load").click().run()
    assert metric(at, "Trailing 12-month dividend") == "₹34.00 / share"
    assert metric(at, "Dividend yield") == "Not shown"                         # never derived
    divs = frame(at, "₹ per share")
    assert list(divs["₹ per share"]) == ["₹24.00", "₹10.00", "Declared as % of face value (no ₹ amount)"]
    assert frame(at, "Fiscal year").iloc[0].to_dict() == {"Fiscal year": "FY26", "Total ₹ per share": "₹34.00",
                                                          "Dividends": "2"}


def test_corporate_events_errors_are_safe(dalalos):
    dalalos.errors["corporate-actions"] = httpx.Response(402, json={"status": "error", "reason_code": "quota_exceeded",
                                                                     "error": f"no credits {FAKE_KEY}"})
    at = load(open_page(), symbol="TCS")
    at.button(key="fa_events_load").click().run()
    page = text(at)
    assert "no API credits left" in page and FAKE_KEY not in page
    assert len(dalalos.requests) == 4                                         # dividends not requested after 402


# ------------------------------------------------------------------ peers
def test_peers_are_loaded_on_request_and_compared_on_matching_basis(dalalos):
    at = load(open_page(), symbol="TCS")
    at.button(key="fa_peers_load").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert dalalos.requests[3].url.path.endswith("/peers") and dalalos.requests[3].url.params["limit"] == "8"
    table = frame(at, "Basis vs query").set_index("Symbol")
    assert table.loc["TCS", "Basis vs query"] == "query company" and table.loc["TCS", "P/E"] == "25.00x"
    assert table.loc["PONE", "Basis vs query"] == "same" and table.loc["PONE", "P/E"] == "22.00x"
    assert table.loc["PONE", "Revenue TTM (₹ Cr)"] == "₹1,00,000 Cr"            # 1e12 INR / 1e7
    assert table.loc["PONE", "ROE"] == "Unavailable"
    assert table.loc["PTWO", "Basis vs query"] == "different"
    assert table.loc["PTWO", "P/E"] == "Not comparable" and table.loc["PTWO", "Net margin"] == "Not comparable"
    reasons = frame(at, "Reason")
    assert "Equity is negative, so ROE is not meaningful." in list(reasons["Reason"])


# ------------------------------------------------------------------ AI analysis
def test_ai_tab_without_llm_shows_setup_and_keeps_the_page_working(dalalos):
    at = load(open_page(), symbol="TCS")
    assert not [b for b in at.button if b.key == "fa_ai_generate"]          # no generate button
    assert "GROQ_API_KEY" in text(at) or "OPENAI_API_KEY" in text(at)
    assert metric(at, "P/E") == "25.00x"                                      # deterministic analysis unaffected


def test_ai_report_uses_loaded_data_only(dalalos, monkeypatch, fake_llm):
    from qtap.fundamentals import research

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_" + "fakeTestKey0" * 4)
    get_settings.cache_clear()
    client = fake_llm(["## Business and industry overview\nSynthetic Software Ltd (TCS) is in Information "
                       "Technology, as reported by DalalOS.\n## Revenue and earnings growth\nRevenue grew 8.3% "
                       "YoY in the quarter ending 2026-09-30 (calculated by QTAP)."])
    monkeypatch.setattr(research, "build_client", lambda settings=None: client)
    at = load(open_page(), symbol="TCS")
    before = len(dalalos.requests)
    at.button(key="fa_ai_generate").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(dalalos.requests) == before                                    # no DalalOS call for the narrative
    sent = client.requests[0]
    assert sent["model"] == "openai/gpt-oss-120b" and "tools" not in sent
    assert '"symbol": "INE000S01010"' in sent["messages"][1]["content"]          # the selected company's ISIN
    page = text(at)
    assert "figures in the note match the digest" in page
    assert "Sections missing from the note" in page                           # only 2 of 10 sections written
    assert "Not investment advice" in page and "gsk_" not in page


# ------------------------------------------------------------------ no export or clipboard affordances
def test_no_interactive_grid_json_viewer_or_download_on_the_page(dalalos):
    at = load(open_page(), symbol="TCS")
    at.button(key="fa_events_load").click().run()
    at.button(key="fa_peers_load").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.table) >= 10                                   # every DalalOS table is a static st.table
    assert len(at.dataframe) == 0                                # no grid: no cell selection / clipboard copy
    assert len(at.json) == 0 and not at.get("download_button")   # no copy-button viewer, no download
    for chart in at.get("plotly_chart"):
        assert '"toImage"' in chart.proto.config                 # image export removed from every chart


# ================================================================== full-universe search
TWIN_A = {"isin": "INE111A01011", "name": "Twin Industries Ltd", "nse_symbol": "TWINA", "bse_code": "500001",
          "sector": "Industrials", "industry": "Machinery", "company_type": "company"}
TWIN_B = {"isin": "INE222B01022", "name": "Twin Industries Ltd", "bse_code": "500002", "sector": "Industrials",
          "industry": "Machinery", "company_type": "company"}
NSE_ONLY = {"isin": "INE000N01011", "name": "Nse Only Ltd", "nse_symbol": "NSEONLY", "sector": "Industrials"}
BSE_ONLY = {"name": "Bse Only Ltd", "bse_code": "512345", "sector": "Materials", "industry": "Chemicals"}


def html_cards(at) -> str:
    return "\n".join(h.proto.body for h in at.get("html"))


def card(at, label: str) -> str:
    """The HTML of the card whose label is exactly ``label``."""
    body = html_cards(at)
    start = body.index(f'<div class="fa-label">{label}</div>')
    return body[body.rfind('<div class="fa-card', 0, start):body.index("</div></div>", start) + 12]


@pytest.mark.parametrize("query", ["Synthetic Software", "TCS", "532540", "INE000S01010"])
def test_search_by_name_symbol_bse_code_or_isin(dalalos, query):
    at = search(open_page(), query)
    assert [r.url.params["q"] for r in dalalos.searches] == [query] and dalalos.requests == []
    results = frame(at, "Listing")
    assert results.iloc[0].to_dict() == {"Company": "Synthetic Software Ltd", "NSE": "TCS", "BSE": "532540",
                                         "ISIN": "INE000S01010", "Sector": "Information Technology",
                                         "Industry": "Software", "Type": "company", "Listing": "NSE and BSE"}


def test_nothing_is_searched_until_submitted_and_reruns_do_not_search(dalalos):
    at = open_page()
    at.text_input(key="fa_query").set_value("TCS").run()            # typing alone sends nothing
    assert dalalos.searches == []
    search(at, "TCS")
    at.run()
    at.selectbox(key="fa_period").set_value("annual").run()
    assert len(dalalos.searches) == 1 and dalalos.requests == []


def test_repeated_search_is_served_from_the_cache(dalalos):
    at = search(open_page(), "TCS")
    search(at, "TCS")
    assert len(dalalos.searches) == 1                               # second answer came from QTAP's cache


def test_empty_search_result(dalalos):
    dalalos.search_results["zzzz"] = []
    at = search(open_page(), "zzzz")
    assert "No company matches “zzzz”" in text(at) and at.button(key="fa_load").disabled


def test_duplicate_names_are_flagged_and_selection_uses_the_isin(dalalos):
    dalalos.search_results["twin industries"] = [TWIN_A, TWIN_B]
    at = search(open_page(), "Twin Industries")
    assert "Several companies share a name (Twin Industries Ltd)" in text(at)
    twin_b = copy.deepcopy(PROFILE)                     # DalalOS answers with the selected company's own profile
    twin_b["data"]["identity"] = {"isin": "INE222B01022", "name": "Twin Industries Ltd", "nse_symbol": None,
                                  "sector": "Industrials", "industry": "Machinery"}
    dalalos.profile = twin_b
    pick = at.radio(key="fa_pick")
    assert pick.options == ["Twin Industries Ltd — NSE TWINA · BSE 500001 · INE111A01011",
                            "Twin Industries Ltd — BSE 500002 · INE222B01022"]
    load(at, pick="INE222B01022")
    assert dalalos.requests[0].url.path == "/v1/stocks/INE222B01022/profile"
    page = text(at)
    assert "BSE: 500002" in page and "Not NSE-listed" in page               # the chosen company, not the first


def test_typo_suggestion_is_explained(dalalos):
    dalalos.search_reason = "typo_suggestion"
    assert "No exact match" in text(search(open_page(), "Synthetc"))


def test_selected_identity_is_preserved_across_reruns(dalalos):
    dalalos.search_results["twin"] = [TWIN_A, TWIN_B]
    at = load(open_page(), symbol="twin", pick="INE222B01022")
    at.run()
    at.toggle(key="fa_crore").set_value(False).run()
    assert at.radio(key="fa_pick").value == "INE222B01022" and "BSE: 500002" in text(at)
    assert len(dalalos.requests) == 3                                     # no refetch on reruns


def test_nse_only_company(dalalos):
    dalalos.search_results["nse only"] = [NSE_ONLY]
    at = load(open_page(), symbol="nse only")
    assert dalalos.requests[0].url.path == "/v1/stocks/INE000N01011/profile"
    assert "BSE code not reported" in text(at) and "NSE only" in text(at)


def test_bse_only_company_without_isin_uses_the_bse_code(dalalos):
    dalalos.search_results["bse only"] = [BSE_ONLY]
    at = load(open_page(), symbol="bse only")
    assert dalalos.requests[0].url.path == "/v1/stocks/512345/profile"
    assert "BSE only" in text(at)


# ================================================================== coverage
def test_coverage_badges_for_a_fully_covered_company(dalalos):
    page = text(load(open_page(), symbol="TCS"))
    for badge in (":green-badge[Company found]", ":green-badge[Financials available]",
                  ":green-badge[Shareholding available]", ":green-badge[Recent filing]",
                  ":gray-badge[Corporate actions not loaded]"):
        assert badge in page


def test_coverage_with_financials_but_no_shareholding(dalalos):
    dalalos.errors["shareholding"] = httpx.Response(404, json={"status": "error", "reason_code": "not_found",
                                                               "error": "none"})
    page = text(load(open_page(), symbol="TCS"))
    assert ":green-badge[Financials available]" in page and ":gray-badge[Shareholding unavailable]" in page


def test_coverage_with_no_filed_statements(dalalos):
    dalalos.financials["auto"] = {"status": "success", **META, "reason_code": "no_data", "data": None}
    page = text(load(open_page(), symbol="TCS"))
    assert ":gray-badge[Financials unavailable]" in page and "Recent filing" not in page.split("Financials")[0]


def test_coverage_flags_no_recent_filing(dalalos):
    old = fin_body()
    for i, end in enumerate(("2024-09-30", "2024-06-30", "2023-09-30")):
        old["data"]["periods"][i]["period_end"] = end
    dalalos.financials["auto"] = old
    assert ":orange-badge[No recent filing]" in text(load(open_page(), symbol="TCS"))


def test_coverage_after_corporate_actions_load(dalalos):
    at = load(open_page(), symbol="TCS")
    at.button(key="fa_events_load").click().run()
    assert ":green-badge[Corporate actions available]" in text(at)


# ================================================================== overview UX
def test_market_snapshot_cards_have_labels_values_and_units(dalalos):
    at = load(open_page(), symbol="TCS")
    price = card(at, "Last price")
    assert '<div class="fa-value">₹3,500.00</div>' in price and "INR per share (market currency)" in price
    cap = card(at, "Market capitalisation")
    assert "₹12,50,000 Cr" in cap and "INR crore, converted from the reported INR value" in cap
    assert "reported value: 1,25,00,00,00,00,000.00 INR" in cap         # exact value kept in the tooltip
    assert "₹4,000.00" in card(at, "52-week high") and "₹3,000.00" in card(at, "52-week low")
    face = card(at, "Face value")
    assert '<div class="fa-value">1</div>' in face and "unit not documented by DalalOS" in face
    assert "Price change is not shown" in text(at) and "Price change</div>" not in html_cards(at)


def test_valuation_cards_keep_value_unit_and_origin_together(dalalos):
    at = load(open_page(), symbol="TCS")
    pe = card(at, "P/E")
    assert '<div class="fa-value">25.00x</div>' in pe and "times (price ÷ earnings per share)" in pe
    assert "fa-origin-prov" in pe                                       # provider-reported
    roe = card(at, "ROE (BSE-reported)")
    assert '<div class="fa-value">45.0%</div>' in roe and "percent of equity" in roe and "fa-origin-prov" in roe
    qtap_roe = card(at, "ROE (annual)")                                 # quarterly data: no annual ROE
    assert '<div class="fa-value">Unavailable</div>' in qtap_roe and "not calculated" in qtap_roe
    assert '<div class="fa-value">0' not in html_cards(at)                  # nothing shown as a zero
    ev = card(at, "EV/EBITDA")
    assert '<div class="fa-value">Unavailable</div>' in ev


def test_calculated_valuation_cards_are_marked_as_qtap(dalalos):
    annual = [{"period_end": end, "months": 12, "statement_type": "consolidated", "fiscal_label": label,
               "income": {"revenue_from_operations": rev, "net_income_owners": ni},
               "balance_sheet": {"total_assets": 9e12, "stockholders_equity": eq, "total_debt": 1e12}}
              for end, label, rev, ni, eq in (("2026-03-31", "FY26", 1.2e12, 2e11, 1.1e12),
                                              ("2025-03-31", "FY25", 1.0e12, 1.8e11, 0.9e12))]
    dalalos.financials["auto"] = fin_body(periods=annual, period_type="annual")
    at = load(open_page(), symbol="TCS", period="annual")
    roe = card(at, "ROE (annual)")
    assert "fa-origin-calc" in roe and '<div class="fa-value">20.0%</div>' in roe     # 2e11 / avg(1.1e12, 0.9e12)
    assert "percent of average equity" in roe and "fa-origin-prov" in card(at, "P/E")


def test_overview_css_is_scoped_and_wraps(dalalos):
    at = load(open_page(), symbol="TCS")
    css = next(h.proto.body for h in at.get("html") if "<style>" in h.proto.body)
    rules = [line for line in css.splitlines() if "{" in line]
    assert rules and all(line.strip().startswith(".st-key-fa_page") for line in rules)   # no global styling
    assert "repeat(auto-fill, minmax(178px, 1fr))" in css and "overflow-wrap: anywhere" in css
