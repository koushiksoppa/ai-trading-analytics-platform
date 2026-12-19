"""DalalOS fundamentals client (phase 1). Offline: every request goes to an httpx.MockTransport.

The fixture payloads follow the documented envelope and the field paths observed in the TCS
smoke test. Their values are SYNTHETIC (made up for tests) and are not market data.
"""

import copy
import json
import logging
from datetime import date

import httpx
import pytest

from qtap.fundamentals import exceptions as E
from qtap.fundamentals.cache import ResponseCache, cache_key
from qtap.fundamentals.client import DalalOSClient, normalise_symbol
from qtap.fundamentals.models import classify_unit
from qtap.settings import DALALOS_BASE_URL, Settings, load_settings

FAKE_KEY = "isk_test_" + "notARealKey0" * 3   # not a real credential
META = {"source": "indian-stock-mcp", "cached_at": "2026-12-18T10:00:00Z", "stale": False, "error": None,
        "reason_code": None, "data_age_seconds": 120, "as_of": "2026-12-18"}

PROFILE = {"status": "success", **META, "data": {
    "identity": {"isin": "INE000X01010", "name": "Example Software Limited", "nse_symbol": "EXSW",
                 "bse_code": "500000", "sector": "Information Technology",
                 "industry": "Computers - Software & Consulting", "company_type": "company", "face_value": 1,
                 "listing_date": "2004-08-25"},
    "market": {"price": 1000.5, "market_cap": 1.0e12, "pe": 25.0, "pb": 10.0, "currency": "INR",
               "source": "nse-bhavcopy", "trade_date": "2026-12-18"},
    "fundamentals": {"statement_type": "consolidated", "period_type": "quarterly", "latest_period_end": "2026-09-30",
                     "latest_fiscal_label": "Q2 FY27", "latest_period_income": {"revenue": 100.0}}}}

FINANCIALS = {"status": "success", **META, "as_of": "2026-09-30",
              "freshness": {"stale": False, "period": {"as_of": "2026-09-30", "status": "latest_filed"},
                            "source_check": {"status": "recent"}, "reason_codes": ["ok"]},
              "source": "bse-xbrl", "data": {
                  "isin": "INE000X01010", "name": "Example Software Limited", "nse_symbol": "EXSW",
                  "statement_type": "consolidated", "period_type": "quarterly", "currency": "INR",
                  "statement_scope": {"requested": "consolidated", "served": "consolidated", "reason": None,
                                      "consolidated_latest": "2026-09-30", "standalone_latest": "2026-09-30"},
                  "periods": [
                      {"period_end": "2026-09-30", "period_start": "2026-07-01", "fiscal_label": "Q2 FY27",
                       "statement_type": "consolidated", "months": 3, "audited": False,
                       "filed_at": "2026-10-10T12:00:00Z", "source": "bse-xbrl",
                       "source_document_url": "https://example.invalid/filing.xml",
                       "income": {"revenue": 650000000000.0, "net_income": None, "eps": 30.5},
                       "balance_sheet": None, "ratios": {"net_margin": 0.19},
                       "balance_sheet_available": False, "cash_flow_available": False},
                      {"period_end": "2026-06-30", "fiscal_label": "Q1 FY27", "statement_type": "consolidated",
                       "income": {"revenue": 630000000000.0, "net_income": 120000000000.0, "eps": {"basic": 29.0}},
                       "ratios": {}}],
                  "ttm": {"period_end": "2026-09-30", "statement_type": "consolidated", "periods": [1, 2, 3, 4]},
                  "definitions": {"income": {
                      "revenue": {"measure": "Revenue", "basis": "reported", "unit": "INR", "glossary": "..."},
                      "eps": {"measure": "EPS", "basis": "basic", "unit": "INR per share"}},
                      "ratios": {"net_margin": {"measure": "Net margin", "unit": "fraction"}}},
                  "total_rows": 30, "returned_rows": 2, "truncated": True}}

SHAREHOLDING = {"status": "success", **META, "source": "bse-shp", "as_of": "2026-09-30", "data": {
    "isin": "INE000X01010", "name": "Example Software Limited", "nse_symbol": "EXSW",
    "periods": [
        {"period_end": "2026-09-30", "source": "bse-shp", "status": "original", "filed_at": "2026-10-15",
         "promoter_pct": 71.5, "fii_pct": 12.0, "dii_pct": 10.5, "public_pct": 28.5, "retail_and_other_pct": 6.0,
         "non_promoter_pct": 28.5},
        {"period_end": "2026-06-30", "source": "bse-shp", "status": "original",
         "promoter_pct": 71.6, "fii_pct": None, "dii_pct": "n/a", "public_pct": 28.4}],
    "latest": {"promoter_pct": {"value": 71.5, "period_end": "2026-09-30"},
               "mf_pct": {"value": None, "period_end": "2026-09-30"}},
    "periods_available": 40, "total_rows": 40, "returned_rows": 2, "truncated": True,
    "window_change": {"from_period_end": "2026-06-30", "to_period_end": "2026-09-30"}}}


class Recorder:
    """MockTransport handler: answers from a queue and records every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(item, Exception):
            raise item
        if isinstance(item, httpx.Response):
            return item
        return httpx.Response(200, json=item, headers={"X-DalalOS-Credits-Charged": "1"})


def client_for(handler, cache=None, **kw) -> DalalOSClient:
    return DalalOSClient(FAKE_KEY, DALALOS_BASE_URL, 15, cache=cache, transport=httpx.MockTransport(handler), **kw)


def error(status, reason, message="something went wrong", headers=None):
    return httpx.Response(status, json={"status": "error", "error": message, "reason_code": reason},
                          headers=headers or {})


# ------------------------------------------------------------------ successful responses
def test_profile_request_and_parsing():
    rec = Recorder(PROFILE)
    p = client_for(rec).profile("exsw.ns")
    req = rec.requests[0]
    assert str(req.url) == f"{DALALOS_BASE_URL}/stocks/EXSW/profile"
    assert req.method == "GET" and req.headers["Authorization"] == f"Bearer {FAKE_KEY}"
    assert (p.name, p.nse_symbol, p.isin, p.sector) == ("Example Software Limited", "EXSW", "INE000X01010",
                                                         "Information Technology")
    assert p.market_currency == "INR" and p.fundamentals_statement_type == "consolidated"
    assert p.latest_period_end == date(2026, 9, 30) and p.face_value == 1
    m = p.meta
    assert (m.source, m.stale, m.data_age_seconds, m.cached_at, m.as_of) == (
        "indian-stock-mcp", False, 120, "2026-12-18T10:00:00Z", "2026-12-18")
    assert m.credits_charged == "1" and not m.from_cache and m.endpoint == "/stocks/EXSW/profile"


def test_financials_request_metadata_scope_and_periods():
    rec = Recorder(FINANCIALS)
    f = client_for(rec).financials("EXSW", period_type="quarterly", statement_type="consolidated", limit=2)
    assert dict(rec.requests[0].url.params) == {"period_type": "quarterly", "statement_type": "consolidated",
                                                "limit": "2"}
    assert f.currency == "INR" and f.statement_type == "consolidated" and f.period_type == "quarterly"
    assert f.statement_scope.requested == "consolidated" and f.statement_scope.served == "consolidated"
    assert not f.scope_mismatch and f.periods_with_other_statement_type == []
    assert [p.period_end for p in f.periods] == [date(2026, 9, 30), date(2026, 6, 30)]
    assert f.periods[0].fiscal_label == "Q2 FY27" and f.periods[0].source == "bse-xbrl"
    assert f.periods[0].balance_sheet is None and f.periods[0].balance_sheet_available is False
    assert (f.total_rows, f.returned_rows, f.truncated) == (30, 2, True)
    assert f.meta.freshness["period"]["status"] == "latest_filed" and f.meta.source == "bse-xbrl"


def test_shareholding_request_and_parsing():
    rec = Recorder(SHAREHOLDING)
    s = client_for(rec).shareholding("EXSW", limit=2)
    assert dict(rec.requests[0].url.params) == {"limit": "2"}
    first, second = s.periods
    assert first.values["promoter_pct"] == 71.5 and first.values["fii_pct"] == 12.0 and first.status == "original"
    assert second.values["fii_pct"] is None              # missing stays missing, never 0
    assert second.values["dii_pct"] is None and second.unresolved == ["dii_pct"]
    assert s.latest["promoter_pct"].value == 71.5 and s.latest["mf_pct"].value is None
    assert s.latest["mf_pct"].status == "missing" and s.periods_available == 40 and s.truncated is True


def test_symbols_with_special_characters_are_url_encoded():
    rec = Recorder(PROFILE)
    client_for(rec).profile("M&M.NS")
    assert rec.requests[0].url.raw_path == b"/v1/stocks/M%26M/profile"


@pytest.mark.parametrize("bad", ["^NSEI", "", "TCS/../x", "A" * 25, "tc s"])
def test_invalid_symbols_are_refused_before_any_request(bad):
    rec = Recorder(PROFILE)
    with pytest.raises(E.BadRequestError):
        client_for(rec).profile(bad)
    assert rec.requests == []


def test_normalise_symbol():
    assert normalise_symbol(" tcs.ns ") == "TCS" and normalise_symbol("BAJAJ-AUTO.NS") == "BAJAJ-AUTO"


# ------------------------------------------------------------------ units and missing data
def test_units_come_from_definitions_only():
    f = client_for(Recorder(FINANCIALS)).financials("EXSW")
    rev = f.figure(0, "income", "revenue")
    assert rev.value == 650000000000.0 and rev.status == "ok"
    assert (rev.unit.unit, rev.unit.kind, rev.unit.scale, rev.unit.measure) == ("INR", "currency", None, "Revenue")
    assert f.figure(0, "income", "eps").unit.kind == "per_share"
    assert f.figure(0, "ratios", "net_margin").unit.kind == "fraction"
    # a field without a definition has no unit: nothing is assumed (in particular not "crore")
    undefined = f.unit("balance_sheet", "total_assets")
    assert undefined.unit is None and undefined.kind == "unknown" and undefined.scale is None


def test_missing_and_unresolved_figures_are_not_zero():
    f = client_for(Recorder(FINANCIALS)).financials("EXSW")
    assert f.figure(0, "income", "net_income").value is None
    assert f.figure(0, "income", "net_income").status == "missing"
    assert f.figure(0, "income", "ebitda").status == "missing"          # field absent
    assert f.figure(0, "balance_sheet", "total_assets").status == "missing"  # section absent
    eps = f.figure(1, "income", "eps")                                   # non-number shape
    assert eps.value is None and eps.status == "unresolved" and eps.raw == {"basic": 29.0}


@pytest.mark.parametrize("unit, kind, scale", [
    ("INR", "currency", None), ("INR crore", "currency", "crore"), ("rupees", "currency", None),
    ("fraction", "fraction", None), ("percent", "percent", None), ("%", "percent", None),
    ("INR per share", "per_share", None), ("years", "unrecognised", None), (None, "unknown", None),
    ("", "unknown", None)])
def test_unit_classification_never_invents_a_scale(unit, kind, scale):
    assert classify_unit(unit) == (kind, scale)


def test_no_data_is_an_empty_success_not_an_error():
    body = {"status": "success", **META, "reason_code": "no_data", "data": None}
    s = client_for(Recorder(body)).shareholding("EXSW")
    assert s.meta.no_data and s.periods == [] and s.latest == {}


# ------------------------------------------------------------------ statement scope
def scoped(requested, served, reason=None, period_type=None):
    body = copy.deepcopy(FINANCIALS)
    body["data"]["statement_type"] = served
    body["data"]["statement_scope"].update(requested=requested, served=served, reason=reason)
    for p in body["data"]["periods"]:
        p["statement_type"] = period_type or served
    return body


def test_statement_scope_mismatch_is_reported():
    rec = Recorder(scoped("consolidated", "standalone", "consolidated_not_filed"))
    f = client_for(rec).financials("EXSW", statement_type="consolidated")
    assert f.scope_mismatch and f.requested_statement_type == "consolidated"
    assert f.served_statement_type == "standalone" and f.statement_scope.reason == "consolidated_not_filed"


def test_statement_scope_mismatch_can_be_made_strict():
    rec = Recorder(scoped("consolidated", "standalone", "consolidated_not_filed"))
    with pytest.raises(E.StatementScopeMismatchError, match="served standalone.*consolidated_not_filed"):
        client_for(rec).financials("EXSW", statement_type="consolidated", require_scope_match=True)


def test_periods_with_a_different_statement_type_are_listed():
    f = client_for(Recorder(scoped("consolidated", "consolidated", period_type="standalone"))).financials("EXSW")
    assert not f.scope_mismatch and f.periods_with_other_statement_type == [date(2026, 9, 30), date(2026, 6, 30)]


def test_consolidated_and_standalone_are_cached_separately():
    rec = Recorder(FINANCIALS, scoped("standalone", "standalone"))
    client = client_for(rec, cache=ResponseCache(3600))
    a = client.financials("EXSW", statement_type="consolidated")
    b = client.financials("EXSW", statement_type="standalone")
    assert len(rec.requests) == 2
    assert a.served_statement_type == "consolidated" and b.served_statement_type == "standalone"
    assert client.financials("EXSW", statement_type="standalone").meta.from_cache and len(rec.requests) == 2


@pytest.mark.parametrize("period_type", ["quarterly", "half_yearly", "annual"])
@pytest.mark.parametrize("statement_type", ["auto", "consolidated", "standalone"])
def test_every_documented_parameter_combination_is_sent(period_type, statement_type):
    rec = Recorder(scoped(statement_type, "consolidated" if statement_type == "auto" else statement_type))
    f = client_for(rec).financials("EXSW", period_type=period_type, statement_type=statement_type)
    assert dict(rec.requests[0].url.params) == {"period_type": period_type, "statement_type": statement_type}
    assert f.requested_period_type == period_type and f.requested_statement_type == statement_type
    assert not f.scope_mismatch


def test_defaults_match_the_documented_api_defaults():
    rec = Recorder(FINANCIALS)
    client_for(rec).financials("EXSW")
    assert dict(rec.requests[0].url.params) == {"period_type": "quarterly", "statement_type": "auto"}


@pytest.mark.parametrize("period_type, statement_type", [(" Annual ", "AUTO"), ("HALF_YEARLY", " Standalone")])
def test_parameter_values_are_case_and_space_insensitive(period_type, statement_type):
    rec = Recorder(FINANCIALS)
    client_for(rec).financials("EXSW", period_type=period_type, statement_type=statement_type)
    assert dict(rec.requests[0].url.params) == {"period_type": period_type.strip().lower(),
                                                "statement_type": statement_type.strip().lower()}


def test_auto_reports_the_served_type_and_never_mismatches():
    rec = Recorder(scoped("auto", "standalone", "consolidated_not_filed"))
    f = client_for(rec).financials("EXSW", statement_type="auto", require_scope_match=True)  # does not raise
    assert not f.scope_mismatch and f.served_statement_type == "standalone"
    assert f.statement_scope.reason == "consolidated_not_filed"


def test_auto_and_explicit_requests_are_cached_separately():
    rec = Recorder(scoped("auto", "consolidated"), FINANCIALS)
    client = client_for(rec, cache=ResponseCache(3600))
    client.financials("EXSW", statement_type="auto")
    assert not client.financials("EXSW", statement_type="consolidated").meta.from_cache
    assert len(rec.requests) == 2


def test_quarterly_period_without_balance_sheet_is_missing_not_zero():
    """Balance sheets are generally filed half-yearly, so a quarterly period may lack one."""
    f = client_for(Recorder(FINANCIALS)).financials("EXSW")
    assert f.periods[0].balance_sheet is None and f.periods[0].balance_sheet_available is False
    assert f.figure(0, "balance_sheet", "total_assets").value is None


@pytest.mark.parametrize("kw", [{"statement_type": "both"}, {"statement_type": "consolidated_standalone"},
                                {"statement_type": ""}, {"period_type": "Q-1"}, {"period_type": "monthly"},
                                {"period_type": "yearly"}, {"period_type": "half-yearly"}, {"period_type": ""},
                                {"limit": 0}, {"limit": -1}, {"limit": True}, {"limit": "2"}])
def test_invalid_financials_parameters_are_refused(kw):
    rec = Recorder(FINANCIALS)
    with pytest.raises(E.BadRequestError):
        client_for(rec).financials("EXSW", **kw)
    assert rec.requests == []


# ------------------------------------------------------------------ errors
@pytest.mark.parametrize("status, reason, cls, phrase", [
    (400, "bad_request", E.BadRequestError, "rejected the request parameters"),
    (401, "unauthorized", E.AuthenticationError, "Check DALALOS_API_KEY"),
    (402, "quota_exceeded", E.QuotaExceededError, "no API credits left"),
    (403, "surface_not_in_plan", E.PermissionDeniedError, "plan does not allow"),
    (404, "not_found", E.NotFoundError, "no company for this symbol"),
    (409, "snapshot_expired", E.ConflictError, "conflict"),
    (503, "snapshot_unavailable", E.ServerError, "HTTP 503"),
])
def test_http_errors_map_to_typed_errors_without_retry(status, reason, cls, phrase):
    rec = Recorder(error(status, reason))
    with pytest.raises(cls) as exc:
        client_for(rec, cache=ResponseCache(3600)).profile("EXSW")
    assert exc.value.status_code == status and exc.value.reason_code == reason and phrase in str(exc.value)
    assert len(rec.requests) == 1  # never retried


def test_failures_are_not_cached():
    cache = ResponseCache(3600)
    rec = Recorder(error(402, "quota_exceeded"), PROFILE)
    client = client_for(rec, cache=cache)
    with pytest.raises(E.QuotaExceededError):
        client.profile("EXSW")
    assert cache.get(cache_key("/stocks/EXSW/profile", {})) is None
    assert client.profile("EXSW").name == "Example Software Limited" and len(rec.requests) == 2


def test_429_with_retry_after_is_retried_once_after_waiting():
    waits = []
    rec = Recorder(error(429, "rate_limited", headers={"Retry-After": "2"}), PROFILE)
    p = client_for(rec, sleep=waits.append).profile("EXSW")
    assert p.name == "Example Software Limited" and waits == [2.0] and len(rec.requests) == 2


def test_429_without_retry_after_is_not_retried():
    waits = []
    rec = Recorder(error(429, "concurrency_limited"))
    with pytest.raises(E.RateLimitError) as exc:
        client_for(rec, sleep=waits.append).profile("EXSW")
    assert exc.value.retry_after is None and waits == [] and len(rec.requests) == 1


def test_429_retry_is_bounded():
    waits = []
    rec = Recorder(error(429, "rate_limited", headers={"Retry-After": "1"}))
    with pytest.raises(E.RateLimitError) as exc:
        client_for(rec, sleep=waits.append, max_rate_limit_retries=1).profile("EXSW")
    assert exc.value.retry_after == 1.0 and waits == [1.0] and len(rec.requests) == 2


def test_429_with_too_long_retry_after_is_not_waited_for():
    waits = []
    rec = Recorder(error(429, "rate_limited", headers={"Retry-After": "600"}))
    with pytest.raises(E.RateLimitError, match="Retry after 600 s"):
        client_for(rec, sleep=waits.append).profile("EXSW")
    assert waits == [] and len(rec.requests) == 1


def test_timeout_and_connection_errors():
    rec = Recorder(httpx.ReadTimeout("timed out"))
    with pytest.raises(E.DalalOSTimeoutError, match="within 15 s"):
        client_for(rec).profile("EXSW")
    assert len(rec.requests) == 1
    with pytest.raises(E.DalalOSConnectionError):
        client_for(Recorder(httpx.ConnectError("refused"))).profile("EXSW")


def test_client_uses_explicit_timeout():
    assert client_for(Recorder(PROFILE)).timeout == httpx.Timeout(15)
    c = DalalOSClient(FAKE_KEY, timeout_seconds=7, transport=httpx.MockTransport(Recorder(PROFILE)))
    assert c.timeout.read == 7 and c.timeout.connect == 7


@pytest.mark.parametrize("response", [
    httpx.Response(200, text="<html>gateway</html>"),
    httpx.Response(200, json=["not", "an", "envelope"]),
    httpx.Response(200, json={"status": "maybe", "data": {}}),
    httpx.Response(200, json={"status": "success", "data": "text"}),
    httpx.Response(200, json={"status": "success"}),
    httpx.Response(200, json={"status": "error", "error": "x", "reason_code": "y"}),
])
def test_malformed_responses_are_rejected_and_not_cached(response):
    cache = ResponseCache(3600)
    with pytest.raises(E.MalformedResponseError):
        client_for(Recorder(response), cache=cache).profile("EXSW")
    assert cache.get(cache_key("/stocks/EXSW/profile", {})) is None


# ------------------------------------------------------------------ the key never leaks
def test_key_never_appears_in_errors_logs_or_repr(caplog):
    leaky = error(401, "unauthorized", message=f"key {FAKE_KEY} is not valid")
    caplog.set_level(logging.DEBUG)
    client = client_for(Recorder(leaky))
    with pytest.raises(E.AuthenticationError) as exc:
        client.profile("EXSW")
    texts = [str(exc.value), repr(exc.value), exc.value.message, repr(client), caplog.text]
    assert all(FAKE_KEY not in t for t in texts)
    assert E.REDACTED in str(exc.value)
    assert exc.value.__cause__ is None and exc.value.__context__ is None  # no chained request objects


def test_key_never_reaches_the_cache(tmp_path):
    cache = ResponseCache(3600, tmp_path)
    client_for(Recorder(PROFILE), cache=cache).profile("EXSW")
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1 and FAKE_KEY not in files[0].read_text(encoding="utf-8")
    assert FAKE_KEY not in cache_key("/stocks/EXSW/profile", {})


def test_timeout_error_text_has_no_key():
    with pytest.raises(E.DalalOSTimeoutError) as exc:
        client_for(Recorder(httpx.ReadTimeout(f"timed out {FAKE_KEY}"))).profile("EXSW")
    assert FAKE_KEY not in str(exc.value) and exc.value.__cause__ is None


# ------------------------------------------------------------------ caching
def test_successful_response_is_cached_and_served_without_a_request():
    rec = Recorder(PROFILE)
    client = client_for(rec, cache=ResponseCache(3600))
    first, second = client.profile("EXSW"), client.profile("exsw")
    assert len(rec.requests) == 1
    assert not first.meta.from_cache and second.meta.from_cache
    assert second.meta.credits_charged is None and second.meta.fetched_at == first.meta.fetched_at
    assert second.meta.source == "indian-stock-mcp" and second.meta.as_of == "2026-12-18"


def test_cache_expiry():
    now = [1_000_000.0]
    rec = Recorder(PROFILE)
    client = client_for(rec, cache=ResponseCache(24 * 3600, clock=lambda: now[0]))
    client.profile("EXSW")
    now[0] += 24 * 3600 - 1
    client.profile("EXSW")
    assert len(rec.requests) == 1
    now[0] += 2
    assert not client.profile("EXSW").meta.from_cache and len(rec.requests) == 2


def test_disk_cache_survives_a_new_client(tmp_path):
    rec = Recorder(SHAREHOLDING)
    client_for(rec, cache=ResponseCache(3600, tmp_path)).shareholding("EXSW", limit=2)
    again = client_for(rec, cache=ResponseCache(3600, tmp_path)).shareholding("EXSW", limit=2)
    assert again.meta.from_cache and len(rec.requests) == 1
    assert client_for(rec, cache=ResponseCache(3600, tmp_path)).shareholding("EXSW", limit=3) and len(rec.requests) == 2


def test_corrupt_cache_file_is_ignored(tmp_path):
    cache = ResponseCache(3600, tmp_path)
    (tmp_path / f"{cache_key('/stocks/EXSW/profile', {})}.json").write_text("{not json", encoding="utf-8")
    rec = Recorder(PROFILE)
    assert client_for(rec, cache=cache).profile("EXSW").name and len(rec.requests) == 1


def test_zero_ttl_disables_caching():
    rec = Recorder(PROFILE)
    client = client_for(rec, cache=ResponseCache(0))
    client.profile("EXSW")
    client.profile("EXSW")
    assert len(rec.requests) == 2


# ------------------------------------------------------------------ settings
def test_settings_defaults_and_client_from_settings(tmp_path, monkeypatch):
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    s = Settings(dalalos_api_key=FAKE_KEY, dalalos_cache_dir=tmp_path)
    assert (s.dalalos_base_url, s.dalalos_timeout_seconds, s.dalalos_cache_ttl_hours) == (
        "https://mcp.dalalos.in/v1", 15.0, 24.0)
    assert s.dalalos_config_error is None and FAKE_KEY not in repr(s)
    client = DalalOSClient.from_settings(s, transport=httpx.MockTransport(Recorder(PROFILE)))
    assert client.cache.ttl_seconds == 24 * 3600 and client.cache.directory == tmp_path
    assert client.timeout.read == 15


@pytest.mark.parametrize("kw, phrase", [({}, "DALALOS_API_KEY"), ({"dalalos_api_key": "  "}, "DALALOS_API_KEY"),
                                        ({"dalalos_api_key": "<your-dalalos-key>"}, "does not look like"),
                                        ({"dalalos_api_key": FAKE_KEY, "dalalos_base_url": "http://x"}, "https")])
def test_missing_or_invalid_configuration(monkeypatch, kw, phrase):
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    s = Settings(**kw)
    assert phrase in s.dalalos_config_error
    with pytest.raises(E.DalalOSNotConfiguredError, match=phrase):
        DalalOSClient.from_settings(s)


def test_dalalos_key_in_streamlit_secrets_is_treated_as_hosted(monkeypatch):
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.delenv("DALALOS_API_KEY")
    s = load_settings({"dalalos_api_key": FAKE_KEY})
    assert s.dalalos_config_error is None and s.dalalos_public_access_blocked
    assert not s.ai_public_access_blocked  # a data key does not change the AI rule
    assert not load_settings({}).dalalos_public_access_blocked


def test_test_suite_never_sees_a_real_key():
    from qtap.settings import get_settings

    assert get_settings().dalalos_api_key_value() == ""


def test_fixtures_are_valid_json_round_trips():
    for body in (PROFILE, FINANCIALS, SHAREHOLDING):
        assert json.loads(json.dumps(body)) == body
