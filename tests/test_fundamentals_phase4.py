"""Phase 4: corporate actions, dividends and peers (client, models, filtering, peer compatibility).

Offline (httpx.MockTransport). ALL PAYLOADS ARE SYNTHETIC and follow the field names in the DalalOS
tool reference; they are not market data.
"""

from datetime import date

import httpx
import pytest

from qtap.fundamentals import exceptions as E
from qtap.fundamentals.cache import ResponseCache
from qtap.fundamentals.client import DalalOSClient
from qtap.fundamentals.events import compare_peers, dividend_timeline, filter_actions
from qtap.settings import DALALOS_BASE_URL

FAKE_KEY = "isk_test_" + "notARealKey0" * 3
META = {"source": "bse-announcements", "cached_at": "2026-12-18T10:00:00Z", "stale": False, "error": None,
        "reason_code": None, "data_age_seconds": 30, "as_of": "2026-12-18"}

ACTIONS = {"status": "success", **META, "data": {"nse_symbol": "SYN", "count": 5, "actions": [
    {"event_type": "dividend", "sub_type": "final", "amount": 24.0, "ex_date": "2026-06-15",
     "record_date": "2026-06-16", "payment_date": "2026-07-01", "raw_purpose": "Final Dividend - Rs 24 Per Share",
     "source_url": "https://example.invalid/a1"},
    {"event_type": "split", "ratio_text": "10:1", "ex_date": "2025-03-10", "raw_purpose": "Stock Split From Rs.10/- "
     "to Rs.1/-", "source_url": None, "source_url_reason": "no_matching_announcement"},
    {"event_type": "bonus", "ratio_text": "1:1", "ex_date": "2024-09-02", "raw_purpose": "Bonus 1:1"},
    {"event_type": "rights", "ratio_text": "1:5", "amount": 150.0, "ex_date": "2023-01-20"},
    {"event_type": "dividend", "sub_type": "interim", "amount": None, "ex_date": None}]}}

DIVIDENDS = {"status": "success", **META, "data": {
    "nse_symbol": "SYN", "trailing_12m_dividend": 34.0, "dividend_yield": 0.0097, "payout_ratio": 0.45,
    "dividends": [{"ex_date": "2026-06-15", "type": "final", "amount": 24.0, "record_date": "2026-06-16"},
                  {"ex_date": "2026-01-10", "type": "interim", "amount": 10.0},
                  {"ex_date": "2025-06-14", "type": "final", "amount": None, "amount_unavailable": True},
                  {"ex_date": "2025-01-11", "type": "special", "amount": "n/a"}],
    "annual_totals": [{"fy": "FY26", "total": 34.0, "count": 2, "fy_end_price_date": "2026-03-31"},
                      {"fy": "FY25", "total": None, "count": 2}]}}

PEERS = {"status": "success", **META, "data": {
    "grain": "isubgroup", "grain_value": "Computers - Software", "grain_widened": False, "size_banded": True,
    "peer_count": 3, "peer_medians": {"pe": 24.0, "pb": 8.0, "net_margin": 0.18, "roe": 0.3},
    "peers": [
        {"name": "Synthetic Software Ltd", "nse_symbol": "SYN", "isin": "INE000S01010", "is_query": True,
         "ttm_basis": "consolidated", "market_cap": 1.2e13, "price": 3500.0, "pe": 25.0, "pb": 10.0,
         "revenue_ttm": 2.5e12, "net_income_ttm": 5e11, "net_margin": 0.2, "roe": 0.45, "debt_to_equity": 0.05,
         "ev_ebitda": 18.0},
        {"name": "Peer One Ltd", "nse_symbol": "PONE", "ttm_basis": "consolidated", "pe": 22.0, "pb": 7.0,
         "revenue_ttm": 1.0e12, "net_margin": 0.15, "roe": None, "null_reasons": {"roe": "negative_equity"},
         "null_reason_texts": {"roe": "Equity is negative, so ROE is not meaningful."}},
        {"name": "Peer Two Ltd", "nse_symbol": "PTWO", "ttm_basis": "standalone", "pe": 30.0,
         "revenue_ttm": 8e11, "net_margin": 0.1},
        {"name": "Peer Three Ltd", "nse_symbol": "PTHR", "pe": 19.0, "net_margin": {"value": 0.12}}]}}


class Recorder:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(item, Exception):
            raise item
        if isinstance(item, httpx.Response):
            return item
        return httpx.Response(200, json=item, headers={"X-DalalOS-Credits-Charged": "1"})


def client(handler, cache=None):
    return DalalOSClient(FAKE_KEY, DALALOS_BASE_URL, 15, cache=cache, transport=httpx.MockTransport(handler))


# ------------------------------------------------------------------ corporate actions
def test_corporate_actions_request_and_models():
    rec = Recorder(ACTIONS)
    ca = client(rec).corporate_actions("syn.ns", years=5, types=["split", "Dividend"])
    req = rec.requests[0]
    assert req.url.path == "/v1/stocks/SYN/corporate-actions"
    assert dict(req.url.params) == {"years": "5", "types": "dividend,split"}
    assert req.headers["Authorization"] == f"Bearer {FAKE_KEY}"
    assert ca.count == 5 and len(ca.actions) == 5 and ca.meta.source == "bse-announcements"
    div, split = ca.actions[0], ca.actions[1]
    assert (div.event_type, div.sub_type, div.amount, div.ex_date, div.record_date, div.payment_date) == (
        "dividend", "final", 24.0, date(2026, 6, 15), date(2026, 6, 16), date(2026, 7, 1))
    assert split.ratio_text == "10:1" and split.amount is None and split.amount_status == "missing"
    assert split.source_url is None and split.source_url_reason == "no_matching_announcement"
    assert ca.actions[4].ex_date is None and ca.actions[4].amount is None   # missing stays missing


def test_corporate_actions_date_range_params():
    rec = Recorder(ACTIONS)
    client(rec).corporate_actions("SYN", from_date="2020-01-01", to_date=date(2026, 12, 18))
    assert dict(rec.requests[0].url.params) == {"from": "2020-01-01", "to": "2026-12-18"}


@pytest.mark.parametrize("kw, phrase", [
    ({"years": 0}, "years"), ({"years": 11}, "years"), ({"years": True}, "years"),
    ({"years": 3, "from_date": "2024-01-01"}, "not both"),
    ({"from_date": "2026-13-01"}, "ISO date"), ({"from_date": "2026-01-02", "to_date": "2026-01-01"}, "after"),
    ({"from_date": "2010-01-01", "to_date": "2026-01-01"}, "10 years"),
    ({"types": ["split", "ipo"]}, "unknown action type")])
def test_corporate_action_parameters_are_validated_before_any_request(kw, phrase):
    rec = Recorder(ACTIONS)
    with pytest.raises(E.BadRequestError, match=phrase):
        client(rec).corporate_actions("SYN", **kw)
    assert rec.requests == []


def test_filter_actions_by_type_and_date():
    ca = client(Recorder(ACTIONS)).corporate_actions("SYN")
    assert [a.event_type for a in filter_actions(ca.actions, ["split", "bonus"])] == ["split", "bonus"]
    ranged = filter_actions(ca.actions, start=date(2024, 1, 1), end=date(2025, 12, 31))
    assert [a.ex_date for a in ranged] == [date(2025, 3, 10), date(2024, 9, 2)]   # undated action excluded
    everything = filter_actions(ca.actions)
    assert len(everything) == 5 and everything[0].ex_date == date(2026, 6, 15) and everything[-1].ex_date is None
    with pytest.raises(ValueError):
        filter_actions(ca.actions, ["ipo"])


def test_empty_corporate_actions_is_not_an_error():
    body = {"status": "success", **META, "reason_code": "no_data", "data": None}
    ca = client(Recorder(body)).corporate_actions("SYN")
    assert ca.actions == [] and ca.meta.no_data


def test_next_cursor_is_kept():
    body = {**ACTIONS, "data": {**ACTIONS["data"], "next_cursor": "abc123"}}
    assert client(Recorder(body)).corporate_actions("SYN").next_cursor == "abc123"


# ------------------------------------------------------------------ dividends
def test_dividends_models_and_amount_handling():
    rec = Recorder(DIVIDENDS)
    dv = client(rec).dividends("SYN", years=3)
    assert rec.requests[0].url.path == "/v1/stocks/SYN/dividends" and dict(rec.requests[0].url.params) == {
        "years": "3"}
    assert [d.amount for d in dv.dividends] == [24.0, 10.0, None, None]
    assert [d.amount_status for d in dv.dividends] == ["ok", "ok", "amount_unavailable", "unresolved"]
    assert dv.trailing_12m_dividend == 34.0
    assert dv.dividend_yield_raw == 0.0097                     # kept raw: the unit is not settled in the docs
    assert [(t.fy, t.total, t.count) for t in dv.annual_totals] == [("FY26", 34.0, 2), ("FY25", None, 2)]


def test_dividend_timeline_only_uses_reported_amounts():
    dv = client(Recorder(DIVIDENDS)).dividends("SYN")
    assert [(d.ex_date, d.amount) for d in dividend_timeline(dv.dividends)] == [
        (date(2026, 1, 10), 10.0), (date(2026, 6, 15), 24.0)]


# ------------------------------------------------------------------ peers
def test_peers_request_and_models():
    rec = Recorder(PEERS)
    p = client(rec).peers("SYN", limit=5)
    assert rec.requests[0].url.path == "/v1/stocks/SYN/peers" and dict(rec.requests[0].url.params) == {"limit": "5"}
    assert p.peer_count == 3 and p.grain == "isubgroup" and p.peer_medians["pe"] == 24.0
    q = p.query_row
    assert q.name == "Synthetic Software Ltd" and q.is_query and q.metrics["pe"] == 25.0
    assert q.other_numeric == {"ev_ebitda": 18.0}             # undocumented key kept raw, not modelled
    assert p.rows[3].metrics["net_margin"] is None and p.rows[3].unresolved == ["net_margin"]


@pytest.mark.parametrize("limit", [0, 16, True, "5"])
def test_peer_limit_is_validated(limit):
    rec = Recorder(PEERS)
    with pytest.raises(E.BadRequestError):
        client(rec).peers("SYN", limit=limit)
    assert rec.requests == []


def test_peer_comparison_only_compares_matching_ttm_basis():
    comps = {c.row.nse_symbol: c for c in compare_peers(client(Recorder(PEERS)).peers("SYN"))}
    assert list(comps)[0] == "SYN"                                     # query company first
    same, diff, unknown = comps["PONE"], comps["PTWO"], comps["PTHR"]
    assert same.basis == "same" and same.comparable["pe"] == 22.0 and same.comparable["revenue_ttm"] == 1.0e12
    assert same.comparable["roe"] is None and same.withheld["roe"] == "Equity is negative, so ROE is not meaningful."
    assert diff.basis == "different" and diff.comparable["revenue_ttm"] is None and diff.comparable["pe"] is None
    assert "differs" in diff.withheld["net_margin"]
    assert unknown.basis == "not_reported" and unknown.comparable["pe"] is None
    assert comps["SYN"].comparable["pe"] == 25.0                       # the query row is always shown


def test_peers_never_fabricate_missing_values():
    for comp in compare_peers(client(Recorder(PEERS)).peers("SYN")):
        for metric, value in comp.comparable.items():
            assert value is None or value == comp.row.metrics.get(metric)


# ------------------------------------------------------------------ errors, cache, secrets
@pytest.mark.parametrize("method, kw", [("corporate_actions", {}), ("dividends", {}), ("peers", {})])
@pytest.mark.parametrize("status, cls", [(401, E.AuthenticationError), (402, E.QuotaExceededError),
                                         (403, E.PermissionDeniedError), (404, E.NotFoundError),
                                         (429, E.RateLimitError)])
def test_errors_are_typed_and_never_leak_the_key(method, kw, status, cls):
    resp = httpx.Response(status, json={"status": "error", "reason_code": "x", "error": f"bad {FAKE_KEY}"})
    with pytest.raises(cls) as exc:
        getattr(client(Recorder(resp)), method)("SYN", **kw)
    assert FAKE_KEY not in str(exc.value)


@pytest.mark.parametrize("method", ["corporate_actions", "dividends", "peers"])
def test_malformed_responses_are_rejected(method):
    with pytest.raises(E.MalformedResponseError):
        getattr(client(Recorder(httpx.Response(200, text="<html>"))), method)("SYN")


def test_phase4_responses_are_cached_and_expire():
    now = [1_000.0]
    rec = Recorder(ACTIONS, DIVIDENDS, PEERS)
    c = client(rec, cache=ResponseCache(3600, clock=lambda: now[0]))
    c.corporate_actions("SYN", years=5)
    c.dividends("SYN", years=5)
    c.peers("SYN")
    assert len(rec.requests) == 3
    assert c.corporate_actions("SYN", years=5).meta.from_cache and c.peers("SYN").meta.from_cache
    assert len(rec.requests) == 3
    assert not c.corporate_actions("SYN", years=4).meta.from_cache     # different parameters, new request
    now[0] += 3601
    rec.responses = [PEERS]
    assert not c.peers("SYN").meta.from_cache and len(rec.requests) == 5
