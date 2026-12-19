"""Full-universe company search (client + models) and data-coverage states. Offline: httpx.MockTransport.

ALL PAYLOADS ARE SYNTHETIC. Search rows use the field names of the DalalOS tool reference (isin, company_id,
name, nse_symbol, bse_code, sector, industry, company_type).
"""

import logging

import httpx
import pytest

from qtap import services
from qtap.fundamentals import exceptions as E
from qtap.fundamentals.cache import ResponseCache
from qtap.fundamentals.client import DalalOSClient
from qtap.fundamentals.models import CompanySearch, ResponseMeta
from qtap.settings import DALALOS_BASE_URL

FAKE_KEY = "isk_test_" + "notARealKey0" * 3
META = {"source": "dalalos-search", "cached_at": "2026-12-18T10:00:00Z", "stale": False, "error": None,
        "reason_code": None, "data_age_seconds": 10, "as_of": "2026-12-18"}
BOTH = {"isin": "INE000S01010", "company_id": 1, "name": "Synthetic Software Ltd", "nse_symbol": "SYN",
        "bse_code": "532540", "sector": "Information Technology", "industry": "Software", "company_type": "company"}
NSE_ONLY = {"isin": "INE000N01011", "name": "Nse Only Ltd", "nse_symbol": "NSEONLY", "sector": "Industrials"}
BSE_ONLY = {"isin": "INE000B01012", "name": "Bse Only Ltd", "bse_code": 512345, "sector": "Materials"}
TWIN_A = {"isin": "INE111A01011", "name": "Twin Industries Ltd", "nse_symbol": "TWINA", "bse_code": "500001"}
TWIN_B = {"isin": "INE222B01022", "name": "TWIN INDUSTRIES LTD", "bse_code": "500002"}


class Recorder:
    def __init__(self, body):
        self.body, self.requests = body, []

    def __call__(self, request):
        self.requests.append(request)
        if isinstance(self.body, httpx.Response):
            return self.body
        return httpx.Response(200, json=self.body, headers={"X-DalalOS-Credits-Charged": "1"})


def client(handler, cache=None):
    return DalalOSClient(FAKE_KEY, DALALOS_BASE_URL, 15, cache=cache, transport=httpx.MockTransport(handler))


def body(rows, reason_code=None):
    return {"status": "success", **META, "reason_code": reason_code, "data": rows}


@pytest.mark.parametrize("query", ["Synthetic Software", "SYN", "532540", "INE000S01010"])
def test_search_by_name_symbol_bse_code_or_isin(query):
    rec = Recorder(body([BOTH]))
    found = client(rec).search_companies(f"  {query} ", limit=10)
    req = rec.requests[0]
    assert req.url.path == "/v1/search" and dict(req.url.params) == {"q": query, "limit": "10"}
    assert req.headers["Authorization"] == f"Bearer {FAKE_KEY}"
    m = found.matches[0]
    assert (m.name, m.nse_symbol, m.bse_code, m.isin, m.sector, m.industry, m.company_type) == (
        "Synthetic Software Ltd", "SYN", "532540", "INE000S01010", "Information Technology", "Software", "company")
    assert m.identifier == "INE000S01010" and m.listing == "NSE and BSE" and found.query == query


def test_nse_only_and_bse_only_companies():
    found = client(Recorder(body([NSE_ONLY, BSE_ONLY]))).search_companies("only")
    nse, bse = found.matches
    assert nse.listing == "NSE only" and nse.bse_code is None and nse.identifier == "INE000N01011"
    assert bse.listing == "BSE only" and bse.nse_symbol is None and bse.bse_code == "512345"   # int -> str
    no_isin = CompanySearch.from_response([{"name": "Bse Only", "bse_code": "512345"}],
                                          ResponseMeta(endpoint="/search"), "x").matches[0]
    assert no_isin.identifier == "512345"                     # BSE code when there is no ISIN or NSE symbol


def test_empty_and_no_data_results():
    assert client(Recorder(body([]))).search_companies("zzz").matches == []
    nodata = client(Recorder(body(None, "no_data"))).search_companies("zzz")
    assert nodata.matches == [] and nodata.shape_resolved


def test_typo_suggestion_and_duplicate_names():
    found = client(Recorder(body([TWIN_A, TWIN_B], "typo_suggestion"))).search_companies("Twin Industris")
    assert found.typo_suggestion and len(found.matches) == 2
    assert found.duplicate_names == ["TWIN INDUSTRIES LTD", "Twin Industries Ltd"]
    assert {m.identifier for m in found.matches} == {"INE111A01011", "INE222B01022"}   # still distinguishable


def test_wrapped_payload_and_unrecognised_shapes():
    wrapped = client(Recorder(body({"results": [BOTH], "count": 1}))).search_companies("syn")
    assert [m.isin for m in wrapped.matches] == ["INE000S01010"]
    odd = client(Recorder(body({"a": [BOTH], "b": [NSE_ONLY]}))).search_companies("syn")
    assert odd.matches == [] and not odd.shape_resolved          # ambiguous shape: nothing guessed


@pytest.mark.parametrize("query, limit", [("", 10), ("a", 10), ("x" * 101, 10), ("bad\x00", 10), ("TCS", 0),
                                          ("TCS", 51), ("TCS", True)])
def test_search_input_is_validated_before_any_request(query, limit):
    rec = Recorder(body([BOTH]))
    with pytest.raises(E.BadRequestError):
        client(rec).search_companies(query, limit)
    assert rec.requests == []


def test_search_is_cached_and_never_leaks_the_key(caplog):
    caplog.set_level(logging.DEBUG)
    rec = Recorder(body([BOTH]))
    c = client(rec, cache=ResponseCache(3600))
    first, second = c.search_companies("SYN"), c.search_companies("SYN")
    assert len(rec.requests) == 1 and not first.meta.from_cache and second.meta.from_cache
    c.search_companies("SYN", limit=20)
    assert len(rec.requests) == 2                                    # different limit, new request
    assert FAKE_KEY not in caplog.text


@pytest.mark.parametrize("status, cls", [(401, E.AuthenticationError), (402, E.QuotaExceededError),
                                         (429, E.RateLimitError)])
def test_search_errors_are_typed_and_safe(status, cls):
    resp = httpx.Response(status, json={"status": "error", "reason_code": "x", "error": f"bad {FAKE_KEY}"})
    with pytest.raises(cls) as exc:
        client(Recorder(resp)).search_companies("SYN")
    assert FAKE_KEY not in str(exc.value)


# ------------------------------------------------------------------ coverage states
def coverage(result):
    return {c["item"]: (c["status"], c["detail"]) for c in services.fundamentals_coverage(result)}


class _Meta:
    def __init__(self, as_of="2026-12-18"):
        self.as_of, self.stale = as_of, False


class _Fin:
    def __init__(self, ends, as_of="2026-12-18"):
        from datetime import date
        self.periods = [type("P", (), {"period_end": date.fromisoformat(e)})() for e in ends]
        self.meta = _Meta(as_of)


class _Hold(_Fin):
    pass


def test_coverage_with_all_data():
    c = coverage({"profile": type("Pr", (), {"name": "Syn"})(), "financials": _Fin(["2026-09-30", "2026-06-30"]),
                  "holdings": _Hold(["2026-09-30"]), "errors": {}})
    assert c["Company found"][0] == "available" and c["Financials"] == ("available", "2 periods, latest 2026-09-30")
    assert c["Recent filing"][0] == "available" and c["Shareholding"][0] == "available"
    assert c["Corporate actions"][0] == "not_loaded"


def test_coverage_with_financials_but_no_shareholding():
    c = coverage({"profile": None, "company": object(), "financials": _Fin(["2026-09-30"]), "holdings": None,
                  "errors": {"holdings": "DalalOS has no company for this symbol."}})
    assert c["Financials"][0] == "available"
    assert c["Shareholding"] == ("unavailable", "DalalOS has no company for this symbol.")


def test_coverage_with_no_filed_statements_and_old_filings():
    assert coverage({"financials": _Fin([]), "holdings": None, "errors": {}})["Financials"] == (
        "unavailable", "no filed financial statements returned")
    old = coverage({"financials": _Fin(["2024-03-31"]), "holdings": _Hold(["2024-03-31"]), "errors": {}})
    assert old["Recent filing"][0] == "warning" and "No recent filing" in old["Recent filing"][1]


def test_coverage_of_corporate_actions():
    base = {"financials": None, "holdings": None, "errors": {}}
    assert coverage({**base, "corporate_actions": None, "events_errors": {"corporate_actions": "x"}})[
        "Corporate actions"] == ("unavailable", "x")
    empty = type("CA", (), {"actions": []})()
    assert coverage({**base, "corporate_actions": empty})["Corporate actions"][0] == "unavailable"
