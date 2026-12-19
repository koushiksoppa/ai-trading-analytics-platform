"""Import regressions for the fundamentals modules (each import runs in a fresh interpreter, so a module cached
by the test process cannot hide a missing name) and the shared constants they rely on."""

import subprocess
import sys

import pytest

from qtap.fundamentals import events, models

# event types listed for get_corporate_actions in the DalalOS tool reference (dalalos.in/tools)
DOCUMENTED_ACTION_TYPES = {"dividend", "bonus", "split", "consolidation", "rights", "buyback", "demerger",
                           "spinoff", "merger", "distribution", "other"}
# peer fields listed for get_peer_comparison, with their documented units (rupees, ratios, fractions)
DOCUMENTED_PEER_UNITS = {"market_cap": "INR", "price": "INR", "pe": "x", "pb": "x", "revenue_ttm": "INR",
                         "net_income_ttm": "INR", "net_margin": "fraction", "roe": "fraction", "roa": "fraction",
                         "roce": "fraction", "debt_to_equity": "x"}


@pytest.mark.parametrize("statement", [
    "from qtap.fundamentals.events import compare_peers, dividend_timeline, filter_actions",
    "from qtap.fundamentals.research import build_digest, generate_report, review",
    "from qtap.dashboard import fundamentals_page",
    "from qtap.fundamentals.models import CORPORATE_ACTION_TYPES, PEER_METRICS, PEER_IDENTITY",
])
def test_module_imports_in_a_fresh_interpreter(statement):
    done = subprocess.run([sys.executable, "-c", statement + "; print('ok')"], capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0 and done.stdout.strip().endswith("ok"), done.stderr[-2000:]


def test_corporate_action_types_match_the_documented_types():
    assert set(models.CORPORATE_ACTION_TYPES) == DOCUMENTED_ACTION_TYPES
    assert len(models.CORPORATE_ACTION_TYPES) == len(DOCUMENTED_ACTION_TYPES)          # no duplicates
    assert events.CORPORATE_ACTION_TYPES is models.CORPORATE_ACTION_TYPES             # one definition


def test_client_and_filters_use_the_same_action_types():
    from qtap.fundamentals import client

    assert client.CORPORATE_ACTION_TYPES is models.CORPORATE_ACTION_TYPES
    with pytest.raises(ValueError):
        events.filter_actions([], ["ipo"])                                            # undocumented type


def test_peer_metrics_are_defined_with_documented_units():
    assert models.PEER_METRICS == DOCUMENTED_PEER_UNITS
    assert events.PEER_METRICS is models.PEER_METRICS
    assert events.TTM_DEPENDENT <= set(models.PEER_METRICS)                           # TTM metrics are peer metrics
    assert models.PEER_IDENTITY == ("name", "nse_symbol", "isin")


def test_peer_metrics_drive_parsing_and_comparison():
    meta = models.ResponseMeta(endpoint="/stocks/SYN/peers")
    peers = models.Peers.from_response({"peers": [
        {"name": "Query", "nse_symbol": "SYN", "is_query": True, "ttm_basis": "consolidated",
         **{k: 1.0 for k in models.PEER_METRICS}},
        {"name": "Peer", "nse_symbol": "PEER", "ttm_basis": "consolidated", **{k: 2.0 for k in models.PEER_METRICS},
         "ev_sales": 3.0}]}, meta)
    query, peer = peers.rows
    assert set(query.metrics) == set(models.PEER_METRICS) and peer.other_numeric == {"ev_sales": 3.0}
    comparisons = events.compare_peers(peers)
    assert all(set(c.comparable) == set(models.PEER_METRICS) for c in comparisons)
    assert comparisons[1].comparable == {k: 2.0 for k in models.PEER_METRICS}
