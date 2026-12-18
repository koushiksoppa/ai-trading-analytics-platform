"""v4 REST endpoints and agent tools (TestClient, offline)."""

import pytest
from fastapi.testclient import TestClient

from qtap.ai.tools import TOOLS, run_tool
from qtap.api.main import app


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_library_endpoints(client):
    all_ = client.get("/library").json()
    assert len(all_) == 45 and {"status", "summary", "breakevens", "backtest"} <= set(all_[0])
    vol = client.get("/library", params={"lab": "options", "category": "Volatility"}).json()
    assert {e["key"] for e in vol} >= {"call_calendar", "long_straddle"}
    assert client.get("/library/iron_condor").json()["status"] == "Historical backtesting available"
    assert client.get("/library/nope").status_code == 404


def test_equity_backtest_endpoint(client):
    r = client.post("/equity/backtest", json={"instrument": "^NSEBANK", "strategy": "bollinger_reversion",
                                              "params": {"k": 2.5}, "execution": "next_open", "start": "2021-01-01"})
    body = r.json()
    assert r.status_code == 200 and body["execution_model"] == "next_open" and body["instrument"] == "^NSEBANK"
    bad = client.post("/equity/backtest", json={"instrument": "^NSEI", "strategy": "rsi",
                                                "params": {"oversold": 90, "overbought": 10}})
    assert bad.status_code == 400
    assert client.post("/equity/backtest", json={"instrument": "^NSEI", "strategy": "rsi",
                                                 "execution": "vwap"}).status_code == 422
    assert set(client.get("/equity/strategies").json()) >= {"ma_rules", "macd", "zscore_reversion"}


def test_indices_compare_and_compare_endpoint(client):
    ix = client.get("/indices/compare", params={"start": "2020-01-01"}).json()
    assert ix["instruments"] == ["^NSEI", "^NSEBANK"]
    c = client.post("/compare", json={"specs": [
        {"kind": "equity", "instrument": "^NSEI", "strategy": "momentum", "name": "NIFTY momentum"},
        {"kind": "equity", "instrument": "^NSEBANK", "strategy": "momentum", "name": "BANKNIFTY momentum"}]})
    assert c.status_code == 200 and set(c.json()["metrics"]) == {"NIFTY momentum", "BANKNIFTY momentum"}
    assert client.post("/compare", json={"specs": [{"kind": "x"}]}).status_code == 400


def test_options_endpoints(client):
    strategies = client.get("/options/strategies").json()
    assert len(strategies) == 33 and strategies["covered_call"]["requirements"]["underlying_leg"]
    templates = client.get("/options/templates").json()
    assert any(t["requires_intraday"] for t in templates)
    a = client.post("/options/analyze", json={"underlying": "BANKNIFTY", "strategy": "iron_butterfly"}).json()
    assert a["data_source"] == "SIMULATED" and a["underlying"] == "BANKNIFTY"
    bt = client.post("/options/backtest", json={"underlying": "NIFTY", "template": "dte45_short_strangle",
                                                "start": "2024-01-01"}).json()
    assert bt["stats"]["data_source"] == "SIMULATED"
    assert client.post("/options/backtest", json={"strategy": "covered_call"}).status_code == 400
    assert client.post("/options/backtest", json={"template": "nine_twenty_short_straddle"}).status_code == 400
    assert client.post("/options/backtest", json={"strategy": "long_call", "config": {"magic": 1}}).status_code == 400


def test_portfolio_and_validation_endpoints(client):
    p = client.post("/portfolio/analytics", json={"instruments": ["TCS.NS", "ITC.NS"], "vol_target": 0.1})
    assert p.status_code == 200 and "concentration" in p.json()
    v = client.post("/research/validation", json={"instrument": "^NSEI", "strategy": "momentum",
                                                  "param_grid": {"lookback": [63, 126]}, "monte_carlo_paths": 50})
    assert v.status_code == 200 and "chosen_params" in v.json()["split"]


def test_new_agent_tools():
    assert {"describe_strategy", "backtest_rule_strategy"} <= set(TOOLS)
    d = run_tool("describe_strategy", {"key": "collar"})
    assert d.status == "ok" and d.output["status"] == "Payoff simulation available"
    assert run_tool("describe_strategy", {}).status == "error"
    b = run_tool("backtest_rule_strategy", {"instrument": "^NSEI", "strategy": "donchian_breakout",
                                            "start": "2022-01-01"})
    assert b.status == "ok" and len(b.output["trades"]) <= 15
    assert run_tool("backtest_rule_strategy", {"instrument": "^NSEI", "strategy": "martingale"}).status == "error"
