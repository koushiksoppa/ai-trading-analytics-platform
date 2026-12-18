"""REST API integration tests (FastAPI TestClient, temp SQLite, no LLM)."""

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from qtap.api.main import app
from qtap.settings import get_settings


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_health_reports_no_llm_and_no_execution(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["llm_configured"] is False
    assert body["order_execution"] == "disabled"


def test_instruments_and_strategies(client):
    inst = client.get("/instruments").json()
    assert "RELIANCE.NS" in inst["snapshot"]["tickers"]
    assert set(client.get("/strategies").json()) == {"ma_crossover", "ma_cross", "price_ma", "tsmom", "rsi_reversion",
                                                    "bollinger_reversion"}


def test_market_endpoints(client):
    ov = client.get("/market/HDFCBANK.NS/overview").json()
    assert ov["ticker"] == "HDFCBANK.NS"
    hist = client.get("/market/HDFCBANK.NS/history", params={"limit": 50}).json()
    assert hist["rows"] == 50 and {"Date", "Close", "RSI", "MACD"} <= set(hist["data"][0])
    assert client.get("/market/%5ENSEI/overview").status_code == 200   # URL-encoded ^NSEI
    assert client.get("/market/NOPE.NS/overview").status_code == 400


def test_risk_endpoint_with_and_without_benchmark(client):
    with_b = client.get("/risk/ITC.NS", params={"start": "2020-01-01"}).json()
    assert with_b["metrics"]["Beta"] is not None and with_b["window_start"] >= "2020-01-01"
    without = client.get("/risk/ITC.NS", params={"benchmark": ""}).json()
    assert "Beta" not in without["metrics"]


def test_analysis_endpoint_uses_tool_validation(client):
    ok = client.post("/analysis/stationarity_test", json={"instrument": "TCS.NS", "series": "log_returns"})
    assert ok.status_code == 200 and ok.json()["verdict"] == "STATIONARY"
    bad = client.post("/analysis/backtest_strategy", json={"instrument": "TCS.NS", "strategy": "ma_crossover",
                                                           "commission_bps": 500})
    assert bad.status_code == 422
    assert client.post("/analysis/place_order", json={}).status_code == 422  # not an allowed tool name


def test_backtest_endpoint(client):
    r = client.post("/analysis/backtest_strategy", json={"instrument": "SBIN.NS", "strategy": "tsmom",
                                                         "params": {"lookback": 63}, "sizing": "vol_target"})
    body = r.json()
    assert r.status_code == 200 and body["params"]["lookback"] == 63 and body["sizing"]["method"] == "vol_target"


def test_consequential_tool_returns_202_and_approval_flow(client):
    r = client.post("/analysis/save_research_report", json={"title": "API test", "content_markdown": "# Report\n\nsome research content"})
    assert r.status_code == 202
    approval_id = r.json()["approval"]["id"]
    assert any(a["id"] == approval_id for a in client.get("/approvals", params={"status": "pending"}).json())
    rejected = client.post(f"/approvals/{approval_id}/decision", json={"approve": False}).json()
    assert rejected["status"] == "rejected"
    assert client.post(f"/approvals/{approval_id}/decision", json={"approve": True}).status_code == 409
    assert client.post("/approvals/doesnotexist/decision", json={"approve": True}).status_code == 404


def test_dataset_upload_then_analyse(client, ohlcv_csv):
    r = client.post("/datasets", files={"file": ("prices.csv", ohlcv_csv(300, seed=9), "text/csv")},
                    data={"name": "Uploaded"})
    assert r.status_code == 201
    instrument = r.json()["instrument"]
    ov = client.get(f"/market/{instrument}/overview")
    assert ov.status_code == 200
    bad = client.post("/datasets", files={"file": ("bad.csv", "date,close\n2024-01-01,5\n", "text/csv")})
    assert bad.status_code == 400 and "at least" in bad.json()["detail"]


def test_workflow_and_runs(client):
    r = client.post("/research/workflow", json={"instrument": "NTPC.NS"})
    assert r.status_code == 200
    run_id = r.json()["run_id"]
    assert "outputs" not in r.json() and r.json()["report_markdown"].startswith("# Research report: NTPC.NS")
    assert any(x["id"] == run_id for x in client.get("/runs").json())
    assert client.get(f"/runs/{run_id}").json()["status"] == "completed"
    assert client.get("/runs/missing").status_code == 404
    assert client.post("/research/workflow", json={"instrument": "NOPE.NS"}).status_code == 400


def test_assistant_unconfigured_returns_503(client):
    r = client.post("/assistant/ask", json={"question": "What is the Sharpe of TCS?"})
    assert r.status_code == 503 and "OPENAI_API_KEY" in r.json()["detail"]


def test_knowledge_search_and_upload(client):
    hits = client.post("/knowledge/search", json={"query": "maximum drawdown definition"}).json()["results"]
    assert hits and hits[0]["source"].endswith(".md")
    up = client.post("/knowledge/documents",
                     files={"file": ("note.md", "# Zanzibar liquidity memo\n\nZanzibar spreads widen at the open.",
                                     "text/markdown")})
    assert up.status_code == 201
    hits = client.post("/knowledge/search", json={"query": "Zanzibar spreads"}).json()["results"]
    assert "Zanzibar" in hits[0]["text"]
    assert client.post("/knowledge/documents", files={"file": ("x.exe", b"MZ", "application/octet-stream")}).status_code == 400


def test_api_token_enforced_when_configured(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "api_token", SecretStr("s3cret"))
    assert client.get("/instruments").status_code == 401
    assert client.get("/instruments", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/instruments", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200
