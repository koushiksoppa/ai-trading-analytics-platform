"""Comparison engine, research validation and portfolio analytics."""

import json

import numpy as np
import pandas as pd
import pytest

from qtap import services
from qtap.backtest.results import StandardResult, compute_metrics, monthly_returns
from qtap.compare import compare
from qtap.portfolio import analytics as PA
from qtap.research import validation as V


@pytest.fixture
def bars():
    rng = np.random.default_rng(17)
    n = 900
    idx = pd.bdate_range("2019-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.011, n)))
    opn = close * (1 + rng.normal(0, 0.002, n))
    return pd.DataFrame({"Open": opn, "High": np.maximum(opn, close) * 1.004, "Low": np.minimum(opn, close) * 0.996,
                         "Close": close, "Volume": 1e5}, idx)


def _result(name, rets, **kw):
    t = pd.DataFrame({"entry_date": rets.index[:3], "exit_date": rets.index[1:4], "return": [0.01, -0.02, 0.03]})
    return StandardResult(name, rets, t, kw.pop("instrument", "X"), kw.pop("data_source", "HISTORICAL"), **kw)


# ------------------------------------------------------------------ metrics & comparison
def test_metrics_profit_factor_and_monthly():
    rets = pd.Series([0.01, -0.02, 0.03, 0.0], pd.bdate_range("2024-01-30", periods=4))
    trades = pd.DataFrame({"exit_date": rets.index[:3], "return": [0.04, -0.02, 0.01]})
    m = compute_metrics(rets, trades)
    assert m["Profit Factor"] == pytest.approx(0.05 / 0.02) and m["Win Rate"] == pytest.approx(2 / 3)
    assert m["Trades"] == 3 and m["Total Return"] == pytest.approx(1.01 * 0.98 * 1.03 - 1)
    table = monthly_returns(rets)
    assert table.loc[2024, 1] == pytest.approx(1.01 * 0.98 - 1) and "Year" in table


def test_compare_aligns_window_and_discloses_differences():
    a = _result("A", pd.Series(0.001, pd.bdate_range("2020-01-01", periods=300)))
    b = _result("B", pd.Series(0.002, pd.bdate_range("2020-03-02", periods=300)), data_source="SIMULATED (BS)",
                execution="next_open", capital=500_000.0)
    c = compare([a, b])
    assert c["window"] == (pd.Timestamp("2020-03-02"), a.returns.index[-1])
    assert c["equity"]["A"].index[0] == c["equity"]["B"].index[0]
    assert c["equity"]["A"].iloc[0] == pytest.approx(a.capital * 1.001)        # rebased to the first capital
    text = " ".join(c["disclosures"])
    assert "Different data sources" in text and "SIMULATED" in text and "execution models" in text
    assert "initial capital" in text and "trimmed" in text
    with pytest.raises(ValueError, match="distinct names"):
        compare([a, a])
    with pytest.raises(ValueError, match="overlap"):
        compare([a, _result("C", pd.Series(0.001, pd.bdate_range("2030-01-01", periods=5)))])


def test_compare_payload_mixes_equity_options_and_pairs():
    c = services.compare_strategies_payload([
        {"kind": "equity", "instrument": "^NSEI", "strategy": "macd", "start": "2023-01-01", "name": "NIFTY MACD"},
        {"kind": "equity", "instrument": "^NSEBANK", "strategy": "macd", "start": "2023-01-01",
         "name": "BANKNIFTY MACD"},
        {"kind": "options", "underlying": "NIFTY", "template": "dte45_short_strangle", "start": "2023-01-01"},
    ])
    json.dumps(c)
    assert len(c["metrics"]) == 3 and set(c["equity"]) == set(c["metrics"])
    assert any("SIMULATED" in d for d in c["disclosures"])
    assert any("margin" in d for d in c["disclosures"])
    with pytest.raises(services.ServiceError, match="kind"):
        services.compare_strategies_payload([{"kind": "crypto"}])


# ------------------------------------------------------------------ validation
def test_three_way_split_never_looks_at_the_test_period(bars):
    grid = {"entry_n": [10, 20, 40], "exit_n": [5, 10]}
    a = V.three_way_split(bars, "donchian_breakout", {}, grid)
    tampered = bars.copy()
    t2 = a["split"]["validation_end"]
    tampered.loc[t2:, ["Open", "High", "Low", "Close"]] *= np.linspace(1, 3, len(tampered.loc[t2:]))[:, None]
    b = V.three_way_split(tampered, "donchian_breakout", {}, grid)
    assert a["chosen_params"] == b["chosen_params"]
    assert a["test_metrics"] != b["test_metrics"]
    assert 1 <= a["test_rank_among_all"] <= a["n_candidates"] == 6
    with pytest.raises(ValueError):
        V.three_way_split(bars, "macd", {}, grid, fractions=(0.5, 0.5, 0.1))


def test_walk_forward_records_only_out_of_sample(bars):
    wf = V.walk_forward_rules(bars, "momentum", {}, {"lookback": [20, 60]}, train_bars=300, test_bars=100)
    assert wf["returns"].index[0] >= bars.index[300]
    assert all(f["test_start"] > f["train_start"] for f in wf["folds"])


def test_cost_and_slippage_sensitivity_monotone(bars):
    costs = V.cost_sensitivity(bars, "macd", {})
    tr = costs.loc["Total Return"].to_numpy()
    assert all(tr[i] >= tr[i + 1] for i in range(len(tr) - 1))
    slip = V.slippage_sensitivity(bars, "macd", {})
    assert slip.loc["Total Return"].iloc[0] >= slip.loc["Total Return"].iloc[-1]


def test_parameter_stability_and_regimes(bars):
    stab = V.parameter_stability(bars, "rsi", {}, {"period": [7, 14, 21]})
    assert len(stab["table"]) == 3 and 0 <= stab["share_positive"] <= 1
    labels = V.regime_labels(bars["Close"])
    # expanding thresholds: changing a later price does not change earlier labels
    changed = bars["Close"].copy()
    changed.iloc[-50:] *= 2
    pd.testing.assert_frame_equal(labels.iloc[:-50], V.regime_labels(changed).iloc[:-50])
    reg = V.regime_analysis(bars["Close"].pct_change().dropna(), bars["Close"])
    assert {"trend: uptrend", "trend: downtrend"} & set(reg.index)


def test_bootstrap_and_monte_carlo_are_labelled_real_world(bars):
    rets = bars["Close"].pct_change().dropna()
    mc = V.monte_carlo_returns(rets, n_paths=200, seed=1)
    assert mc["measure"].startswith("real-world") and mc["cagr"]["p5"] <= mc["cagr"]["p50"] <= mc["cagr"]["p95"]
    boot = V.bootstrap_trades(pd.Series([0.02, -0.01, 0.03, -0.02, 0.01, 0.0]))
    assert 0 <= boot["prob_loss"] <= 1 and "not a forecast" in boot["measure"]
    with pytest.raises(ValueError):
        V.bootstrap_trades(pd.Series([0.01, 0.02]))


def test_risk_neutral_mc_matches_black_scholes():
    out = V.risk_neutral_mc_price("CALL", 100, 105, 0.5, 0.2, 0.05, seed=3)
    assert out["mc_price"] == pytest.approx(out["black_scholes"], abs=4 * out["std_error"])
    assert out["measure"].startswith("risk-neutral")


def test_validation_report_service():
    r = services.validation_report("^NSEI", "momentum", {}, {"lookback": [63, 126]}, start="2018-01-01",
                                   monte_carlo_paths=100)
    json.dumps(r)
    assert {"split", "stability", "cost_sensitivity", "walk_forward", "regimes", "monte_carlo"} <= set(r)
    assert "not a reliable prediction" in r["warning"]


# ------------------------------------------------------------------ portfolio
def test_kelly_vol_target_and_concentration():
    rng = np.random.default_rng(2)
    rets = pd.DataFrame(rng.normal(0.0005, 0.01, (500, 4)), columns=list("ABCD"))
    w = PA.fractional_kelly(rets, 0.25, max_weight=0.3, max_gross=1.0)
    assert (w >= 0).all() and w.max() <= 0.3 + 1e-12 and w.sum() <= 1 + 1e-12
    with pytest.raises(ValueError):
        PA.fractional_kelly(rets, 1.5)
    s = pd.Series(rng.normal(0, 0.02, 300), pd.bdate_range("2020-01-01", periods=300))
    vt = PA.vol_target_overlay(s, 0.10)
    assert vt.iloc[:63].eq(0).all()                                   # no estimate yet -> no position
    realised = vt.iloc[100:].std() * np.sqrt(252)
    assert realised == pytest.approx(0.10, rel=0.35)
    c = PA.concentration(pd.Series({"A": 0.5, "B": 0.5}))
    assert c["effective_n"] == pytest.approx(2) and c["hhi"] == pytest.approx(0.5)


def test_drawdown_episodes():
    rets = pd.Series([0.1, -0.2, 0.05, 0.2, -0.1, 0.0], pd.bdate_range("2024-01-01", periods=6))
    ep = PA.drawdown_episodes(rets)
    assert len(ep) == 2
    deepest = ep.iloc[0]
    assert deepest["depth"] == pytest.approx(-0.2) and pd.notna(deepest["recovery"])
    latest = ep.sort_values("peak").iloc[-1]
    assert latest["depth"] == pytest.approx(-0.1) and pd.isna(latest["recovery"])     # not yet recovered


def test_portfolio_analytics_service():
    p = services.portfolio_analytics(["TCS.NS", "ITC.NS", "HDFCBANK.NS"], "hrp", vol_target=0.12,
                                     kelly_fraction=0.25, start="2019-01-01")
    json.dumps(p)
    assert len(p["metrics"]) == 3 and abs(sum(p["latest_weights"].values()) - p["net_exposure"]) < 1e-9
    assert {"monthly", "quarterly", "weekly", "buy and hold (no rebalance)"} == set(p["rebalance_comparison"])
    assert "No figure is an exchange or broker margin requirement" in p["note"]
