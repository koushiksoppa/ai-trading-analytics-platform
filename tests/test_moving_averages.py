"""Configurable SMA/EMA moving-average strategies: calculations, crossovers, timing, backtests, dashboard."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtap import services
from qtap.backtest.research import run_strategy
from qtap.backtest.strategies import (STRATEGIES, crossover_events, ma_cross, ma_crossover, price_ma,
                                      validate_ma_periods)
from qtap.indicators.technical import ema, moving_average, sma


@pytest.fixture
def close():
    rng = np.random.default_rng(21)
    idx = pd.bdate_range("2018-01-01", periods=700)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.013, 700))), idx, name="TEST")


# ------------------------------------------------------------------ calculations
def test_sma_is_arithmetic_mean(close):
    assert moving_average(close, 14, "sma").iloc[30] == pytest.approx(close.iloc[17:31].mean())
    assert moving_average(close, 14, "sma").iloc[:13].isna().all()


def test_ema_matches_recursive_definition(close):
    n = 9
    alpha = 2 / (n + 1)
    manual = [close.iloc[0]]
    for x in close.iloc[1:40]:
        manual.append(alpha * x + (1 - alpha) * manual[-1])
    out = moving_average(close, n, "EMA")
    assert out.iloc[:n - 1].isna().all()                       # NaN until the period has elapsed
    assert np.allclose(out.iloc[n - 1:40], manual[n - 1:40])


def test_moving_average_rejects_invalid_type_and_periods(close):
    for bad in (0, -5, 2.5, True, "x"):
        with pytest.raises((ValueError, TypeError)):
            moving_average(close, bad)
    with pytest.raises(ValueError, match="SMA|sma"):
        moving_average(close, 10, "wma")
    assert moving_average(close, 10.0).equals(sma(close, 10))  # 10.0 is an integer value


def test_period_validation_messages():
    assert validate_ma_periods(13, 26) == (13, 26)
    with pytest.raises(ValueError, match="must be smaller"):
        validate_ma_periods(26, 14)
    with pytest.raises(ValueError, match="must be smaller"):
        validate_ma_periods(20, 20)
    with pytest.raises(ValueError, match="positive integer"):
        validate_ma_periods(0, 26)


# ------------------------------------------------------------------ crossover detection
def test_crossover_events_use_previous_and_current_bar_only():
    idx = pd.RangeIndex(8)
    fast = pd.Series([np.nan, 1, 2, 3, 3, 2, 1, 2], idx)
    slow = pd.Series([np.nan, 2, 2, 2, 3, 3, 3, 1], idx)
    # diff:              nan -1  0  1  0 -1 -2  1
    ev = crossover_events(fast, slow)
    assert list(ev) == [0, 0, 0, 1, 0, -1, 0, 1]   # equal then above (t=3) is a cross; above->equal->below (t=5) too


def test_ma_cross_flat_until_first_cross_and_long_only_exits(close):
    pos = ma_cross(close, 14, 26)
    events = crossover_events(sma(close, 14), sma(close, 26))
    first = events[events != 0].index[0]
    assert (pos.loc[:first].iloc[:-1] == 0).all()
    assert set(pos.unique()) <= {0.0, 1.0}
    ls = ma_cross(close, 14, 26, long_only=False)
    assert set(ls.unique()) <= {-1.0, 0.0, 1.0} and (ls == -1).any()
    # after a SELL event the long-only position is flat, after BUY it is long
    for d, e in events[events != 0].items():
        assert pos[d] == (1.0 if e > 0 else 0.0)


def test_mixed_sma_ema_combinations_match_manual_computation(close):
    for ft, st_ in (("sma", "ema"), ("ema", "sma"), ("ema", "ema"), ("sma", "sma")):
        f = sma(close, 13) if ft == "sma" else ema(close, 13)
        s = sma(close, 26) if st_ == "sma" else ema(close, 26)
        ev = crossover_events(f, s)
        expected = ev.replace(0, np.nan).replace(-1, 0.0).ffill().fillna(0.0)
        pd.testing.assert_series_equal(ma_cross(close, 13, 26, ft, st_), expected, check_names=False)


def test_different_periods_and_types_give_different_signals(close):
    a, b = ma_cross(close, 14, 26), ma_cross(close, 13, 26)
    c = ma_cross(close, 14, 26, "ema", "ema")
    assert not a.equals(b) and not a.equals(c)


def test_signals_never_use_future_prices(close):
    base = ma_cross(close, 9, 21, "ema", "sma")
    cut = close.index[400]
    tampered = close.copy()
    tampered.loc[cut:] *= np.linspace(0.5, 2.0, len(tampered.loc[cut:]))
    after = ma_cross(tampered, 9, 21, "ema", "sma")
    pd.testing.assert_series_equal(base.loc[:cut].iloc[:-1], after.loc[:cut].iloc[:-1])


def test_existing_sma_crossover_is_unchanged_and_agrees_after_first_cross(close):
    # the original state-based strategy: long whenever fast SMA > slow SMA once both exist
    f, s = sma(close, 20), sma(close, 100)
    expected = pd.Series(np.where(f > s, 1.0, 0.0), close.index).where(s.notna(), 0.0)
    pd.testing.assert_series_equal(ma_crossover(close, 20, 100), expected)
    # the event-based version only differs before the first actual crossover
    ev = crossover_events(f, s)
    first = ev[ev != 0].index[0]
    pd.testing.assert_series_equal(ma_cross(close, 20, 100).loc[first:], ma_crossover(close, 20, 100).loc[first:])
    assert "ma_crossover" in STRATEGIES and "ma_cross" in STRATEGIES


def test_single_ma_rule(close):
    pos = price_ma(close, 50, "ema")
    m = ema(close, 50)
    valid = m.notna()
    assert (pos[valid] == (close[valid] > m[valid]).astype(float)).all()
    assert (pos[~valid] == 0).all()
    assert set(price_ma(close, 50, long_only=False)[valid].unique()) == {-1.0, 1.0}


# ------------------------------------------------------------------ backtesting
def test_position_is_held_from_the_bar_after_the_signal(close):
    run = run_strategy(close, "ma_cross", {"fast": 9, "slow": 21, "fast_type": "ema", "slow_type": "ema"},
                       commission_bps=0, slippage_bps=0)
    held = run.result.weights.iloc[:, 0].reindex(close.index).fillna(0.0)
    pd.testing.assert_series_equal(held.iloc[1:], run.signal.shift(1).iloc[1:], check_names=False)
    # zero-cost strategy return = asset return on held bars, 0 otherwise
    rets = close.pct_change().loc[run.result.returns.index]
    assert np.allclose(run.result.returns, rets * held.loc[run.result.returns.index])


def test_service_backtest_metrics_are_consistent():
    r = services.run_ma_backtest("TCS.NS", {"kind": "crossover", "fast_type": "sma", "fast_period": 14,
                                            "slow_type": "sma", "slow_period": 26}, start="2019-01-01",
                                 initial_capital=500_000)
    m = r["metrics"]
    assert r["series"]["equity"]["values"][-1] == pytest.approx(500_000 * (1 + m["Total Return"]))
    assert r["final_equity"] == pytest.approx(500_000 * (1 + m["Total Return"]))
    assert m["n_trades"] > 0 and 0 <= m["win_rate"] <= 1
    assert {"CAGR", "Sharpe", "Max Drawdown"} <= set(m) and r["benchmark"]["metrics"]["Total Return"] is not None
    assert r["signals"][0]["action"] == "BUY" and len(r["series"]["moving_averages"]) == 2
    assert r["costs_bps_per_unit_turnover"] == 8.0


def test_costs_are_applied(close):
    free = run_strategy(close, "ma_cross", {"fast": 5, "slow": 20}, commission_bps=0, slippage_bps=0)
    paid = run_strategy(close, "ma_cross", {"fast": 5, "slow": 20}, commission_bps=3, slippage_bps=5)
    assert paid.result.returns.sum() < free.result.returns.sum()


def test_weekly_timeframe_and_price_source():
    daily = services.load_bars("ITC.NS", "daily", "2023-01-01", "2023-12-31")
    weekly = services.load_bars("ITC.NS", "weekly", "2023-01-01", "2023-12-31")
    wk = weekly.index[10]
    in_week = daily.loc[wk - pd.Timedelta(days=6):wk]
    assert weekly.loc[wk, "Close"] == in_week["Close"].iloc[-1]       # last close of that week only
    assert weekly.loc[wk, "High"] == in_week["High"].max()
    hlc3 = services.price_series(daily, "hlc3")
    assert hlc3.iloc[5] == pytest.approx(daily[["High", "Low", "Close"]].iloc[5].mean())
    r = services.run_ma_backtest("ITC.NS", {"kind": "crossover", "fast_type": "ema", "fast_period": 13,
                                            "slow_type": "sma", "slow_period": 26}, timeframe="weekly",
                                 price_source="hlc3")
    assert r["timeframe"] == "weekly" and r["label"] == "EMA 13 / SMA 26"
    with pytest.raises(services.ServiceError, match="timeframe"):
        services.load_bars("ITC.NS", "hourly")


@pytest.mark.parametrize("cfg, msg", [
    ({"fast_period": 26, "slow_period": 14}, "must be smaller"),
    ({"fast_period": 0, "slow_period": 14}, "positive integer"),
    ({"fast_period": 14.5, "slow_period": 26}, "positive integer"),
    ({"fast_type": "wma", "fast_period": 5, "slow_period": 10}, "SMA or EMA"),
    ({"kind": "single", "period": -3}, "positive integer"),
])
def test_service_rejects_invalid_configurations(cfg, msg):
    with pytest.raises(services.ServiceError, match=msg):
        services.run_ma_backtest("TCS.NS", {"kind": "crossover", **cfg})


def test_comparison_uses_identical_window_capital_and_costs():
    configs = [{"fast_type": "sma", "fast_period": 14, "slow_type": "sma", "slow_period": 26},
               {"fast_type": "sma", "fast_period": 13, "slow_type": "sma", "slow_period": 26},
               {"fast_type": "ema", "fast_period": 9, "slow_type": "ema", "slow_period": 21},
               {"fast_type": "ema", "fast_period": 12, "slow_type": "ema", "slow_period": 26}]
    c = services.run_ma_comparison("RELIANCE.NS", configs, start="2020-01-01", initial_capital=250_000)
    curves = c["series"]
    starts = {v["dates"][0] for v in curves.values()}
    lengths = {len(v["dates"]) for v in curves.values()}
    assert len(starts) == 1 and len(lengths) == 1                 # identical period for every configuration
    for label, curve in curves.items():                           # same initial capital for every curve
        assert curve["values"][-1] == pytest.approx(250_000 * (1 + c["metrics"][label]["Total Return"]))
    assert set(c["metrics"]) == {"SMA 14 / SMA 26", "SMA 13 / SMA 26", "EMA 9 / EMA 21", "EMA 12 / EMA 26",
                                 "Buy & hold RELIANCE.NS"}
    assert c["metrics"]["SMA 14 / SMA 26"] != c["metrics"]["SMA 13 / SMA 26"]
    with pytest.raises(services.ServiceError, match="duplicate"):
        services.run_ma_comparison("RELIANCE.NS", [configs[0], configs[0]])


def test_agent_tool_accepts_ma_type_parameters():
    from qtap.ai.tools import run_tool
    ok = run_tool("backtest_strategy", {"instrument": "TCS.NS", "strategy": "ma_cross",
                                        "params": {"fast": 12, "slow": 26, "fast_type": "ema", "slow_type": "sma"}})
    assert ok.status == "ok" and ok.output["params"]["fast_type"] == "ema"
    bad = run_tool("backtest_strategy", {"instrument": "TCS.NS", "strategy": "ma_cross",
                                         "params": {"fast": 26, "slow": 12}})
    assert bad.status == "error" and "smaller" in bad.error


# ------------------------------------------------------------------ dashboard
APP = Path(__file__).resolve().parents[1] / "src" / "qtap" / "dashboard" / "app.py"


def _strategy_lab():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=240)
    at.run()
    at.sidebar.radio[0].set_value("Equity Strategy Lab").run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_dashboard_ma_panel_default_and_validation():
    at = _strategy_lab()
    labels = {m.label for m in at.metric}
    assert {"Total return", "CAGR", "Sharpe", "Max drawdown", "Win rate", "Trades"} <= labels
    assert any(s.value.startswith("SMA 14 / SMA 26") for s in at.subheader)
    at.number_input(key="ma_fast_period").set_value(30).run()      # fast >= slow
    assert any("must be smaller than the slow period" in e.value for e in at.error)
    at.number_input(key="ma_fast_period").set_value(13).run()
    at.selectbox(key="ma_fast_type").set_value("ema").run()
    assert not at.exception and any(s.value.startswith("EMA 13 / SMA 26") for s in at.subheader)


def test_dashboard_single_ma_and_comparison():
    at = _strategy_lab()
    at.radio(key="ma_kind").set_value("Single moving average").run()
    assert not at.exception and any(s.value.startswith("Price vs SMA 50") for s in at.subheader)
    next(b for b in at.button if b.label == "Compare configurations").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert any("Common window" in c.value for c in at.caption)


def test_var_labels_follow_the_bar_length():
    from qtap.analytics.risk import performance_summary
    r = pd.Series(np.random.default_rng(4).normal(0, 0.02, 200))
    assert {"VaR 95% (1d)", "CVaR 95% (1d)"} <= set(performance_summary(r).index)            # daily keys unchanged
    assert {"VaR 95% (1w)", "CVaR 95% (1w)"} <= set(performance_summary(r, periods=52).index)
    assert {"VaR 95% (1m)", "CVaR 95% (1m)"} <= set(performance_summary(r, periods=12).index)
    assert "VaR 95% (1 bar)" in performance_summary(r, periods=100).index
    assert not any("(1d)" in k for k in performance_summary(r, periods=52).index)
    weekly = services.run_ma_backtest("ITC.NS", {"kind": "crossover", "fast_period": 5, "slow_period": 20},
                                      timeframe="weekly")
    monthly = services.run_ma_comparison("ITC.NS", [{"fast_period": 3, "slow_period": 10}], timeframe="monthly")
    assert "VaR 95% (1w)" in weekly["metrics"] and "VaR 95% (1w)" in weekly["benchmark"]["metrics"]
    assert all("VaR 95% (1m)" in m for m in monthly["metrics"].values())
    daily = services.run_ma_backtest("ITC.NS", {"kind": "crossover", "fast_period": 5, "slow_period": 20})
    assert "VaR 95% (1d)" in daily["metrics"]
