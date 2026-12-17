"""Known-answer tests for market analytics, statistical research and the
strategy research layer (v3 additions)."""

import numpy as np
import pandas as pd
import pytest

from qtap.analytics import market
from qtap.backtest import research as bt
from qtap.research import statistics as st


@pytest.fixture
def ohlcv():
    rng = np.random.default_rng(42)
    n = 900
    idx = pd.bdate_range("2019-01-01", periods=n)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n))), idx, name="TEST")
    vol = pd.Series(rng.integers(1_000, 2_000, n).astype(float), idx)
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": vol})


# ------------------------------------------------------------------ market analytics
def test_log_returns_sum_to_total_log_growth(ohlcv):
    c = ohlcv["Close"]
    assert market.log_returns(c).sum() == pytest.approx(np.log(c.iloc[-1] / c.iloc[0]))


def test_rolling_volatility_of_constant_returns_is_zero():
    r = pd.Series([0.01] * 50)
    assert market.rolling_volatility(r, 21).dropna().abs().max() == pytest.approx(0, abs=1e-12)


def test_unusual_moves_flags_injected_shock_only(ohlcv):
    data = ohlcv.copy()
    shock_day = data.index[500]
    data.loc[shock_day:, ["Open", "High", "Low", "Close"]] *= 1.15  # +15% one-day jump
    flagged = market.unusual_moves(data, volume_ratio=np.inf)
    assert shock_day in flagged.index
    assert len(flagged) < 15  # a normal random walk should produce few 3-sigma days


def test_unusual_moves_uses_only_past_window(ohlcv):
    """Changing a *future* bar must not change whether an earlier bar is flagged."""
    base = market.unusual_moves(ohlcv)
    altered = ohlcv.copy()
    altered.iloc[-1, altered.columns.get_loc("Close")] *= 3
    after = market.unusual_moves(altered)
    assert base.index[base.index < ohlcv.index[-1]].equals(after.index[after.index < ohlcv.index[-1]])


def test_market_overview_fields(ohlcv):
    ov = market.market_overview(ohlcv, "TEST")
    assert ov["last_close"] == pytest.approx(ohlcv["Close"].iloc[-1])
    assert ov["low_52w"] <= ov["last_close"] <= ov["high_52w"]
    assert ov["trend_label"] in {"BULLISH", "BEARISH", "NEUTRAL"}
    assert ov["volatility_regime"] in {"ELEVATED", "SUBDUED", "NORMAL"}


# ------------------------------------------------------------------ statistics
def _random_walk(n=1500, seed=1):
    return pd.Series(np.cumsum(np.random.default_rng(seed).normal(0, 1, n)))


def _white_noise(n=1500, seed=2):
    return pd.Series(np.random.default_rng(seed).normal(0, 1, n))


def test_adf_and_kpss_on_random_walk():
    rep = st.stationarity_report(_random_walk())
    assert not rep["adf"]["reject_null"]
    assert rep["kpss"]["reject_null"]
    assert rep["verdict"] == "NON-STATIONARY"


def test_adf_and_kpss_on_white_noise():
    rep = st.stationarity_report(_white_noise())
    assert rep["adf"]["reject_null"]
    assert not rep["kpss"]["reject_null"]
    assert rep["verdict"] == "STATIONARY"


def test_regression_recovers_slope():
    rng = np.random.default_rng(3)
    x = pd.Series(rng.normal(0, 1, 800), name="x")
    y = 0.5 + 2.0 * x + rng.normal(0, 0.5, 800)
    res = st.linear_regression(y, x)
    assert res["coefficients"]["x"]["coef"] == pytest.approx(2.0, abs=0.08)
    assert res["coefficients"]["const"]["coef"] == pytest.approx(0.5, abs=0.08)
    assert res["coefficients"]["x"]["significant"]
    assert res["r_squared"] > 0.9


def test_cointegration_detected_and_rejected():
    rng = np.random.default_rng(5)
    n = 800
    common = np.cumsum(rng.normal(0, 0.01, n))
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.8 * noise[t - 1] + rng.normal(0, 0.01)
    a = pd.Series(np.exp(4 + common + noise))
    b = pd.Series(np.exp(4 + common))
    c = pd.Series(np.exp(4 + np.cumsum(rng.normal(0, 0.01, n))))
    assert st.cointegration_test(a, b)["reject_null"]
    assert st.cointegration_test(a, b)["half_life_days"] == pytest.approx(np.log(2) / -np.log(0.8), rel=0.5)
    assert not st.cointegration_test(a, c)["reject_null"]


def test_mean_return_test_detects_strong_drift_only():
    rng = np.random.default_rng(7)
    assert st.mean_return_test(pd.Series(rng.normal(0.01, 0.01, 500)))["reject_null"]
    assert not st.mean_return_test(pd.Series(rng.normal(0.0, 0.01, 500)))["reject_null"]


def test_compare_returns_paired():
    rng = np.random.default_rng(8)
    a = pd.Series(rng.normal(0, 0.01, 600))
    assert st.compare_returns(a + 0.005 + rng.normal(0, 0.01, 600), a)["reject_null"]
    assert not st.compare_returns(a, a + rng.normal(0, 0.001, 600))["reject_null"]


def test_return_distribution_detects_fat_tails():
    rng = np.random.default_rng(9)
    fat = pd.Series(rng.standard_t(3, 3000) * 0.01)
    normal = pd.Series(rng.normal(0, 0.01, 3000))
    assert st.return_distribution(fat)["jarque_bera"]["reject_normality"]
    assert st.return_distribution(fat)["excess_kurtosis"] > 1
    assert not st.return_distribution(normal)["jarque_bera"]["reject_normality"]


def test_correlation_analysis_ranks_pairs():
    rng = np.random.default_rng(10)
    base = rng.normal(0, 0.01, 500)
    df = pd.DataFrame({"A": base, "B": base + rng.normal(0, 0.002, 500), "C": rng.normal(0, 0.01, 500)})
    res = st.correlation_analysis(df)
    top = res["most_correlated"][0]
    assert {top["a"], top["b"]} == {"A", "B"}
    assert np.allclose(np.diag(res["correlation"]), 1)


def test_statistics_reject_short_input():
    with pytest.raises(ValueError):
        st.adf_test(pd.Series([1.0, 2.0, 3.0]))


# ------------------------------------------------------------------ strategy research
def test_vol_target_sizing_caps_leverage(ohlcv):
    signal = pd.Series(1.0, ohlcv.index)
    w = bt.size_positions(signal, ohlcv["Close"], "vol_target", target_vol=10.0, max_leverage=1.5)
    assert w.max() <= 1.5 + 1e-12
    w2 = bt.size_positions(signal, ohlcv["Close"], "fixed_fraction", fraction=0.4)
    assert w2.max() == pytest.approx(0.4)


def test_vol_target_scales_inverse_to_volatility():
    idx = pd.bdate_range("2020-01-01", periods=200)
    rng = np.random.default_rng(11)
    calm = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.005, 200))), idx)
    wild = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 200))), idx)
    sig = pd.Series(1.0, idx)
    assert (bt.size_positions(sig, calm, "vol_target", max_leverage=10).iloc[-1]
            > bt.size_positions(sig, wild, "vol_target", max_leverage=10).iloc[-1])


def test_unknown_params_rejected(ohlcv):
    with pytest.raises(ValueError, match="does not accept"):
        bt.run_strategy(ohlcv["Close"], "ma_crossover", {"window": 5})
    with pytest.raises(ValueError, match="unknown strategy"):
        bt.run_strategy(ohlcv["Close"], "magic", {})


def test_trade_log_consistent_with_returns(ohlcv):
    run = bt.run_strategy(ohlcv["Close"], "rsi_reversion", commission_bps=0, slippage_bps=0)
    trades = run.trades
    assert not trades.empty
    held = run.result.weights.iloc[:, 0]
    assert trades["bars_held"].sum() == int((held.abs() > 1e-9).sum())
    # compounding all trade returns = compounding all in-market daily returns
    in_mkt = run.result.returns[held.abs() > 1e-9]
    assert (1 + trades["return"]).prod() == pytest.approx((1 + in_mkt).prod())


def test_strategy_executes_with_one_bar_lag(ohlcv):
    close = ohlcv["Close"]
    run = bt.run_strategy(close, "ma_crossover", {"fast": 5, "slow": 20})
    signal = bt.STRATEGIES["ma_crossover"](close, 5, 20)
    held = run.result.weights.iloc[:, 0]
    first_signal = signal[signal > 0].index[0]
    next_bar = close.index[close.index.get_loc(first_signal) + 1]
    # the first day a position is held is the bar *after* the signal bar
    assert held[held > 0].index[0] == next_bar


def test_compare_strategies_includes_buy_and_hold(ohlcv):
    specs = [{"strategy": "ma_crossover", "params": {"fast": 10, "slow": 50}},
             {"strategy": "rsi_reversion"}]
    table = bt.compare_strategies(ohlcv["Close"], specs)
    assert list(table.columns) == ["ma_crossover", "rsi_reversion", "buy_and_hold"]
    assert "Sharpe" in table.index and "n_trades" in table.index


def test_train_test_selects_on_train_window_only(ohlcv, monkeypatch):
    """Selection must be invariant to anything that happens after the split."""
    close = ohlcv["Close"]
    grid = {"fast": [5, 10, 20], "slow": [50, 100]}
    a = bt.train_test_validation(close, "ma_crossover", grid, 0.6)
    tampered = close.copy()
    split = tampered.index[int(len(tampered) * 0.6)]
    tampered.loc[split:] = tampered.loc[split:].iloc[::-1].values  # scramble the test period
    b = bt.train_test_validation(tampered, "ma_crossover", grid, 0.6)
    assert a["chosen_params"] == b["chosen_params"]
    assert a["split_date"] == b["split_date"]
    assert 1 <= a["test_rank"] <= a["n_candidates"]
