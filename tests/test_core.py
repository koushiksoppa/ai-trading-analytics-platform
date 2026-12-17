import numpy as np
import pandas as pd
import pytest

from qtap.analytics import risk
from qtap.backtest.engine import run_backtest, rebalance_dates
from qtap.indicators.technical import rsi, sma, macd, bollinger_bands
from qtap.portfolio.optimizers import (
    risk_parity, hierarchical_risk_parity, min_variance, risk_contributions, ledoit_wolf_cov,
)
from qtap.research.factor_eval import information_coefficient, long_short_weights
from qtap.research.pairs import half_life, find_pairs, pair_positions


@pytest.fixture
def prices():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2018-01-01", periods=800)
    rets = rng.normal(0.0004, 0.015, size=(800, 12))
    return pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), idx, [f"S{i}" for i in range(12)])


# ------------------------------------------------------------------ indicators
def test_sma_matches_manual(prices):
    s = prices["S0"]
    assert sma(s, 5).iloc[10] == pytest.approx(s.iloc[6:11].mean())


def test_rsi_bounds_and_extremes():
    up = pd.Series(np.arange(1, 60, dtype=float))
    assert rsi(up).dropna().eq(100).all()
    noisy = pd.Series(100 + np.random.default_rng(1).normal(0, 1, 300).cumsum())
    r = rsi(noisy).dropna()
    assert r.between(0, 100).all()


def test_macd_histogram_identity(prices):
    line, signal, hist = macd(prices["S1"])
    assert np.allclose(hist, line - signal)


def test_bollinger_ordering(prices):
    mid, up, lo = bollinger_bands(prices["S2"])
    valid = mid.notna()
    assert (up[valid] >= mid[valid]).all() and (mid[valid] >= lo[valid]).all()


# ------------------------------------------------------------------ risk
def test_max_drawdown_known_path():
    r = pd.Series([0.10, -0.50, 0.20])
    assert risk.max_drawdown(r) == pytest.approx(-0.5)


def test_annualized_return_constant():
    r = pd.Series([0.001] * 252)
    assert risk.annualized_return(r) == pytest.approx(1.001**252 - 1)


def test_var_cvar_ordering(prices):
    r = prices["S3"].pct_change().dropna()
    assert risk.conditional_var(r) >= risk.value_at_risk(r) > 0


def test_beta_of_scaled_series(prices):
    r = prices["S4"].pct_change().dropna()
    assert risk.beta(2 * r, r) == pytest.approx(2.0)


# ------------------------------------------------------------------ backtest
def test_backtest_lag_prevents_lookahead(prices):
    """A signal that uses the close of day t must not earn day t's return."""
    close = prices[["S0"]]
    same_day_sign = np.sign(close.pct_change()).fillna(0)
    cheat = run_backtest(same_day_sign, close, lag=0, commission_bps=0, slippage_bps=0)
    honest = run_backtest(same_day_sign, close, lag=1, commission_bps=0, slippage_bps=0)
    assert cheat.returns.mean() > 0.005
    assert abs(honest.returns.mean()) < 0.002


def test_buy_and_hold_matches_asset(prices):
    close = prices[["S5"]]
    w = pd.DataFrame(1.0, close.index, close.columns)
    res = run_backtest(w, close, lag=0, commission_bps=0, slippage_bps=0)
    assert np.allclose(res.returns.iloc[1:], close["S5"].pct_change().iloc[1:])


def test_costs_charged_on_turnover(prices):
    close = prices[["S6"]]
    w = pd.DataFrame(1.0, close.index, close.columns)
    res = run_backtest(w, close, commission_bps=10, slippage_bps=0)
    assert res.costs.sum() == pytest.approx(10 / 1e4)  # single entry trade


def test_rebalance_dates_weekly(prices):
    mask = rebalance_dates(prices.index, "W-FRI")
    assert mask.sum() == pytest.approx(len(prices) / 5, abs=2)


# ------------------------------------------------------------------ portfolio
def test_risk_parity_equalises_contributions(prices):
    rets = prices.pct_change().dropna()
    cov = ledoit_wolf_cov(rets)
    w = risk_parity(rets, cov)
    rc = risk_contributions(w, cov)
    assert w.sum() == pytest.approx(1.0)
    assert np.allclose(rc, 1 / len(rc), atol=1e-4)


def test_hrp_and_minvar_are_valid_weights(prices):
    rets = prices.pct_change().dropna()
    cov = ledoit_wolf_cov(rets)
    for w in (hierarchical_risk_parity(rets, cov), min_variance(rets, cov, max_weight=0.3)):
        assert w.sum() == pytest.approx(1.0)
        assert (w >= -1e-9).all()


# ------------------------------------------------------------------ research
def test_perfect_factor_has_ic_one(prices):
    fwd = prices.shift(-1) / prices - 1
    ic = information_coefficient(fwd, fwd)
    assert ic.mean() == pytest.approx(1.0)


def test_long_short_weights_dollar_neutral(prices):
    w = long_short_weights(prices.pct_change(20), 0.2).iloc[30:]
    assert np.allclose(w.sum(axis=1), 0)
    assert np.allclose(w.abs().sum(axis=1), 1)


def test_half_life_of_ou_process():
    rng = np.random.default_rng(3)
    phi = 0.9  # half-life = ln2 / -ln(0.9) ~ 6.6 bars
    x = np.zeros(5000)
    for t in range(1, len(x)):
        x[t] = phi * x[t - 1] + rng.normal()
    assert half_life(pd.Series(x)) == pytest.approx(np.log(2) / -np.log(phi), rel=0.15)


def test_find_pairs_detects_cointegration():
    rng = np.random.default_rng(5)
    n = 750
    common = np.cumsum(rng.normal(0, 0.01, n))
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.85 * noise[t - 1] + rng.normal(0, 0.01)
    close = pd.DataFrame({
        "A": np.exp(4 + common + noise),
        "B": np.exp(4 + common),
        "C": np.exp(4 + np.cumsum(rng.normal(0, 0.01, n))),
    }, index=pd.bdate_range("2020-01-01", periods=n))
    pairs = find_pairs(close, min_corr=0.0)
    assert ("A", "B") in set(zip(pairs["y"], pairs["x"]))


def test_pair_positions_state_machine():
    z = pd.Series([0, -2.5, -1.0, -0.2, 0.0, 2.5, 1.0, 0.3, 0, 5.0])
    pos = pair_positions(z, entry_z=2, exit_z=0.5, stop_z=4)
    assert list(pos) == [0, 1, 1, 0, 0, -1, -1, 0, 0, 0]


# ------------------------------------------------------------------ pipelines
def test_live_analyze_never_overwrites_committed_figures(tmp_path, monkeypatch):
    from qtap import pipelines
    from qtap.data.loader import load_ohlcv

    figures, live = tmp_path / "figures", tmp_path / "live"
    monkeypatch.setattr(pipelines, "FIGURES_DIR", figures)
    monkeypatch.setattr(pipelines, "LIVE_DIR", live)
    monkeypatch.setattr(pipelines, "download_stock_data", lambda t, p: load_ohlcv(t).iloc[-300:])

    pipelines.run_analyze("RELIANCE.NS", live=True)
    assert (live / "analyze_RELIANCE_NS.png").exists()
    assert not figures.exists()


def test_beta_alignment_emits_no_pandas_warning():
    import warnings

    # partially overlapping date sets trigger pandas' concat-sorting deprecation
    a = pd.Series([0.01, -0.02, 0.03, 0.01],
                  pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-05", "2024-01-08"]))
    b = pd.Series([0.02, -0.01, 0.01, 0.02],
                  pd.to_datetime(["2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isfinite(risk.beta(a, b))
