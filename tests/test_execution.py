"""Execution models: signal-close (default) vs next-bar-open; timing, costs and missing opens."""

import numpy as np
import pandas as pd
import pytest

from qtap.backtest.engine import run_backtest


@pytest.fixture
def bars():
    idx = pd.bdate_range("2024-01-01", periods=6)
    close = pd.DataFrame({"A": [100, 102, 101, 105, 104, 110.0]}, idx)
    opn = pd.DataFrame({"A": [99, 101, 103, 104, 106, 108.0]}, idx)
    weights = pd.DataFrame({"A": [1, 1, 1, 0, 0, 0.0]}, idx)   # long from close d0, flat from close d3
    return close, opn, weights


def test_default_is_signal_close_and_unchanged(bars):
    close, opn, w = bars
    a = run_backtest(w, close, commission_bps=0, slippage_bps=0)
    b = run_backtest(w, close, commission_bps=0, slippage_bps=0, execution="signal_close")
    pd.testing.assert_series_equal(a.returns, b.returns)
    # filled at the close of d0 (100): earns d1..d3 close-to-close
    assert list(a.returns.round(6)) == [round(102 / 100 - 1, 6), round(101 / 102 - 1, 6), round(105 / 101 - 1, 6),
                                        0.0, 0.0]          # flat after the exit at the close of d3
    assert a.meta["execution"] == "signal_close"


def test_next_open_fills_at_the_next_open(bars):
    close, opn, w = bars
    r = run_backtest(w, close, commission_bps=0, slippage_bps=0, execution="next_open", open_prices=opn)
    expected = [102 / 101 - 1,      # entry decided close d0, filled open d1 (101), held to close d1
                101 / 102 - 1,      # full day held
                105 / 101 - 1,      # full day held (exit decided at this close)
                106 / 105 - 1,      # exit filled at open d4: only the overnight move counts
                0.0]
    assert np.allclose(r.returns.values, expected)
    assert r.meta == {"execution": "next_open", "deferred_fills": 0}


def test_next_open_requires_open_prices_and_valid_model(bars):
    close, _, w = bars
    with pytest.raises(ValueError, match="open prices"):
        run_backtest(w, close, execution="next_open")
    with pytest.raises(ValueError, match="execution must be"):
        run_backtest(w, close, execution="vwap")


def test_missing_open_defers_the_fill_instead_of_inventing_a_price(bars):
    close, opn, w = bars
    gap = opn.copy()
    gap.iloc[1, 0] = np.nan                     # no open on the intended fill day
    r = run_backtest(w, close, commission_bps=0, slippage_bps=0, execution="next_open", open_prices=gap)
    assert r.meta["deferred_fills"] == 1
    first_held = r.weights["A"].gt(0).idxmax()
    assert first_held == close.index[2]         # filled one bar later, at a real open
    assert r.returns.loc[close.index[2]] == pytest.approx(101 / 103 - 1)


def test_costs_charged_once_per_fill(bars):
    close, opn, w = bars
    free = run_backtest(w, close, commission_bps=0, slippage_bps=0, execution="next_open", open_prices=opn)
    paid = run_backtest(w, close, commission_bps=10, slippage_bps=0, execution="next_open", open_prices=opn)
    assert (free.returns - paid.returns).sum() == pytest.approx(paid.costs.sum())
    assert paid.turnover.gt(0).sum() == 2        # one entry, one exit
    assert paid.costs.sum() == pytest.approx(10 / 1e4 * paid.turnover.sum())


def test_no_lookahead_under_both_models():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2023-01-01", periods=200)
    close = pd.DataFrame({"A": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 200)))}, idx)
    opn = close * (1 + rng.normal(0, 0.003, (200, 1)))
    w = np.sign(close.pct_change().rolling(5).mean()).fillna(0)
    cut = idx[120]
    close2, opn2 = close.copy(), opn.copy()
    close2.loc[cut:] *= 1.5
    opn2.loc[cut:] *= 0.5
    w2 = np.sign(close2.pct_change().rolling(5).mean()).fillna(0)
    for kw in ({}, {"execution": "next_open"}):
        a = run_backtest(w, close, open_prices=opn, **kw).returns
        b = run_backtest(w2, close2, open_prices=opn2, **kw).returns
        pd.testing.assert_series_equal(a.loc[:cut].iloc[:-1], b.loc[:cut].iloc[:-1])


def test_service_reports_execution_model():
    from qtap import services
    cfg = {"kind": "crossover", "fast_type": "ema", "fast_period": 9, "slow_type": "ema", "slow_period": 21}
    a = services.run_ma_backtest("^NSEI", cfg, start="2022-01-01")
    b = services.run_ma_backtest("^NSEI", cfg, start="2022-01-01", execution="next_open")
    assert a["execution_model"] == "signal_close" and "filled at that close" in a["execution"]
    assert b["execution_model"] == "next_open" and "open of bar t+1" in b["execution"]
    assert a["metrics"]["n_trades"] == b["metrics"]["n_trades"]       # same signals, different fills
    assert a["metrics"]["Total Return"] != b["metrics"]["Total Return"]
