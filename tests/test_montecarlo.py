"""Monte Carlo Simulation Lab: both resampling methods, reproducibility, validation and the service layer."""

import numpy as np
import pandas as pd
import pytest

from qtap import services
from qtap.research import montecarlo as mc
from qtap.research import validation as V


@pytest.fixture
def rets():
    idx = pd.bdate_range("2018-01-01", periods=600)
    return pd.Series(np.random.default_rng(3).normal(0.0005, 0.011, 600), index=idx)


# ------------------------------------------------------------------ path generators
def test_block_bootstrap_paths_are_contiguous_runs_of_history(rets):
    r = rets.to_numpy()
    paths = V.block_bootstrap_paths(rets, n_paths=20, horizon=300, block=25, seed=4)
    assert paths.shape == (20, 300)
    assert np.isin(paths, r).all()
    # with mean block 25, most consecutive simulated returns are also consecutive in history (mod wrap)
    pos = {v: i for i, v in enumerate(r)}
    nxt = np.mean([pos[b] == (pos[a] + 1) % len(r) for p in paths for a, b in zip(p[:-1], p[1:])])
    assert nxt > 0.9


def test_block_bootstrap_paths_reproduce_monte_carlo_returns(rets):
    """The lab and the Backtesting & Research summary come from the same generator."""
    paths = V.block_bootstrap_paths(rets, 150, 250, 10, 9)
    stats = V.path_statistics(paths, 252)
    summary = V.monte_carlo_returns(rets, n_paths=150, horizon=250, block=10, seed=9)
    assert summary["terminal_wealth"]["p50"] == pytest.approx(np.percentile(stats["terminal"], 50))
    assert summary["max_drawdown"]["p5"] == pytest.approx(np.percentile(stats["max_drawdown"], 5))
    assert summary["prob_loss"] == pytest.approx(np.mean(stats["terminal"] < 1))


def test_shuffle_paths_are_permutations_without_replacement(rets):
    r = rets.to_numpy()
    paths = mc.shuffle_paths(rets, n_paths=30, horizon=len(r), seed=2)
    for p in paths:
        assert np.array_equal(np.sort(p), np.sort(r))
    assert not np.array_equal(paths[0], r) and not np.array_equal(paths[0], paths[1])
    sub = mc.shuffle_paths(rets, n_paths=30, horizon=200, seed=2)
    assert all(len(np.unique(p)) == 200 for p in sub)  # no return drawn twice within one pass


def test_shuffle_longer_than_history_uses_every_return_equally(rets):
    r = rets.to_numpy()
    paths = mc.shuffle_paths(rets, n_paths=5, horizon=2 * len(r), seed=1)
    for p in paths:
        assert np.array_equal(np.sort(p), np.sort(np.concatenate([r, r])))


def _shuffle_v5_0_0(r, n_paths, horizon, seed):
    """The original (v5.0.0) all-rows-at-once implementation, kept as a reference oracle."""
    rng = np.random.default_rng(seed)
    passes = -(-horizon // len(r))
    out = np.concatenate([rng.permuted(np.tile(r, (n_paths, 1)), axis=1) for _ in range(passes)], axis=1)
    return out[:, :horizon]


@pytest.mark.parametrize("n, n_paths, horizon, seed", [
    (600, 300, 600, 0), (600, 50, 250, 7), (100, 37, 1000, 3), (2941, 400, 252, 42), (50, 3, 49, 1)])
@pytest.mark.parametrize("chunk_cells", [1, 997, 1_000_000])
def test_chunked_shuffle_reproduces_the_original_stream(monkeypatch, n, n_paths, horizon, seed, chunk_cells):
    """Same seed -> identical paths as v5.0.0, for single-row, uneven and single-chunk processing."""
    monkeypatch.setattr(mc, "SHUFFLE_CHUNK_CELLS", chunk_cells)
    r = np.random.default_rng(n).normal(0, 0.01, n)
    assert np.array_equal(mc.shuffle_paths(r, n_paths, horizon, seed), _shuffle_v5_0_0(r, n_paths, horizon, seed))


def test_shuffle_memory_does_not_scale_with_history_length():
    """History 50,000 bars, horizon 20: v5.0.0 allocated 2 x 500 x 50,000 floats (400 MB)."""
    import tracemalloc

    r = np.random.default_rng(0).normal(0, 0.01, 50_000)
    tracemalloc.start()
    paths = mc.shuffle_paths(r, n_paths=500, horizon=20, seed=0)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert paths.shape == (500, 20)
    assert peak < 3 * mc.SHUFFLE_CHUNK_CELLS * 8 + paths.nbytes + 1_000_000  # chunk scratch + output, not 400 MB
    assert all(len(np.unique(p)) == 20 for p in paths) and np.isin(paths, r).all()
    assert len({tuple(p) for p in paths}) == 500  # every path is a different permutation


def test_shuffle_work_limit_is_explained(rets):
    long = pd.Series(np.random.default_rng(1).normal(0, 0.01, 100_000))
    with pytest.raises(ValueError, match="at most 2,000 paths"):
        mc.simulate(long, "shuffle", n_paths=2_001, horizon=252, seed=0)
    assert mc.simulate(long, "shuffle", n_paths=50, horizon=252, seed=0).terminal.shape == (50,)
    # the block bootstrap does not shuffle the history, so it is not limited this way
    assert mc.simulate(long, "block_bootstrap", n_paths=2_001, horizon=20, seed=0).terminal.shape == (2_001,)


def test_full_length_shuffle_keeps_terminal_wealth_but_changes_drawdown(rets):
    res = mc.simulate(rets, "shuffle", n_paths=200, horizon=len(rets), seed=5)
    expected = float(np.prod(1 + rets.to_numpy()))
    assert np.allclose(res.terminal, expected, rtol=1e-10)
    assert np.ptp(res.max_drawdown) > 0.01
    assert any("same wealth" in n for n in res.notes)


def test_shuffle_breaks_serial_dependence_that_block_bootstrap_keeps():
    """AR(1) returns: block bootstrap keeps the autocorrelation, shuffling destroys it."""
    rng = np.random.default_rng(0)
    e = rng.normal(0, 0.01, 3000)
    r = np.empty_like(e)
    r[0] = e[0]
    for t in range(1, len(e)):
        r[t] = 0.6 * r[t - 1] + e[t]
    ac = lambda m: np.mean([np.corrcoef(p[:-1], p[1:])[0, 1] for p in m])  # noqa: E731
    assert ac(V.block_bootstrap_paths(r, 40, 1000, 50, 1)) > 0.5
    assert abs(ac(mc.shuffle_paths(r, 40, 1000, 1))) < 0.1


# ------------------------------------------------------------------ simulate()
@pytest.mark.parametrize("method", list(mc.METHODS))
def test_same_seed_reproduces_and_different_seed_differs(rets, method):
    a = mc.simulate(rets, method, n_paths=300, horizon=252, seed=11)
    b = mc.simulate(rets, method, n_paths=300, horizon=252, seed=11)
    c = mc.simulate(rets, method, n_paths=300, horizon=252, seed=12)
    assert np.array_equal(a.terminal, b.terminal) and np.array_equal(a.max_drawdown, b.max_drawdown)
    assert all(np.array_equal(a.percentiles[p], b.percentiles[p]) for p in mc.PERCENTILES)
    assert not np.array_equal(a.terminal, c.terminal)


@pytest.mark.parametrize("method", list(mc.METHODS))
def test_percentiles_kpis_and_probability_of_loss(rets, method):
    cap = 500_000.0
    res = mc.simulate(rets, method, n_paths=400, horizon=300, block=15, seed=3, initial_capital=cap)
    assert res.terminal.shape == res.cagr.shape == res.max_drawdown.shape == (400,)
    # bands: shape, start at capital, ordered at every step, and the end of each band equals the terminal percentile
    for p in mc.PERCENTILES:
        assert res.percentiles[p].shape == (301,) and res.percentiles[p][0] == pytest.approx(cap)
        assert res.percentiles[p][-1] == pytest.approx(np.percentile(res.terminal * cap, p))
    stacked = np.vstack([res.percentiles[p] for p in mc.PERCENTILES])
    assert (np.diff(stacked, axis=0) >= -1e-9).all()
    k = res.kpis
    assert k["paths"] == 400
    assert k["prob_loss"] == pytest.approx(np.mean(res.terminal < 1))
    assert k["median_terminal"] == pytest.approx(np.median(res.terminal) * cap)
    assert k["p5_terminal"] == pytest.approx(np.percentile(res.terminal, 5) * cap)
    assert k["median_cagr"] == pytest.approx(np.median(res.terminal ** (252 / 300) - 1))
    assert k["tail_max_drawdown"] == pytest.approx(np.percentile(res.max_drawdown, 5))
    assert k["tail_max_drawdown"] <= k["median_max_drawdown"] <= 0
    assert (res.max_drawdown <= 0).all() and (res.max_drawdown > -1).all()


def test_probability_of_loss_is_exact_on_known_returns():
    up = np.full(40, 0.01)
    assert mc.simulate(up, "shuffle", 50, 20, seed=0).kpis["prob_loss"] == 0.0
    assert mc.simulate(-up, "block_bootstrap", 50, 20, block=5, seed=0).kpis["prob_loss"] == 1.0
    # half the history loses 2%, half gains 1%: a 1-bar horizon loses with probability ~0.5
    mixed = np.r_[np.full(50, -0.02), np.full(50, 0.01)]
    assert mc.simulate(mixed, "shuffle", 4000, 1, seed=0).kpis["prob_loss"] == pytest.approx(0.5, abs=0.03)


def test_drawdown_of_known_path():
    r = np.r_[0.10, -0.50, 1.0, np.zeros(37)]
    res = mc.simulate(r, "shuffle", 1, horizon=len(r), seed=0)
    assert res.terminal[0] == pytest.approx(1.1)
    assert res.max_drawdown[0] == pytest.approx(-0.5)


def test_sample_paths_are_real_paths_spanning_worst_to_best(rets):
    res = mc.simulate(rets, "block_bootstrap", n_paths=500, horizon=200, seed=1, n_samples=25)
    assert res.sample_paths.shape == (25, 201)
    ends = res.sample_paths[:, -1] / res.initial_capital
    assert ends.min() == pytest.approx(res.terminal.min()) and ends.max() == pytest.approx(res.terminal.max())
    assert (np.diff(ends) >= 0).all()
    assert res.sample_ranks[0] == 0 and res.sample_ranks[-1] == 100


def test_tables_for_export(rets):
    res = mc.simulate(rets, "shuffle", n_paths=120, horizon=100, seed=0)
    t = res.path_table()
    assert len(t) == 120 and list(t.columns) == ["path", "terminal_wealth", "total_return", "cagr", "max_drawdown"]
    assert t["total_return"].to_numpy() == pytest.approx(res.terminal - 1)
    s = res.distribution_percentiles()
    assert list(s.index) == ["p5", "p25", "p50", "p75", "p95"]
    assert s.loc["p50", "Terminal wealth"] == pytest.approx(res.kpis["median_terminal"])


# ------------------------------------------------------------------ validation
@pytest.mark.parametrize("kwargs, message", [
    ({"method": "garch"}, "unknown method"),
    ({"n_paths": 0}, "number of paths"),
    ({"n_paths": mc.MAX_PATHS + 1}, "number of paths"),
    ({"n_paths": 10.5}, "integer"),
    ({"horizon": 0}, "horizon"),
    ({"seed": -1}, "seed"),
    ({"block": 0}, "block size"),
    ({"block": 400}, "block size 400 needs"),
    ({"n_paths": 10_000, "horizon": 2_000}, "cells"),
    ({"initial_capital": 0}, "initial capital"),
])
def test_invalid_parameters_are_rejected(rets, kwargs, message):
    args = {"method": "block_bootstrap", "n_paths": 100, "horizon": 100, "block": 10, "seed": 0, **kwargs}
    with pytest.raises(ValueError, match=message):
        mc.simulate(rets, **args)


@pytest.mark.parametrize("data, message", [
    (pd.Series(dtype=float), "at least 30"),
    (pd.Series([0.01] * 10), "at least 30"),
    (pd.Series([np.nan] * 100), "at least 30"),
    (pd.Series([0.01, np.inf] * 20), "non-finite"),
    (pd.Series([0.01, -1.5] * 20), "below -100%"),
])
def test_empty_or_insufficient_or_bad_data_is_rejected(data, message):
    with pytest.raises(ValueError, match=message):
        mc.simulate(data, "shuffle", 50, 50)


def test_block_size_is_ignored_for_shuffle(rets):
    res = mc.simulate(rets, "shuffle", 50, 50, block=10_000, seed=0)
    assert res.block is None


def test_horizon_longer_than_history_is_noted(rets):
    res = mc.simulate(rets, "block_bootstrap", 20, 2 * len(rets), seed=0)
    assert any("longer than the history" in n for n in res.notes)


# ------------------------------------------------------------------ service on real snapshot data
def test_service_uses_real_backtest_returns():
    r = services.monte_carlo_lab("^NSEI", "ma_rules", {}, method="block_bootstrap", n_paths=200, horizon_bars=252,
                                 seed=7, initial_capital=1_000_000)
    assert r["data_source"].startswith("HISTORICAL")
    assert r["config"] == {"method": "block_bootstrap", "method_name": "Block bootstrap", "n_paths": 200,
                           "horizon_bars": 252, "horizon_years": 1.0, "block": 20, "seed": 7,
                           "initial_capital": 1_000_000.0}
    assert r["history"]["returns"] > 1000
    assert len(r["distributions"]["terminal_wealth"]) == 200 and len(r["fan"]["percentiles"]["p50"]) == 253
    assert r["kpis"]["prob_loss"] == pytest.approx(
        np.mean(np.array(r["distributions"]["terminal_wealth"]) < 1_000_000))
    assert "not predictions" in r["disclaimer"]
    again = services.monte_carlo_lab("^NSEI", "ma_rules", {}, method="block_bootstrap", n_paths=200,
                                     horizon_bars=252, seed=7)
    assert again["kpis"] == r["kpis"]


def test_service_buy_and_hold_resamples_the_instrument_returns():
    r = services.monte_carlo_lab("^NSEBANK", services.BUY_AND_HOLD, method="shuffle", n_paths=100,
                                 horizon_bars=None, start="2020-01-01", end="2022-12-31", seed=1)
    close = services.load_bars("^NSEBANK", start="2020-01-01", end="2022-12-31")["Close"]
    assert r["history"]["returns"] == len(close) - 1
    # full-length shuffle: every path ends at the historical buy-and-hold multiple
    hist_multiple = float(close.iloc[-1] / close.iloc[0])
    assert np.allclose(np.array(r["distributions"]["terminal_wealth"]) / 1e6, hist_multiple, rtol=1e-9)


def test_service_reports_insufficient_history_and_bad_strategy():
    with pytest.raises(services.ServiceError, match="block size"):
        services.monte_carlo_lab("^NSEI", services.BUY_AND_HOLD, start="2024-01-01", end="2024-03-31", block=200)
    with pytest.raises(services.ServiceError):
        services.monte_carlo_lab("^NSEI", "no_such_strategy")


def test_loss_from_the_first_bar_counts_as_drawdown():
    """The starting capital is the first peak: a path that only falls has drawdown = its total loss."""
    r = np.r_[-0.10, -0.10, np.full(38, 0.0)]
    res = mc.simulate(r, "shuffle", 1, horizon=2, seed=0)
    # whatever two returns are drawn, wealth never rises above the start, so drawdown = terminal - 1
    assert res.max_drawdown[0] == pytest.approx(res.terminal[0] - 1)
    full = mc.simulate(np.r_[-0.2, np.full(39, 0.01)], "shuffle", 50, horizon=40, seed=0)
    assert (full.max_drawdown <= -0.2 + 1e-12).all()


def test_engine_convention_of_monte_carlo_returns_is_unchanged():
    paths = np.array([[-0.1, 0.05, 0.0]])
    assert V.path_statistics(paths)["max_drawdown"][0] == 0.0  # original: peak starts after bar 1
    assert V.path_statistics(paths, include_start=True)["max_drawdown"][0] == pytest.approx(-0.1)


def test_service_metrics_describe_exactly_the_resampled_returns():
    from qtap.backtest.results import compute_metrics
    from qtap.signals.runner import run_rule_backtest

    r = services.monte_carlo_lab("^NSEI", "ma_rules", {}, n_paths=50, horizon_bars=100, seed=0)
    bars = services.load_bars("^NSEI")
    res, _ = run_rule_backtest(bars, "ma_rules", {}, instrument="^NSEI")
    rets = res.returns.dropna()
    rets = rets.loc[r["history"]["start"]:]
    assert rets.iloc[0] != 0 and (res.returns.dropna().loc[:r["history"]["start"]].iloc[:-1] == 0).all()
    assert len(rets) == r["history"]["returns"]
    assert r["history"]["metrics"]["CAGR"] == pytest.approx(compute_metrics(rets, res.trades, 252)["CAGR"])
