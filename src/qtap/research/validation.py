"""Research validation for rule strategies.

Everything here is about how much to *trust* a backtest, not about improving it:

* ``three_way_split``: parameters ranked on the training period only; the
  validation period chooses among the best few training candidates; the test
  period is evaluated once, after the choice is fixed.
* ``walk_forward_rules``: re-select parameters on a rolling training window and
  record only the following, unseen window.
* ``cost_sensitivity`` / ``slippage_sensitivity``: the same signals re-costed.
* ``parameter_stability``: how much performance depends on the exact parameters.
* ``regime_analysis``: performance split by market regimes defined with
  information available at each date (expanding thresholds, no look-ahead).
* ``bootstrap_trades`` and ``monte_carlo_returns``: *real-world* resampling of
  historical outcomes (they inherit every bias of the history).
* ``risk_neutral_mc_price``: a *risk-neutral* pricing simulation (drift = r). It
  values options and is not a forecast of returns.
"""

import itertools

import numpy as np
import pandas as pd

from qtap.backtest.results import compute_metrics
from qtap.signals.runner import run_rule_backtest

OBJECTIVES = ("Sharpe", "Sortino", "CAGR", "Calmar", "Total Return")


def _grid(param_grid: dict) -> list[dict]:
    if not param_grid:
        raise ValueError("parameter grid is empty")
    combos = [dict(zip(param_grid, c)) for c in itertools.product(*param_grid.values())]
    if len(combos) > 200:
        raise ValueError(f"{len(combos)} combinations; the limit is 200")
    return combos


def _score(rets: pd.Series, trades, objective: str, periods: int) -> float:
    m = compute_metrics(rets, trades, periods)
    v = m.get(objective)
    return float(v) if v is not None and np.isfinite(v) else -np.inf


def _slice_trades(trades, start, end):
    if trades is None or not len(trades):
        return trades
    return trades[(trades["entry_date"] >= start) & (trades["entry_date"] <= end)]


def three_way_split(bars: pd.DataFrame, key: str, base_params: dict, param_grid: dict, fractions=(0.5, 0.25, 0.25),
                    objective="Sharpe", top_k=5, **kw) -> dict:
    """Train / validation / untouched test evaluation of a parameter grid.

    Signals use the full history up to each bar (continuous indicator warm-up),
    but *selection* only ever looks at training and validation returns.
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    f_train, f_val, f_test = fractions
    if min(fractions) <= 0 or abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions must be positive and sum to 1")
    idx = bars.index
    t1, t2 = idx[int(len(idx) * f_train)], idx[int(len(idx) * (f_train + f_val))]
    rows = []
    for combo in _grid(param_grid):
        res, _ = run_rule_backtest(bars, key, {**base_params, **combo}, **kw)
        r, tr = res.returns, res.trades
        rows.append({"params": combo, "result": res,
                     "train": _score(r.loc[:t1].iloc[:-1], _slice_trades(tr, idx[0], t1), objective, res.periods),
                     "validation": _score(r.loc[t1:t2].iloc[:-1], _slice_trades(tr, t1, t2), objective, res.periods)})
    ranked = sorted(rows, key=lambda x: -x["train"])
    shortlist = ranked[:top_k]
    chosen = max(shortlist, key=lambda x: x["validation"])
    res = chosen["result"]
    test_rets = res.returns.loc[t2:]
    test = compute_metrics(test_rets, _slice_trades(res.trades, t2, idx[-1]), res.periods)
    all_test = sorted(_score(x["result"].returns.loc[t2:], None, objective, res.periods) for x in rows)
    chosen_test = _score(test_rets, None, objective, res.periods)
    return {
        "objective": objective, "split": {"train_end": t1, "validation_end": t2, "end": idx[-1]},
        "candidates": [{"params": x["params"], "train": x["train"], "validation": x["validation"]} for x in rows],
        "shortlist": [x["params"] for x in shortlist], "chosen_params": chosen["params"],
        "train_score": chosen["train"], "validation_score": chosen["validation"], "test_metrics": test,
        "test_rank_among_all": int(len(all_test) - np.searchsorted(all_test, chosen_test, side="left")),
        "n_candidates": len(rows),
        "note": "Test-period numbers are reported once and were not used for any choice.",
    }


def walk_forward_rules(bars: pd.DataFrame, key: str, base_params: dict, param_grid: dict, train_bars=504,
                       test_bars=126, objective="Sharpe", **kw) -> dict:
    """Rolling re-selection; only the out-of-sample windows are stitched together."""
    combos = _grid(param_grid)
    runs = [(c, run_rule_backtest(bars, key, {**base_params, **c}, **kw)[0]) for c in combos]
    idx = bars.index
    if len(idx) < train_bars + test_bars:
        raise ValueError(f"need at least {train_bars + test_bars} bars")
    oos, folds, start = [], [], train_bars
    while start < len(idx) - 1:
        tr_from, tr_to = idx[start - train_bars], idx[start - 1]
        te_from, te_to = idx[start], idx[min(start + test_bars, len(idx)) - 1]
        scores = [(_score(res.returns.loc[tr_from:tr_to], None, objective, res.periods), c, res) for c, res in runs]
        best = max(scores, key=lambda x: x[0])
        chunk = best[2].returns.loc[te_from:te_to]
        oos.append(chunk)
        folds.append({"train_start": tr_from, "test_start": te_from, "test_end": te_to, "params": best[1],
                      "train_score": best[0], "test_score": _score(chunk, None, objective, best[2].periods)})
        start += test_bars
    returns = pd.concat(oos)
    returns = returns[~returns.index.duplicated()]
    return {"returns": returns, "folds": folds,
            "metrics": compute_metrics(returns, None, runs[0][1].periods),
            "note": "Parameters re-chosen on each training window; only the next window is recorded."}


def cost_sensitivity(bars, key, params, bps_levels=(0, 4, 8, 16, 32), **kw) -> pd.DataFrame:
    """Total cost per unit turnover (commission + slippage) vs performance, same signals."""
    rows = {}
    for b in bps_levels:
        res, _ = run_rule_backtest(bars, key, params, commission_bps=b / 2, slippage_bps=b / 2, **kw)
        rows[f"{b:g} bps"] = res.metrics()
    return pd.DataFrame(rows)


def slippage_sensitivity(bars, key, params, slippage_levels=(0, 5, 10, 25, 50), commission_bps=3.0, **kw):
    rows = {}
    for s in slippage_levels:
        res, _ = run_rule_backtest(bars, key, params, commission_bps=commission_bps, slippage_bps=s, **kw)
        rows[f"{s:g} bps slippage"] = res.metrics()
    return pd.DataFrame(rows)


def parameter_stability(bars, key, base_params, param_grid: dict, objective="Sharpe", **kw) -> dict:
    """Score every combination; summarise how sensitive the result is to the exact choice."""
    rows = []
    for combo in _grid(param_grid):
        res, _ = run_rule_backtest(bars, key, {**base_params, **combo}, **kw)
        rows.append({**combo, objective: _score(res.returns, res.trades, objective, res.periods)})
    table = pd.DataFrame(rows)
    vals = table[objective].replace(-np.inf, np.nan)
    best = vals.max()
    return {"table": table, "best": float(best), "median": float(vals.median()),
            "share_positive": float((vals > 0).mean()),
            "share_within_25pct_of_best": float((vals >= best - 0.25 * abs(best)).mean()) if np.isfinite(best) else 0.0,
            "note": "A robust strategy keeps performance across neighbouring parameters; a lone peak suggests "
                    "overfitting."}


def regime_labels(close: pd.Series, trend_window=200, vol_window=63) -> pd.DataFrame:
    """Trend (price vs SMA) and volatility (rolling vol vs its expanding median), known at each date."""
    sma = close.rolling(trend_window, min_periods=trend_window).mean()
    vol = close.pct_change().rolling(vol_window, min_periods=vol_window).std()
    vol_med = vol.expanding(min_periods=vol_window).median()
    trend = np.where(sma.isna(), None, np.where(close > sma, "uptrend", "downtrend"))
    volr = np.where(vol_med.isna(), None, np.where(vol > vol_med, "high vol", "low vol"))
    return pd.DataFrame({"trend": trend, "volatility": volr}, close.index)


def regime_analysis(strategy_returns: pd.Series, close: pd.Series, periods=252, **kw) -> pd.DataFrame:
    labels = regime_labels(close, **kw).reindex(strategy_returns.index)
    rows = {}
    for col in ("trend", "volatility"):
        for regime, grp in strategy_returns.groupby(labels[col]):
            if regime is None or len(grp) < 20:
                continue
            m = compute_metrics(grp, None, periods)
            rows[f"{col}: {regime}"] = {"bars": int(len(grp)), "Total Return": m["Total Return"],
                                        "Annualised return": float(grp.mean() * periods),
                                        "Sharpe": m["Sharpe"], "Hit rate": float((grp > 0).mean())}
    return pd.DataFrame(rows).T


def bootstrap_trades(trade_returns: pd.Series, n=2000, seed=0) -> dict:
    """Resample trades with replacement: distribution of compounded outcome and profit factor."""
    r = pd.Series(trade_returns).dropna().to_numpy(dtype=float)
    if len(r) < 5:
        raise ValueError("need at least 5 trades")
    rng = np.random.default_rng(seed)
    samples = rng.choice(r, size=(n, len(r)), replace=True)
    total = np.prod(1 + samples, axis=1) - 1
    gains = np.where(samples > 0, samples, 0).sum(axis=1)
    losses = -np.where(samples <= 0, samples, 0).sum(axis=1)
    pf = np.where(losses > 0, gains / np.where(losses > 0, losses, 1), np.nan)
    q = lambda x: {f"p{p}": float(np.nanpercentile(x, p)) for p in (5, 25, 50, 75, 95)}  # noqa: E731
    return {"n_trades": int(len(r)), "total_return": q(total), "profit_factor": q(pf),
            "prob_loss": float((total < 0).mean()),
            "measure": "real-world resampling of historical trades (not a forecast)"}


def block_bootstrap_paths(returns, n_paths=1000, horizon=None, block=20, seed=0) -> np.ndarray:
    """Stationary block bootstrap: an (n_paths, horizon) array of resampled periodic returns.

    Each path is built from blocks that start at a random bar and have a geometric
    length with mean ``block`` (wrapping around the end of the history), so short-run
    dependence such as volatility clustering is kept inside each block.
    """
    r = pd.Series(returns).dropna().to_numpy(dtype=float)
    if len(r) < 2 * block:
        raise ValueError("not enough returns for the block length")
    horizon = horizon or len(r)
    rng = np.random.default_rng(seed)
    out = np.empty((n_paths, horizon))
    for i in range(n_paths):
        starts, lengths, total = [], [], 0
        while total < horizon:  # draw order (start, length) per block keeps runs reproducible by seed
            starts.append(rng.integers(0, len(r)))
            lengths.append(rng.geometric(1 / block))
            total += lengths[-1]
        lengths = np.array(lengths)
        offset = np.arange(total) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        out[i] = r[(np.repeat(starts, lengths) + offset)[:horizon] % len(r)]
    return out


def path_statistics(paths: np.ndarray, periods=252, include_start=False) -> dict:
    """Terminal wealth (multiple of start), CAGR and max drawdown for each simulated return path.

    ``include_start=True`` counts the starting capital as the first peak, so a path that
    loses from its first bar shows that loss as drawdown. The default (False) keeps the
    original ``monte_carlo_returns`` convention, where the running peak starts after bar 1.
    """
    eq = np.cumprod(1 + paths, axis=1)
    terminal = eq[:, -1]
    peak = np.maximum.accumulate(eq, axis=1)
    if include_start:
        peak = np.maximum(peak, 1.0)
    return {"terminal": terminal, "cagr": terminal ** (periods / paths.shape[1]) - 1,
            "max_drawdown": np.minimum((eq / peak - 1).min(axis=1), 0.0)}


def monte_carlo_returns(returns: pd.Series, n_paths=1000, horizon=None, block=20, seed=0, periods=252) -> dict:
    """Stationary block bootstrap of periodic returns: CAGR, drawdown and terminal-wealth percentiles.

    Real-world measure: paths are rearrangements of the historical returns.
    """
    paths = block_bootstrap_paths(returns, n_paths, horizon, block, seed)
    stats = path_statistics(paths, periods)
    pct = lambda x: {f"p{p}": float(np.percentile(x, p)) for p in (5, 25, 50, 75, 95)}  # noqa: E731
    return {"paths": n_paths, "horizon_bars": paths.shape[1], "block": block,
            "terminal_wealth": pct(stats["terminal"]), "cagr": pct(stats["cagr"]),
            "max_drawdown": pct(stats["max_drawdown"]), "prob_loss": float(np.mean(stats["terminal"] < 1)),
            "measure": "real-world (historical block bootstrap) - not a forecast"}


def risk_neutral_mc_price(option_type: str, S: float, K: float, T: float, sigma: float, r=0.065, q=0.0,
                          n_paths=200_000, seed=0) -> dict:
    """Monte Carlo option price under the risk-neutral measure (GBM with drift r - q).

    Used to cross-check Black-Scholes; it is a pricing tool, not a return forecast.
    """
    from qtap.options.pricing import price as bs_price

    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths // 2)
    z = np.concatenate([z, -z])                                   # antithetic variates
    ST = S * np.exp((r - q - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * z)
    pay = np.maximum(ST - K, 0) if option_type.upper().startswith("C") else np.maximum(K - ST, 0)
    disc = np.exp(-r * T) * pay
    return {"mc_price": float(disc.mean()), "std_error": float(disc.std(ddof=1) / np.sqrt(len(disc))),
            "black_scholes": float(bs_price(option_type, S, K, T, sigma, r, q)),
            "measure": "risk-neutral (drift = r - q); for pricing, not forecasting"}
