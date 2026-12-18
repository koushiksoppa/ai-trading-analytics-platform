"""Portfolio analytics beyond allocation: sizing overlays, concentration, exposure and drawdowns.

All estimates use trailing windows that end before the date they are applied
(no look-ahead). Kelly sizing is notoriously sensitive to the estimated mean;
only fractional Kelly with caps is offered, and it is labelled as an estimate.
No figure here is an exchange or broker margin requirement.
"""

import numpy as np
import pandas as pd

from qtap.analytics.risk import drawdown_series
from qtap.backtest.engine import rebalance_dates, run_backtest
from qtap.portfolio.optimizers import ALLOCATORS, ledoit_wolf_cov

REBALANCE = {"monthly": "ME", "quarterly": "QE", "weekly": "W-FRI"}


def fractional_kelly(returns: pd.DataFrame, fraction=0.25, max_weight=0.3, max_gross=1.0, periods=252) -> pd.Series:
    """Long-only fractional Kelly weights: fraction x inverse(covariance) x mean excess return, clipped/capped."""
    if not 0 < fraction <= 1:
        raise ValueError("Kelly fraction must be in (0, 1]")
    mu = returns.mean() * periods
    cov = ledoit_wolf_cov(returns)
    raw = pd.Series(np.linalg.pinv(cov.values) @ mu.values, returns.columns) * fraction
    w = raw.clip(lower=0, upper=max_weight)
    if w.sum() > max_gross:
        w = w * max_gross / w.sum()
    return w


def kelly_backtest(close: pd.DataFrame, fraction=0.25, lookback=252, rebalance="monthly", **cost_kw):
    rets = close.pct_change()
    mask = rebalance_dates(close.index, REBALANCE[rebalance])
    rows = {}
    for d in close.index[mask.to_numpy()]:
        window = rets.loc[:d].iloc[-lookback:].dropna()
        if len(window) < lookback * 0.8:
            continue
        rows[d] = fractional_kelly(window, fraction)
    w = pd.DataFrame(rows).T.reindex(columns=close.columns).fillna(0.0)
    full = w.reindex(close.index).ffill().fillna(0.0)
    return run_backtest(full, close, rebalance_mask=mask, name=f"Kelly x{fraction:g}", **cost_kw), w


def vol_target_overlay(returns: pd.Series, target=0.10, window=63, max_leverage=1.5, periods=252) -> pd.Series:
    """Scale a return stream by target / trailing realised vol (estimated through t-1)."""
    vol = returns.rolling(window, min_periods=window).std().shift(1) * np.sqrt(periods)
    scale = (target / vol).clip(upper=max_leverage).fillna(0.0)
    return (returns * scale).rename(f"{returns.name or 'portfolio'} @ {target:.0%} vol")


def concentration(weights: pd.Series) -> dict:
    w = weights[weights.abs() > 1e-12].abs()
    if w.empty:
        return {"hhi": 0.0, "effective_n": 0.0, "max_weight": 0.0, "top3_share": 0.0, "n_positions": 0}
    s = w / w.sum()
    hhi = float((s ** 2).sum())
    return {"hhi": hhi, "effective_n": float(1 / hhi), "max_weight": float(s.max()),
            "top3_share": float(s.nlargest(3).sum()), "n_positions": int(len(s))}


def sector_exposure(weights: pd.Series, sectors: dict) -> pd.Series:
    return weights.groupby(lambda t: sectors.get(t, "Other")).sum().sort_values(ascending=False)


def drawdown_episodes(returns: pd.Series, top=5) -> pd.DataFrame:
    """Largest peak-to-trough episodes with recovery dates (NaT if not yet recovered)."""
    dd = drawdown_series(returns)
    episodes, in_dd, start = [], False, None
    for d, v in dd.items():
        if v < 0 and not in_dd:
            in_dd, start = True, d
        elif v == 0 and in_dd:
            seg = dd.loc[start:d]
            episodes.append({"peak": start, "trough": seg.idxmin(), "recovery": d, "depth": float(seg.min())})
            in_dd = False
    if in_dd:
        seg = dd.loc[start:]
        episodes.append({"peak": start, "trough": seg.idxmin(), "recovery": pd.NaT, "depth": float(seg.min())})
    out = pd.DataFrame(episodes, columns=["peak", "trough", "recovery", "depth"])
    if out.empty:
        return out
    out["days_to_trough"] = (out["trough"] - out["peak"]).dt.days
    out["days_to_recover"] = (out["recovery"] - out["trough"]).dt.days
    return out.sort_values("depth").head(top).reset_index(drop=True)


def rebalance_comparison(close: pd.DataFrame, method="risk_parity", lookback=252, **cost_kw) -> dict:
    """Same allocator, different rebalance frequencies (plus a never-rebalanced start)."""
    from qtap.portfolio.optimizers import backtest_allocation

    out = {}
    for label, freq in REBALANCE.items():
        out[label] = backtest_allocation(close, method, lookback, freq, **cost_kw)
    window = close.pct_change().iloc[:lookback].dropna()
    w0 = ALLOCATORS[method](window, ledoit_wolf_cov(window))
    start = pd.DataFrame([w0.values], [close.index[lookback]], close.columns).reindex(close.index).ffill().fillna(0)
    once = pd.Series(close.index == close.index[lookback], close.index)
    out["buy and hold (no rebalance)"] = run_backtest(start, close, rebalance_mask=once, name="no rebalance",
                                                      **cost_kw)
    return out
