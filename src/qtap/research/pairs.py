"""Statistical arbitrage: pair selection and spread trading.

Workflow
--------
1. Formation period: screen all pairs on log-price correlation, then test
   for Engle-Granger cointegration and estimate the spread's mean-reversion
   half-life (Ornstein-Uhlenbeck / AR(1)).
2. Trading period (strictly out of sample): rolling hedge ratio, z-score of
   the spread, enter at +/- entry_z, exit near 0, stop out at stop_z.
"""

import itertools

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from qtap.backtest.engine import run_backtest


def hedge_ratio(y, x):
    """OLS slope of y on x (with intercept)."""
    x_c = x - x.mean()
    return float((x_c * (y - y.mean())).sum() / (x_c**2).sum())


def half_life(spread):
    """Mean-reversion half-life in bars from an AR(1) fit on the spread."""
    s = spread.dropna()
    lagged = s.shift(1).iloc[1:]
    delta = s.diff().iloc[1:]
    lag_c = lagged - lagged.mean()
    b = (lag_c * (delta - delta.mean())).sum() / (lag_c**2).sum()
    return np.inf if b >= 0 else -np.log(2) / b


def find_pairs(close, min_corr=0.8, max_pvalue=0.05, max_half_life=60,
               sectors=None, min_return_corr=0.0):
    """Screen pairs in the universe for cointegration.

    ``sectors`` (ticker -> sector) restricts the search to economically
    linked names. Without it, testing ~500 pairs at 5% will surface many
    spurious "cointegrated" pairs that break down out of sample.
    Returns a DataFrame sorted by p-value.
    """
    logp = np.log(close.dropna(axis=1, how="any"))
    ret_corr = logp.diff().corr()
    level_corr = logp.corr()
    rows = []
    for a, b in itertools.combinations(logp.columns, 2):
        if sectors is not None and sectors.get(a) != sectors.get(b):
            continue
        if level_corr.loc[a, b] < min_corr or ret_corr.loc[a, b] < min_return_corr:
            continue
        _, pvalue, _ = coint(logp[a], logp[b])
        if pvalue > max_pvalue:
            continue
        beta = hedge_ratio(logp[a], logp[b])
        hl = half_life(logp[a] - beta * logp[b])
        if hl > max_half_life:
            continue
        rows.append({
            "y": a, "x": b, "p_value": pvalue, "hedge_ratio": beta,
            "half_life": hl, "return_corr": ret_corr.loc[a, b],
        })
    cols = ["y", "x", "p_value", "hedge_ratio", "half_life", "return_corr"]
    return pd.DataFrame(rows, columns=cols).sort_values("p_value").reset_index(drop=True)


def rolling_hedge_ratio(log_y, log_x, window=120):
    cov = log_y.rolling(window).cov(log_x)
    var = log_x.rolling(window).var()
    return cov / var


def spread_zscore(log_y, log_x, window=60, beta_window=120):
    beta = rolling_hedge_ratio(log_y, log_x, beta_window)
    spread = log_y - beta * log_x
    z = (spread - spread.rolling(window).mean()) / spread.rolling(window).std()
    return z, beta, spread


def pair_positions(z, entry_z=2.0, exit_z=0.5, stop_z=4.0):
    """Stateful entry/exit rules on the spread z-score.

    +1 = long spread (long y, short beta*x), -1 = short spread.
    """
    pos = np.zeros(len(z))
    state = 0
    for i, value in enumerate(z.to_numpy()):
        if np.isnan(value):
            state = 0
        elif state == 0:
            # never open a trade that is already beyond the stop level
            if -stop_z < value <= -entry_z:
                state = 1
            elif entry_z <= value < stop_z:
                state = -1
        elif state == 1 and (value >= -exit_z or value <= -stop_z):
            state = 0
        elif state == -1 and (value <= exit_z or value >= stop_z):
            state = 0
        pos[i] = state
    return pd.Series(pos, z.index)


def backtest_pair(close, y, x, entry_z=2.0, exit_z=0.5, stop_z=4.0,
                  z_window=60, beta_window=120, static_beta=None, **cost_kw):
    """Dollar-scaled pair trade: gross exposure of 1 when in a position.

    ``static_beta`` fixes the hedge ratio (e.g. the one estimated in the
    formation period, which is what the cointegration test validated);
    otherwise a rolling OLS hedge ratio is used.
    """
    log_y, log_x = np.log(close[y]), np.log(close[x])
    if static_beta is None:
        z, beta, _ = spread_zscore(log_y, log_x, z_window, beta_window)
    else:
        beta = pd.Series(static_beta, close.index)
        spread = log_y - static_beta * log_x
        z = (spread - spread.rolling(z_window).mean()) / spread.rolling(z_window).std()
    pos = pair_positions(z, entry_z, exit_z, stop_z)

    gross = 1 + beta.abs()
    weights = pd.DataFrame({y: pos / gross, x: -pos * beta / gross}).fillna(0.0)
    result = run_backtest(weights, close[[y, x]], name=f"{y}/{x}", **cost_kw)
    result.meta.update({"zscore": z, "beta": beta, "position": pos})
    return result


def backtest_pair_portfolio(close, pairs, trade_start, use_formation_beta=False, **kwargs):
    """Equal-weight portfolio of pair trades, evaluated after ``trade_start``."""
    results = {}
    for _, row in pairs.iterrows():
        beta = row["hedge_ratio"] if use_formation_beta else None
        res = backtest_pair(close, row["y"], row["x"], static_beta=beta, **kwargs)
        results[res.name] = res.returns.loc[trade_start:]
    rets = pd.DataFrame(results).fillna(0.0)
    return rets.mean(axis=1).rename("pairs_portfolio"), rets


def rolling_pairs_backtest(close, formation_years=3, sectors=None, n_pairs=5,
                           first_trade_year=None, **kwargs):
    """Re-select pairs every calendar year on the trailing formation window
    and trade them during the following year only (no look-ahead)."""
    years = sorted(set(close.index.year))
    first = first_trade_year or years[0] + formation_years
    chunks, selections = [], []
    for year in range(first, years[-1] + 1):
        form = close.loc[f"{year - formation_years}-01-01":f"{year - 1}-12-31"].dropna(axis=1)
        pairs = find_pairs(form, sectors=sectors, min_return_corr=0.4).head(n_pairs)
        for _, row in pairs.iterrows():
            selections.append({"year": year, **row.to_dict()})
        if pairs.empty:
            continue
        # include prior bars so rolling hedge ratio / z-score are warmed up
        window = close.loc[f"{year - 1}-01-01":f"{year}-12-31"]
        _, per_pair = backtest_pair_portfolio(window, pairs, f"{year}-01-01",
                                              use_formation_beta=True, **kwargs)
        chunks.append(per_pair.mean(axis=1))
    returns = pd.concat(chunks).rename("rolling_pairs") if chunks else pd.Series(dtype=float)
    return returns, pd.DataFrame(selections)
