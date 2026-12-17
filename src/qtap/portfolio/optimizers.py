"""Portfolio construction and risk allocation.

Covariance estimation (sample, Ledoit-Wolf shrinkage, EWMA) feeds a set of
long-only allocators: equal weight, inverse volatility, minimum variance,
maximum Sharpe, equal risk contribution (risk parity) and Hierarchical
Risk Parity (Lopez de Prado, 2016).
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

from qtap.backtest.engine import run_backtest, rebalance_dates


# ---------------------------------------------------------------- covariance
def sample_cov(returns):
    return returns.cov() * 252


def ledoit_wolf_cov(returns):
    lw = LedoitWolf().fit(returns.to_numpy())
    return pd.DataFrame(lw.covariance_ * 252, returns.columns, returns.columns)


def ewma_cov(returns, halflife=63):
    return returns.ewm(halflife=halflife).cov().iloc[-len(returns.columns):].droplevel(0) * 252


COV_ESTIMATORS = {"sample": sample_cov, "ledoit_wolf": ledoit_wolf_cov, "ewma": ewma_cov}


def risk_contributions(weights, cov):
    """Fraction of portfolio variance contributed by each asset."""
    w = np.asarray(weights)
    c = np.asarray(cov)
    port_var = w @ c @ w
    return w * (c @ w) / port_var


# ---------------------------------------------------------------- allocators
def equal_weight(returns, cov=None):
    n = returns.shape[1]
    return pd.Series(1 / n, returns.columns)


def inverse_volatility(returns, cov=None):
    vol = returns.std()
    w = 1 / vol
    return w / w.sum()


def _long_only_opt(objective, n, max_weight=1.0):
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
    bounds = [(0.0, max_weight)] * n
    res = minimize(objective, np.full(n, 1 / n), method="SLSQP", bounds=bounds,
                   constraints=cons, options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def min_variance(returns, cov, max_weight=0.2):
    c = cov.to_numpy()
    w = _long_only_opt(lambda w: w @ c @ w, len(c), max_weight)
    return pd.Series(w, cov.index)


def max_sharpe(returns, cov, max_weight=0.2, shrink=0.5):
    """Tangency portfolio with James-Stein style shrinkage of mean returns
    towards the cross-sectional average (raw sample means are very noisy)."""
    mu = returns.mean() * 252
    mu = shrink * mu.mean() + (1 - shrink) * mu
    c, m = cov.to_numpy(), mu.to_numpy()
    w = _long_only_opt(lambda w: -(w @ m) / np.sqrt(w @ c @ w), len(c), max_weight)
    return pd.Series(w, cov.index)


def risk_parity(returns, cov):
    """Equal risk contribution via the Spinu (2013) convex formulation."""
    c = cov.to_numpy()
    n = len(c)
    budget = np.full(n, 1 / n)

    def obj(y):
        return 0.5 * y @ c @ y - budget @ np.log(y)

    def grad(y):
        return c @ y - budget / y

    res = minimize(obj, np.full(n, 1 / n), jac=grad, method="L-BFGS-B",
                   bounds=[(1e-10, None)] * n)
    w = res.x / res.x.sum()
    return pd.Series(w, cov.index)


def _cluster_var(cov, items):
    sub = cov.iloc[items, items].to_numpy()
    ivp = 1 / np.diag(sub)
    ivp /= ivp.sum()
    return ivp @ sub @ ivp


def hierarchical_risk_parity(returns, cov):
    """HRP: cluster on correlation distance, quasi-diagonalise, recursive bisection."""
    corr = returns.corr().to_numpy()
    dist = np.sqrt(np.clip(0.5 * (1 - corr), 0, None))
    np.fill_diagonal(dist, 0)
    order = leaves_list(linkage(squareform(dist, checks=False), method="single"))

    w = pd.Series(1.0, index=range(len(order)))
    clusters = [list(order)]
    while clusters:
        clusters = [c[i:j] for c in clusters
                    for i, j in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for k in range(0, len(clusters), 2):
            left, right = clusters[k], clusters[k + 1]
            var_l, var_r = _cluster_var(cov, left), _cluster_var(cov, right)
            alpha = 1 - var_l / (var_l + var_r)
            w[left] *= alpha
            w[right] *= 1 - alpha
    return pd.Series(w.sort_index().to_numpy(), cov.index)


ALLOCATORS = {
    "equal_weight": equal_weight,
    "inverse_vol": inverse_volatility,
    "min_variance": min_variance,
    "max_sharpe": max_sharpe,
    "risk_parity": risk_parity,
    "hrp": hierarchical_risk_parity,
}


# ---------------------------------------------------------------- backtest
def allocation_weights(close, method="risk_parity", lookback=252, freq="ME",
                       cov_estimator="ledoit_wolf"):
    """Rolling re-optimisation using only trailing ``lookback`` days."""
    allocator = ALLOCATORS[method]
    estimate = COV_ESTIMATORS[cov_estimator]
    rets = close.pct_change()
    mask = rebalance_dates(close.index, freq)

    rows = {}
    for date in close.index[mask.to_numpy()]:
        window = rets.loc[:date].iloc[-lookback:]
        window = window.dropna(axis=1, thresh=int(lookback * 0.9)).dropna()
        if len(window) < lookback * 0.8 or window.shape[1] < 2:
            continue
        cov = estimate(window)
        rows[date] = allocator(window, cov)

    weights = pd.DataFrame(rows).T.reindex(columns=close.columns).fillna(0.0)
    return weights, mask


def backtest_allocation(close, method="risk_parity", lookback=252, freq="ME",
                        cov_estimator="ledoit_wolf", **cost_kw):
    weights, mask = allocation_weights(close, method, lookback, freq, cov_estimator)
    full = weights.reindex(close.index).ffill().fillna(0.0)
    return run_backtest(full, close, rebalance_mask=mask, name=method, **cost_kw)
