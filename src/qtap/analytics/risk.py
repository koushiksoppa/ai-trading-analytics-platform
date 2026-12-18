"""Return and risk analytics.

Every function takes a Series of *periodic simple returns* (daily by
default) so strategy P&L, single stocks and portfolios are measured with
exactly the same code.
"""

import numpy as np
import pandas as pd
from scipy import stats

from qtap.config import TRADING_DAYS, RISK_FREE_RATE


def to_returns(prices):
    return prices.pct_change().dropna(how="all")


def equity_curve(returns, start_value=1.0):
    return start_value * (1 + returns.fillna(0)).cumprod()


def annualized_return(returns, periods=TRADING_DAYS):
    returns = returns.dropna()
    if returns.empty:
        return np.nan
    growth = (1 + returns).prod()
    return growth ** (periods / len(returns)) - 1


def annualized_volatility(returns, periods=TRADING_DAYS):
    return returns.dropna().std() * np.sqrt(periods)


def sharpe_ratio(returns, rf=RISK_FREE_RATE, periods=TRADING_DAYS):
    excess = returns.dropna() - rf / periods
    std = excess.std()
    return np.nan if std == 0 or np.isnan(std) else np.sqrt(periods) * excess.mean() / std


def sortino_ratio(returns, rf=RISK_FREE_RATE, periods=TRADING_DAYS):
    excess = returns.dropna() - rf / periods
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean())
    return np.nan if downside == 0 else np.sqrt(periods) * excess.mean() / downside


def drawdown_series(returns):
    curve = equity_curve(returns)
    return curve / curve.cummax() - 1


def max_drawdown(returns):
    return drawdown_series(returns).min()


def calmar_ratio(returns, periods=TRADING_DAYS):
    mdd = max_drawdown(returns)
    return np.nan if mdd == 0 else annualized_return(returns, periods) / abs(mdd)


def value_at_risk(returns, level=0.95, method="historical"):
    """One-period VaR reported as a positive loss fraction.

    method: 'historical', 'gaussian' or 'cornish-fisher' (skew/kurtosis
    adjusted quantile, better for fat-tailed equity returns).
    """
    r = returns.dropna()
    alpha = 1 - level
    if method == "historical":
        return -np.quantile(r, alpha)

    z = stats.norm.ppf(alpha)
    if method == "cornish-fisher":
        s, k = stats.skew(r), stats.kurtosis(r)  # excess kurtosis
        z = (z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24
             - (2 * z**3 - 5 * z) * s**2 / 36)
    elif method != "gaussian":
        raise ValueError(f"unknown VaR method {method!r}")
    return -(r.mean() + z * r.std())


def conditional_var(returns, level=0.95):
    """Expected shortfall: mean loss beyond the historical VaR."""
    r = returns.dropna()
    cutoff = np.quantile(r, 1 - level)
    return -r[r <= cutoff].mean()


def beta(returns, benchmark_returns):
    df = pd.concat([returns, benchmark_returns], axis=1, sort=True).dropna()
    if len(df) < 2:
        return np.nan
    cov = np.cov(df.iloc[:, 0], df.iloc[:, 1])
    return cov[0, 1] / cov[1, 1]


def information_ratio(returns, benchmark_returns, periods=TRADING_DAYS):
    active = (returns - benchmark_returns).dropna()
    std = active.std()
    return np.nan if not std > 1e-12 else np.sqrt(periods) * active.mean() / std


BAR_LABELS = {TRADING_DAYS: "1d", 52: "1w", 12: "1m"}


def bar_label(periods) -> str:
    """Holding-period label for one bar at ``periods`` bars per year."""
    return BAR_LABELS.get(periods, "1 bar")


def performance_summary(returns, benchmark_returns=None, name=None, periods=TRADING_DAYS) -> pd.Series:
    """Standard tear-sheet statistics for one return stream.

    ``periods`` is the number of bars per year (252 daily, 52 weekly, 12 monthly).
    VaR/CVaR are one-bar measures and are labelled with the bar: "(1d)" for daily
    (the historical keys), "(1w)" weekly, "(1m)" monthly, "(1 bar)" otherwise.
    """
    r = returns.dropna()
    horizon = bar_label(periods)
    out = {
        "CAGR": annualized_return(r, periods),
        "Volatility": annualized_volatility(r, periods),
        "Sharpe": sharpe_ratio(r, periods=periods),
        "Sortino": sortino_ratio(r, periods=periods),
        "Max Drawdown": max_drawdown(r),
        "Calmar": calmar_ratio(r, periods),
        f"VaR 95% ({horizon})": value_at_risk(r, 0.95),
        f"CVaR 95% ({horizon})": conditional_var(r, 0.95),
        "Skew": stats.skew(r),
        "Excess Kurtosis": stats.kurtosis(r),
        "Hit Rate": (r > 0).mean(),
    }
    if benchmark_returns is not None:
        out["Beta"] = beta(r, benchmark_returns)
        out["Info Ratio"] = information_ratio(r, benchmark_returns, periods)
    return pd.Series(out, name=name)
