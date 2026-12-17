"""Factor evaluation: information coefficients, quantile spreads, decay."""

import numpy as np
import pandas as pd


def forward_returns(close, horizon=1):
    """Return from close t to close t+horizon (aligned at t)."""
    return close.shift(-horizon) / close - 1


def information_coefficient(factor, fwd_returns, method="spearman", min_names=10):
    """Daily cross-sectional correlation between factor and forward returns."""
    f, r = factor.align(fwd_returns, join="inner")
    valid = f.notna() & r.notna()
    f, r = f.where(valid), r.where(valid)

    if method == "spearman":
        f, r = f.rank(axis=1), r.rank(axis=1)

    fd = f.sub(f.mean(axis=1), axis=0)
    rd = r.sub(r.mean(axis=1), axis=0)
    num = (fd * rd).sum(axis=1)
    den = np.sqrt((fd**2).sum(axis=1) * (rd**2).sum(axis=1))
    ic = num / den.replace(0, np.nan)
    return ic[valid.sum(axis=1) >= min_names].dropna()


def ic_summary(ic, horizon=1):
    """Mean IC, IC volatility, annualised ICIR and t-stat.

    For overlapping horizons the t-stat is deflated by sqrt(horizon) as a
    simple correction for autocorrelation in the IC series.
    """
    n = len(ic)
    mean, std = ic.mean(), ic.std()
    t_stat = mean / std * np.sqrt(n / horizon) if std > 0 else np.nan
    return pd.Series({
        "Mean IC": mean,
        "IC Std": std,
        "ICIR (ann.)": mean / std * np.sqrt(252 / horizon) if std > 0 else np.nan,
        "t-stat": t_stat,
        "% IC > 0": (ic > 0).mean(),
        "Obs": n,
    })


def quantile_returns(factor, close, n_quantiles=5, horizon=1):
    """Mean forward return of each factor quantile, per date."""
    fwd = forward_returns(close, horizon)
    f, r = factor.align(fwd, join="inner")
    ranks = f.rank(axis=1, pct=True)
    buckets = np.ceil(ranks * n_quantiles).clip(1, n_quantiles)

    out = {}
    for q in range(1, n_quantiles + 1):
        out[f"Q{q}"] = r.where(buckets == q).mean(axis=1)
    qr = pd.DataFrame(out).dropna(how="all")
    qr["Long-Short"] = qr[f"Q{n_quantiles}"] - qr["Q1"]
    return qr


def ic_decay(factor, close, horizons=(1, 5, 10, 21, 63)):
    """How quickly predictive power fades with the holding horizon."""
    rows = {}
    for h in horizons:
        ic = information_coefficient(factor, forward_returns(close, h))
        rows[h] = ic_summary(ic, horizon=h)
    return pd.DataFrame(rows).T.rename_axis("Horizon (days)")


def factor_turnover(factor, n_quantiles=5):
    """Fraction of top-quantile names that change day to day."""
    top = factor.rank(axis=1, pct=True) > 1 - 1 / n_quantiles
    changed = (top != top.shift()).sum(axis=1) / 2
    return (changed / top.sum(axis=1).replace(0, np.nan)).mean()


def long_short_weights(factor, quantile=0.2, long_only=False):
    """Equal-weight top quantile long / bottom quantile short (dollar neutral)."""
    ranks = factor.rank(axis=1, pct=True)
    counts = factor.notna().sum(axis=1)
    longs = (ranks > 1 - quantile).astype(float)
    shorts = (ranks <= quantile).astype(float)

    long_w = longs.div(longs.sum(axis=1).replace(0, np.nan), axis=0)
    if long_only:
        w = long_w
    else:
        short_w = shorts.div(shorts.sum(axis=1).replace(0, np.nan), axis=0)
        w = 0.5 * long_w - 0.5 * short_w
    return w.where(counts >= 10).fillna(0.0)
