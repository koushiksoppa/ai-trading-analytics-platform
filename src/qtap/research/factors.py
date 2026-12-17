"""Cross-sectional alpha factors built from price and volume.

Each factor is a date x ticker DataFrame where a *higher* value is the
expected *higher* forward return (signs are flipped where the economic
effect is negative, e.g. short-term reversal, low volatility).
"""

import numpy as np
import pandas as pd

from qtap.indicators.technical import rsi


def momentum_12_1(close):
    """12-month return skipping the most recent month (Jegadeesh-Titman)."""
    return close.shift(21) / close.shift(252) - 1


def momentum_6_1(close):
    return close.shift(21) / close.shift(126) - 1


def short_term_reversal(close, window=5):
    """Last week's losers tend to bounce (liquidity provision effect)."""
    return -(close / close.shift(window) - 1)


def low_volatility(close, window=63):
    """Low-volatility anomaly: negative of realised volatility."""
    return -close.pct_change().rolling(window).std()


def distance_to_high(close, window=252):
    """George-Hwang 52-week-high momentum: price / rolling max."""
    return close / close.rolling(window).max()


def amihud_illiquidity(close, volume, window=21):
    """Amihud (2002) price impact proxy; illiquid stocks earn a premium."""
    dollar_vol = close * volume
    impact = close.pct_change().abs() / dollar_vol.replace(0, np.nan)
    return np.log(impact.rolling(window).mean() * 1e9)


def volume_shock(close, volume, short=5, long=63):
    """Abnormal volume signed by recent return (attention / information flow)."""
    ratio = volume.rolling(short).mean() / volume.rolling(long).mean()
    direction = np.sign(close.pct_change(short))
    return np.log(ratio) * direction


def rsi_reversion(close, window=14):
    return -(rsi(close, window) - 50)


def compute_factors(close, volume=None) -> dict:
    factors = {
        "momentum_12_1": momentum_12_1(close),
        "momentum_6_1": momentum_6_1(close),
        "short_term_reversal": short_term_reversal(close),
        "low_volatility": low_volatility(close),
        "distance_to_52w_high": distance_to_high(close),
        "rsi_reversion": rsi_reversion(close),
    }
    if volume is not None:
        factors["amihud_illiquidity"] = amihud_illiquidity(close, volume)
        factors["volume_shock"] = volume_shock(close, volume)
    return factors


def cross_sectional_zscore(factor, winsor=3.0):
    """Demean/standardise across tickers each day, then winsorise."""
    mu = factor.mean(axis=1)
    sd = factor.std(axis=1)
    z = factor.sub(mu, axis=0).div(sd.replace(0, np.nan), axis=0)
    return z.clip(-winsor, winsor)


def composite_factor(factors: dict, weights: dict | None = None):
    """Weighted average of z-scored factors (equal weight by default)."""
    weights = weights or {name: 1.0 for name in factors}
    total = sum(abs(w) for w in weights.values())
    combo = None
    for name, w in weights.items():
        z = cross_sectional_zscore(factors[name]).fillna(0) * (w / total)
        combo = z if combo is None else combo + z
    return combo
