"""Single-instrument signal generators.

Each function maps a close-price Series to a target position in [-1, 1]
(or [0, 1] when ``long_only``) decided at the close of each bar.
"""

import numpy as np
import pandas as pd

from qtap.indicators.technical import sma, rsi, bollinger_bands


def ma_crossover(close, fast=20, slow=100, long_only=True):
    """Trend following: long when the fast MA is above the slow MA."""
    fast_ma, slow_ma = sma(close, fast), sma(close, slow)
    pos = pd.Series(np.where(fast_ma > slow_ma, 1.0, 0.0 if long_only else -1.0), close.index)
    return pos.where(slow_ma.notna(), 0.0)


def time_series_momentum(close, lookback=126, vol_window=63, target_vol=0.15, long_only=False):
    """Moskowitz-Ooi-Pedersen style TSMOM with volatility targeting."""
    past_ret = close.pct_change(lookback)
    direction = np.sign(past_ret)
    if long_only:
        direction = direction.clip(lower=0)
    realised_vol = close.pct_change().rolling(vol_window).std() * np.sqrt(252)
    size = (target_vol / realised_vol).clip(upper=1.0)
    return (direction * size).fillna(0.0)


def rsi_reversion(close, window=14, lower=30, upper=70, exit_level=50, long_only=True):
    """Mean reversion: buy oversold RSI, exit when RSI reverts to ``exit_level``."""
    values = rsi(close, window).to_numpy()
    pos = np.zeros(len(values))
    state = 0.0
    for i, v in enumerate(values):
        if np.isnan(v):
            pos[i] = 0.0
            continue
        if state == 0:
            if v < lower:
                state = 1.0
            elif v > upper and not long_only:
                state = -1.0
        elif state > 0 and v >= exit_level:
            state = 0.0
        elif state < 0 and v <= exit_level:
            state = 0.0
        pos[i] = state
    return pd.Series(pos, close.index)


def bollinger_reversion(close, window=20, n_std=2.0, long_only=True):
    """Buy below the lower band, exit at the middle band."""
    mid, upper, lower = bollinger_bands(close, window, n_std)
    pos = np.zeros(len(close))
    state = 0.0
    for i in range(len(close)):
        c, m, u, lo = close.iat[i], mid.iat[i], upper.iat[i], lower.iat[i]
        if np.isnan(m):
            continue
        if state == 0:
            if c < lo:
                state = 1.0
            elif c > u and not long_only:
                state = -1.0
        elif (state > 0 and c >= m) or (state < 0 and c <= m):
            state = 0.0
        pos[i] = state
    return pd.Series(pos, close.index)


STRATEGIES = {
    "ma_crossover": ma_crossover,
    "tsmom": time_series_momentum,
    "rsi_reversion": rsi_reversion,
    "bollinger_reversion": bollinger_reversion,
}
