"""Single-instrument signal generators.

Each function maps a close-price Series to a target position in [-1, 1]
(or [0, 1] when ``long_only``) decided at the close of each bar.
"""

import numpy as np
import pandas as pd

from qtap.indicators.technical import bollinger_bands, moving_average, rsi, sma, validate_period


def ma_crossover(close, fast=20, slow=100, long_only=True):
    """SMA crossover (state-based): long while the fast SMA is above the slow SMA.

    Both averages are simple moving averages. State-based means the position
    follows the current regime, so it is long from the first bar where both
    SMAs exist if the fast one is already above. Use ``ma_cross`` for
    configurable SMA/EMA types with entries only on an actual crossover.
    """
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


def validate_ma_periods(fast, slow) -> tuple[int, int]:
    """Positive integer periods with fast < slow (a conventional crossover)."""
    fast, slow = validate_period(fast, "fast period"), validate_period(slow, "slow period")
    if fast >= slow:
        raise ValueError(f"fast period ({fast}) must be smaller than slow period ({slow})")
    return fast, slow


def crossover_events(fast_ma, slow_ma):
    """+1 where fast crosses above slow, -1 where it crosses below, else 0.

    A cross at bar t compares bar t with bar t-1 only (both averages must exist on
    both bars), so it uses no future data. Touching (equal) and moving back is not
    a cross; equal on t-1 then strictly above on t is.
    """
    diff, prev = fast_ma - slow_ma, (fast_ma - slow_ma).shift(1)
    valid = diff.notna() & prev.notna()
    up = valid & (diff > 0) & (prev <= 0)
    down = valid & (diff < 0) & (prev >= 0)
    return pd.Series(np.where(up, 1, np.where(down, -1, 0)), fast_ma.index)


def ma_cross(close, fast=20, slow=50, fast_type="sma", slow_type="sma", long_only=True):
    """Moving-average crossover with independent SMA/EMA types (event-based).

    BUY when the fast MA crosses above the slow MA; SELL when it crosses below.
    Long-only: SELL closes the position (flat). Otherwise SELL reverses to short.
    The position is flat until the first crossover, even if the fast MA is already
    above the slow MA when both first exist (unlike the state-based ``ma_crossover``).
    The signal is decided at the close of the crossover bar; the backtest engine
    executes it on the next bar.
    """
    fast, slow = validate_ma_periods(fast, slow)
    events = crossover_events(moving_average(close, fast, fast_type), moving_average(close, slow, slow_type))
    state = events.replace(0, np.nan).replace(-1, 0.0 if long_only else -1.0).ffill()
    return state.fillna(0.0).astype(float)


def price_ma(close, period=50, ma_type="sma", long_only=True):
    """Single moving average: long while the price closes above its MA.

    Rule: at each close, position = 1 if price > MA, else 0 (or -1 when
    ``long_only`` is False). Price equal to the MA counts as below. Flat until the
    MA exists. Decided at the close and executed on the next bar by the engine.
    """
    ma = moving_average(close, period, ma_type)
    pos = pd.Series(np.where(close > ma, 1.0, 0.0 if long_only else -1.0), close.index)
    return pos.where(ma.notna(), 0.0)


STRATEGY_LABELS = {
    "ma_crossover": "SMA crossover (state-based)",
    "ma_cross": "MA crossover (SMA/EMA, on crosses)",
    "price_ma": "Price vs moving average",
    "tsmom": "Time-series momentum",
    "rsi_reversion": "RSI mean reversion",
    "bollinger_reversion": "Bollinger mean reversion",
}


STRATEGIES = {
    "ma_crossover": ma_crossover,
    "ma_cross": ma_cross,
    "price_ma": price_ma,
    "tsmom": time_series_momentum,
    "rsi_reversion": rsi_reversion,
    "bollinger_reversion": bollinger_reversion,
}
