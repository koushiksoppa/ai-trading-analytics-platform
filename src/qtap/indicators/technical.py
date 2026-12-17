"""Technical indicators.

All functions accept a Series *or* a DataFrame of prices (one column per
ticker) and are fully vectorised, so the same code is reused for single
stock analysis and for cross-sectional factor construction.
"""

import pandas as pd


def sma(close, window=20):
    """Simple moving average."""
    return close.rolling(window, min_periods=window).mean()


def ema(close, window=20):
    """Exponential moving average (span convention)."""
    return close.ewm(span=window, adjust=False, min_periods=window).mean()


MA_TYPES = ("sma", "ema")


def validate_period(period, name="period") -> int:
    """A moving-average period must be a positive integer (bools and 14.5 are rejected)."""
    if isinstance(period, bool) or not float(period).is_integer() or int(period) < 1:
        raise ValueError(f"{name} must be a positive integer, got {period!r}")
    return int(period)


def moving_average(close, period, ma_type="sma"):
    """SMA or EMA of ``close`` (Series or DataFrame); NaN until ``period`` bars exist."""
    ma_type = str(ma_type).lower()
    if ma_type not in MA_TYPES:
        raise ValueError(f"moving-average type must be one of {MA_TYPES}, got {ma_type!r}")
    period = validate_period(period)
    return sma(close, period) if ma_type == "sma" else ema(close, period)


def rsi(close, window=14):
    """Relative Strength Index using Wilder's smoothing (alpha = 1/window)."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()

    rs = avg_gain / avg_loss
    out = 100 - 100 / (1 + rs)
    # no losses in the window -> RSI is 100 by definition
    return out.where(avg_loss != 0, 100.0).where(avg_gain.notna())


def macd(close, fast=12, slow=26, signal=9):
    """MACD line, signal line and histogram."""
    macd_line = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line, macd_line - signal_line


def bollinger_bands(close, window=20, n_std=2.0):
    """Middle, upper and lower Bollinger Bands."""
    middle = sma(close, window)
    std = close.rolling(window, min_periods=window).std()
    return middle, middle + n_std * std, middle - n_std * std


def atr(high, low, close, window=14):
    """Average True Range (Wilder)."""
    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return true_range.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()


def add_all_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """Attach the standard indicator set to a single-ticker OHLCV frame."""
    out = data.copy()
    close = out["Close"]

    out["SMA"] = sma(close, 20)
    out["EMA"] = ema(close, 20)
    out["SMA_50"] = sma(close, 50)
    out["SMA_200"] = sma(close, 200)
    out["RSI"] = rsi(close, 14)
    out["MACD"], out["Signal"], out["Histogram"] = macd(close)
    out["BB_Middle"], out["BB_Upper"], out["BB_Lower"] = bollinger_bands(close)
    if {"High", "Low"}.issubset(out.columns):
        out["ATR"] = atr(out["High"], out["Low"], close)
    return out
