"""Indicators for rule strategies. Each value at bar t uses data up to and including t."""

import numpy as np
import pandas as pd

from qtap.indicators.technical import atr as _atr
from qtap.indicators.technical import macd as _macd
from qtap.indicators.technical import moving_average, rsi as _rsi, validate_period

PRICE_SOURCES = ("close", "open", "high", "low", "hl2", "hlc3", "ohlc4")
_COLS = {"close": ["Close"], "open": ["Open"], "high": ["High"], "low": ["Low"], "hl2": ["High", "Low"],
         "hlc3": ["High", "Low", "Close"], "ohlc4": ["Open", "High", "Low", "Close"]}


def price(bars: pd.DataFrame, source="close") -> pd.Series:
    if source not in _COLS:
        raise ValueError(f"price source must be one of {PRICE_SOURCES}")
    missing = [c for c in _COLS[source] if c not in bars or bars[c].isna().all()]
    if missing:
        raise ValueError(f"price source '{source}' needs {missing}, which this data lacks")
    return bars[_COLS[source]].mean(axis=1)


def ma_label(ma_type: str, period: int) -> str:
    return f"{str(ma_type).upper()} {int(period)}"


def bollinger(src: pd.Series, period=20, k=2.0, ma_type="sma") -> dict:
    """Middle = SMA/EMA(period); bands = middle +/- k x rolling standard deviation(period)."""
    period = validate_period(period)
    if not (np.isfinite(k) and k > 0):
        raise ValueError("standard-deviation multiplier must be positive")
    mid = moving_average(src, period, ma_type)
    sd = src.rolling(period, min_periods=period).std()
    return {"middle": mid, "upper": mid + k * sd, "lower": mid - k * sd, "zscore": (src - mid) / sd}


def zscore(src: pd.Series, window=20) -> pd.Series:
    window = validate_period(window)
    if window < 2:
        raise ValueError("z-score window must be at least 2")
    m = src.rolling(window, min_periods=window).mean()
    s = src.rolling(window, min_periods=window).std()
    return (src - m) / s


def rsi(src: pd.Series, period=14) -> pd.Series:
    return _rsi(src, validate_period(period))


def macd(src: pd.Series, fast=12, slow=26, signal=9) -> dict:
    fast, slow, signal = (validate_period(p) for p in (fast, slow, signal))
    if fast >= slow:
        raise ValueError(f"MACD fast period ({fast}) must be smaller than slow period ({slow})")
    line, sig, hist = _macd(src, fast, slow, signal)
    return {"macd": line, "signal": sig, "histogram": hist}


def rate_of_change(src: pd.Series, lookback=126) -> pd.Series:
    return src.pct_change(validate_period(lookback))


def donchian(bars: pd.DataFrame, n=20) -> dict:
    """Highest high / lowest low of the *previous* n bars (excludes the current bar),
    so a breakout compares today's close with levels known before today."""
    n = validate_period(n)
    return {"upper": bars["High"].rolling(n, min_periods=n).max().shift(1),
            "lower": bars["Low"].rolling(n, min_periods=n).min().shift(1)}


def atr(bars: pd.DataFrame, n=14) -> pd.Series:
    return _atr(bars["High"], bars["Low"], bars["Close"], validate_period(n))


def realised_vol(src: pd.Series, window=21, periods=252) -> pd.Series:
    return src.pct_change().rolling(validate_period(window)).std() * np.sqrt(periods)


def is_intraday(index: pd.DatetimeIndex) -> bool:
    idx = pd.DatetimeIndex(index)
    return len(idx) > 1 and bool((idx != idx.normalize()).any())


def session_vwap(bars: pd.DataFrame) -> pd.Series:
    """Intraday VWAP that resets every session (cumulative typical price x volume / volume).

    Requires timestamped intraday bars with volume. On daily bars VWAP is not
    meaningful and this raises instead of returning a daily approximation.
    """
    if not is_intraday(bars.index):
        raise ValueError("VWAP needs intraday (timestamped) bars with volume; only daily data is available")
    if "Volume" not in bars or bars["Volume"].fillna(0).le(0).all():
        raise ValueError("VWAP needs traded volume")
    tp = bars[["High", "Low", "Close"]].mean(axis=1)
    day = pd.DatetimeIndex(bars.index).normalize()
    pv = (tp * bars["Volume"]).groupby(day).cumsum()
    v = bars["Volume"].groupby(day).cumsum()
    return pv / v.replace(0, np.nan)
