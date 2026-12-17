"""Market-behaviour analytics for a single instrument.

Everything here describes *what happened* in historical data; nothing
forecasts. Rolling statistics used to flag unusual moves are computed on
the window *before* each bar (shifted by one), so a day is judged against
information that was available at the time.
"""

import numpy as np
import pandas as pd

from qtap.analytics.risk import annualized_volatility, max_drawdown
from qtap.analytics.trend import analyze_trend
from qtap.config import TRADING_DAYS
from qtap.indicators.technical import add_all_indicators


def log_returns(prices):
    """Continuously compounded returns ln(P_t / P_{t-1})."""
    return np.log(prices / prices.shift(1)).dropna(how="all")


def rolling_volatility(returns, window=21, periods=TRADING_DAYS):
    """Annualised rolling standard deviation of returns."""
    return returns.rolling(window, min_periods=window).std() * np.sqrt(periods)


def unusual_moves(ohlcv: pd.DataFrame, z_threshold=3.0, volume_ratio=3.0, window=63) -> pd.DataFrame:
    """Flag days with an outsized return or volume relative to the trailing window.

    A return is unusual when |r_t - mean| / std exceeds ``z_threshold``, where
    mean and std come from the ``window`` bars ending at t-1. Volume is unusual
    when it exceeds ``volume_ratio`` x the trailing median volume.
    """
    rets = ohlcv["Close"].pct_change()
    mu = rets.rolling(window, min_periods=window).mean().shift(1)
    sd = rets.rolling(window, min_periods=window).std().shift(1)
    z = (rets - mu) / sd

    out = pd.DataFrame({"return": rets, "return_z": z})
    flags = z.abs() > z_threshold
    if "Volume" in ohlcv and ohlcv["Volume"].notna().any():
        med = ohlcv["Volume"].rolling(window, min_periods=window).median().shift(1)
        out["volume_ratio"] = ohlcv["Volume"] / med.replace(0, np.nan)
        flags |= out["volume_ratio"] > volume_ratio
    return out[flags.fillna(False)].dropna(subset=["return_z"])


def _period_return(close, days):
    if len(close) <= days:
        return np.nan
    return close.iloc[-1] / close.iloc[-1 - days] - 1


def market_overview(ohlcv: pd.DataFrame, ticker: str = "asset") -> dict:
    """Snapshot of the latest market state for one instrument.

    Expects at least ~1 year of daily OHLCV for the long-horizon fields;
    shorter histories return NaN for what cannot be computed.
    """
    data = add_all_indicators(ohlcv)
    close = data["Close"]
    rets = close.pct_change().dropna()
    last_year = rets.iloc[-TRADING_DAYS:]
    window_52w = close.iloc[-TRADING_DAYS:]

    vol_21 = rolling_volatility(rets, 21).iloc[-1] if len(rets) >= 21 else np.nan
    vol_1y = annualized_volatility(last_year)
    moves = unusual_moves(ohlcv.iloc[-(TRADING_DAYS + 63):])
    recent_moves = moves.loc[moves.index >= close.index[max(0, len(close) - 63)]]

    trend = analyze_trend(data)
    return {
        "ticker": ticker,
        "as_of": close.index[-1].date().isoformat(),
        "observations": int(len(close)),
        "last_close": float(close.iloc[-1]),
        "return_1m": _period_return(close, 21),
        "return_3m": _period_return(close, 63),
        "return_1y": _period_return(close, TRADING_DAYS),
        "high_52w": float(window_52w.max()),
        "low_52w": float(window_52w.min()),
        "pct_below_52w_high": float(close.iloc[-1] / window_52w.max() - 1),
        "rsi_14": trend["RSI"],
        "trend_label": trend["Trend"],
        "long_term_regime": trend["Long-term Regime"],
        "volatility_21d_ann": vol_21,
        "volatility_1y_ann": vol_1y,
        "volatility_regime": (
            None if np.isnan(vol_21) or np.isnan(vol_1y)
            else "ELEVATED" if vol_21 > 1.25 * vol_1y
            else "SUBDUED" if vol_21 < 0.75 * vol_1y
            else "NORMAL"
        ),
        "max_drawdown_1y": max_drawdown(last_year),
        "unusual_moves_3m": int(len(recent_moves)),
        "largest_move_3m": (
            None if recent_moves.empty else {
                "date": recent_moves["return"].abs().idxmax().date().isoformat(),
                "return": float(recent_moves.loc[recent_moves["return"].abs().idxmax(), "return"]),
            }
        ),
    }
