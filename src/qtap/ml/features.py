"""Feature engineering for cross-sectional return prediction.

Features are computed per stock from information available at the close
of day t. The label is whether the stock's forward ``horizon``-day return
beats the cross-sectional median, which removes the market direction and
leaves a pure stock-selection problem.
"""

import numpy as np
import pandas as pd

from qtap.indicators.technical import rsi, macd, bollinger_bands


def _stack(name, frame):
    return frame.stack(future_stack=True).rename(name)


def build_features(close, volume, benchmark=None):
    rets = close.pct_change()
    feats = {
        "ret_1d": rets,
        "ret_5d": close.pct_change(5),
        "ret_21d": close.pct_change(21),
        "ret_63d": close.pct_change(63),
        "mom_12_1": close.shift(21) / close.shift(252) - 1,
        "vol_21d": rets.rolling(21).std(),
        "vol_63d": rets.rolling(63).std(),
        "vol_ratio": rets.rolling(21).std() / rets.rolling(63).std(),
        "rsi_14": rsi(close, 14),
        "macd_hist_norm": macd(close)[2] / close,
        "dist_52w_high": close / close.rolling(252).max(),
        "dist_sma_50": close / close.rolling(50).mean() - 1,
        "volume_z": (volume - volume.rolling(63).mean()) / volume.rolling(63).std(),
        "turnover_trend": np.log(volume.rolling(5).mean() / volume.rolling(63).mean()),
    }
    mid, upper, lower = bollinger_bands(close)
    feats["bb_pct_b"] = (close - lower) / (upper - lower)

    if benchmark is not None:
        b = benchmark.pct_change()
        feats["beta_63d"] = rets.rolling(63).cov(b).div(b.rolling(63).var(), axis=0)
        feats["rel_strength_21d"] = close.pct_change(21).sub(benchmark.pct_change(21), axis=0)

    # cross-sectional ranks make features comparable across regimes
    ranked = {f"{k}_xs": v.rank(axis=1, pct=True) for k, v in feats.items()
              if k in ("ret_5d", "ret_21d", "mom_12_1", "vol_63d", "volume_z")}
    feats.update(ranked)

    return pd.concat([_stack(k, v) for k, v in feats.items()], axis=1)


def build_labels(close, horizon=5):
    fwd = close.shift(-horizon) / close - 1
    beats_median = fwd.gt(fwd.median(axis=1), axis=0).astype(float).where(fwd.notna())
    return _stack("label", beats_median), _stack("fwd_return", fwd)


def make_dataset(close, volume, benchmark=None, horizon=5):
    X = build_features(close, volume, benchmark)
    y, fwd = build_labels(close, horizon)
    data = X.join(y).join(fwd).replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=["label"])
    data = data.dropna(thresh=int(X.shape[1] * 0.8))
    data.index.names = ["Date", "Ticker"]
    return data
