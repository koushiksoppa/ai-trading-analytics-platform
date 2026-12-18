"""Position state machine for rule strategies.

Inputs are boolean Series decided at each bar's close (entry/exit for long and
short). Processing is strictly sequential, bar by bar, using only data up to and
including the current bar:

1. If in a position: check the stop-loss, then the take-profit, then the exit
   signal. All are evaluated on the bar's **close** relative to the reference
   price (the close of the signal bar that opened the position). Close-based
   checks never assume an intrabar fill that may not have been available.
2. If flat (or after an exit on this bar): take a new entry if signalled. In
   long/short mode an opposite entry reverses the position.

The resulting position at bar t is a *decision*. The backtest engine fills it at
that close (signal-close) or at the next open (next-open).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MODES = ("long_only", "long_short", "short_only")
RISK_TYPES = ("none", "percent", "atr")


@dataclass
class RiskRule:
    kind: str = "none"         # none | percent | atr
    value: float = 0.0         # percent (e.g. 5 for 5%) or ATR multiple

    def __post_init__(self):
        if self.kind not in RISK_TYPES:
            raise ValueError(f"risk rule must be one of {RISK_TYPES}")
        if self.kind != "none" and not (np.isfinite(self.value) and self.value > 0):
            raise ValueError("stop-loss / take-profit value must be positive")

    def distance(self, ref_price: float, atr_value: float | None) -> float | None:
        if self.kind == "none":
            return None
        if self.kind == "percent":
            return ref_price * self.value / 100
        if atr_value is None or not np.isfinite(atr_value):
            return None
        return self.value * atr_value


@dataclass
class SignalResult:
    position: pd.Series                      # decided position in {-1, 0, 1} at each close
    events: list = field(default_factory=list)  # dicts: date, action, side, reason, price
    indicators: dict = field(default_factory=dict)
    subpanels: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)


def simulate(close: pd.Series, entry_long: pd.Series, exit_long: pd.Series | None = None,
             entry_short: pd.Series | None = None, exit_short: pd.Series | None = None, mode="long_only",
             stop: RiskRule | None = None, target: RiskRule | None = None, atr: pd.Series | None = None,
             block_reentry: pd.Series | None = None) -> tuple[pd.Series, list]:
    """Run the state machine; returns (position series, event list).

    ``block_reentry`` (optional boolean Series) forbids new entries on bars where it
    is true, e.g. z-score strategies that must normalise after a stop.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    idx = close.index
    z = pd.Series(False, idx)

    def arr(s):
        return (s.reindex(idx).fillna(False).astype(bool) if s is not None else z).to_numpy()

    el, xl, es, xs = arr(entry_long), arr(exit_long), arr(entry_short), arr(exit_short)
    blk = arr(block_reentry)
    if mode == "long_only":
        es = np.zeros(len(idx), bool)
    if mode == "short_only":
        el = np.zeros(len(idx), bool)
    stop, target = stop or RiskRule(), target or RiskRule()
    c = close.to_numpy(dtype=float)
    a = atr.reindex(idx).to_numpy(dtype=float) if atr is not None else np.full(len(idx), np.nan)

    pos = np.zeros(len(idx))
    state, ref, stop_d, tgt_d = 0, np.nan, None, None
    events = []

    def log(i, action, side, reason):
        events.append({"date": idx[i], "action": action, "side": side, "reason": reason, "price": float(c[i])})

    for i in range(len(idx)):
        if np.isnan(c[i]):
            pos[i] = state
            continue
        exited = False
        if state != 0:
            move = (c[i] - ref) * state
            if stop_d is not None and move <= -stop_d:
                log(i, "SELL" if state > 0 else "BUY", "LONG" if state > 0 else "SHORT", "stop_loss")
                state, exited = 0, True
            elif tgt_d is not None and move >= tgt_d:
                log(i, "SELL" if state > 0 else "BUY", "LONG" if state > 0 else "SHORT", "take_profit")
                state, exited = 0, True
            elif (state > 0 and xl[i]) or (state < 0 and xs[i]):
                log(i, "SELL" if state > 0 else "BUY", "LONG" if state > 0 else "SHORT", "exit_signal")
                state, exited = 0, True
            elif (state > 0 and es[i]) or (state < 0 and el[i]):
                log(i, "SELL" if state > 0 else "BUY", "LONG" if state > 0 else "SHORT", "reversal")
                state, exited = 0, True
        if state == 0 and not blk[i]:
            new = 1 if el[i] else -1 if es[i] else 0
            # an exit signal on this bar for the same side would immediately close it: skip
            if new == 1 and xl[i] and not exited:
                new = 0
            if new == -1 and xs[i] and not exited:
                new = 0
            if new != 0:
                state, ref = new, c[i]
                stop_d = stop.distance(ref, a[i])
                tgt_d = target.distance(ref, a[i])
                log(i, "BUY" if new > 0 else "SELL", "LONG" if new > 0 else "SHORT", "entry_signal")
        pos[i] = state
    return pd.Series(pos, idx), events
