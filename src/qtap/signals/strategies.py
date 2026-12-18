"""Equity & technical strategy families for the rule engine.

Every strategy is ``fn(bars, params) -> SignalResult`` and declares a parameter
schema (type, default, bounds, choices, help) that the UI and API use to build
forms and validate input. Signals are decided at each close; fills happen in
the backtest engine according to the chosen execution model.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qtap.indicators.technical import moving_average, validate_period
from qtap.signals import conditions as C
from qtap.signals import indicators as I
from qtap.signals.engine import RiskRule, SignalResult, simulate


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    kind: str                      # int | float | choice | bool | ma_list | conditions
    default: object
    min: float | None = None
    max: float | None = None
    choices: tuple = ()
    help: str = ""


COMMON = [
    Param("mode", "Positions", "choice", "long_only", choices=("long_only", "long_short", "short_only"),
          help="Long-only exits to cash on SELL; long/short reverses; short-only trades the short side only."),
    Param("price_source", "Price source", "choice", "close", choices=I.PRICE_SOURCES,
          help="Series the indicators are computed on. Trades are valued at the close (or next open)."),
    Param("stop_kind", "Stop-loss type", "choice", "none", choices=("none", "percent", "atr")),
    Param("stop_value", "Stop-loss (% or x ATR)", "float", 5.0, 0.1, 100.0),
    Param("target_kind", "Take-profit type", "choice", "none", choices=("none", "percent", "atr")),
    Param("target_value", "Take-profit (% or x ATR)", "float", 10.0, 0.1, 500.0),
    Param("atr_period", "ATR period (for ATR stops)", "int", 14, 2, 200),
]


def _risk(p):
    return RiskRule(p["stop_kind"], float(p["stop_value"])), RiskRule(p["target_kind"], float(p["target_value"]))


def _finish(bars, src, p, el, xl, es, xs, indicators, subpanels=None, block=None, notes=None) -> SignalResult:
    stop, target = _risk(p)
    atr = I.atr(bars, p["atr_period"]) if "atr" in (stop.kind, target.kind) else None
    pos, events = simulate(bars["Close"], el, xl, es, xs, p["mode"], stop, target, atr, block)
    return SignalResult(pos, events, indicators, subpanels or {}, notes or [])


# ------------------------------------------------------------------ moving averages
def _ref(name: str, src: pd.Series, mas: dict) -> pd.Series:
    if name.lower() == "price":
        return src
    if name not in mas:
        raise ValueError(f"condition refers to {name!r}, which is not in the moving-average list {sorted(mas)}")
    return mas[name]


def ma_rules(bars, p) -> SignalResult:
    """Any number of SMA/EMA lines; entry = AND of conditions; exit = AND of exit conditions."""
    src = I.price(bars, p["price_source"])
    mas = {}
    for m in p["mas"]:
        label = I.ma_label(m["type"], m["period"])
        mas[label] = moving_average(src, m["period"], m["type"])
    idx = src.index

    def build(conds):
        return C.all_of([C.evaluate(c["op"], _ref(c["left"], src, mas), _ref(c["right"], src, mas), idx)
                         for c in conds], idx)

    if not p["entry"]:
        raise ValueError("add at least one entry condition")
    if not any(C.is_event(c["op"]) for c in p["entry"]) and not p.get("allow_state_entry", False):
        raise ValueError("entry needs at least one crossover event (or enable 'state-based entry')")
    el = build(p["entry"])
    xl = build(p["exit"]) if p["exit"] else None
    # short side mirrors the rules (cross_above <-> cross_below, above <-> below)
    flip = {"cross_above": "cross_below", "cross_below": "cross_above", "above": "below", "below": "above"}
    es = build([{**c, "op": flip[c["op"]]} for c in p["entry"]])
    xs = build([{**c, "op": flip[c["op"]]} for c in p["exit"]]) if p["exit"] else None
    shown = {k: v for k, v in mas.items() if k in set(p.get("visible", list(mas)))}
    return _finish(bars, src, p, el, xl, es, xs, shown)


MA_DEFAULT = {
    "mas": [{"type": "ema", "period": 9}, {"type": "ema", "period": 21}, {"type": "sma", "period": 200}],
    "entry": [{"op": "cross_above", "left": "EMA 9", "right": "EMA 21"},
              {"op": "above", "left": "price", "right": "SMA 200"}],
    "exit": [{"op": "cross_below", "left": "EMA 9", "right": "EMA 21"}],
}


# ------------------------------------------------------------------ Bollinger Bands
def bollinger_reversion(bars, p) -> SignalResult:
    src = I.price(bars, p["price_source"])
    bb = I.bollinger(src, p["period"], float(p["k"]), p["ma_type"])
    lo, up, mid, z = bb["lower"], bb["upper"], bb["middle"], bb["zscore"]
    close, idx = bars["Close"], src.index
    mode = p["entry_rule"]
    if mode == "touch":
        el = (bars["Low"] <= lo).fillna(False)
        es = (bars["High"] >= up).fillna(False)
    elif mode == "close_outside":
        el, es = C.below(close, lo, idx), C.above(close, up, idx)
    elif mode == "reentry":
        el, es = C.cross_above(close, lo, idx), C.cross_below(close, up, idx)
    else:
        raise ValueError("entry rule must be touch, close_outside or reentry")
    ex = p["exit_rule"]
    if ex == "middle":
        xl, xs = C.above(close, mid, idx) | (close == mid), C.below(close, mid, idx) | (close == mid)
    elif ex == "opposite":
        xl, xs = C.above(close, up, idx), C.below(close, lo, idx)
    elif ex == "zscore":
        xl, xs = (z >= -float(p["exit_z"])).fillna(False), (z <= float(p["exit_z"])).fillna(False)
    else:
        raise ValueError("exit rule must be middle, opposite or zscore")
    label = f"{p['ma_type'].upper()} {p['period']}, {float(p['k']):g} SD"
    return _finish(bars, src, p, el, xl, es, xs,
                   {f"Middle ({label})": mid, "Upper band": up, "Lower band": lo},
                   {"Z-score": {"series": {"z-score": z}, "levels": [-float(p["k"]), 0, float(p["k"])]}})


# ------------------------------------------------------------------ z-score mean reversion
def zscore_reversion(bars, p) -> SignalResult:
    src = I.price(bars, p["price_source"])
    z = I.zscore(src, p["window"])
    e, x, s = float(p["entry_z"]), float(p["exit_z"]), float(p["stop_z"])
    if not (0 <= x < e < s):
        raise ValueError("thresholds must satisfy 0 <= exit < entry < stop")
    idx = src.index
    el, es = C.cross_below(z, -e, idx), C.cross_above(z, e, idx)
    xl, xs = (z >= -x).fillna(False), (z <= x).fillna(False)
    # a stop is a z-score blow-out beyond the stop band; re-entry waits until |z| is back inside the entry band
    stop_l, stop_s = (z <= -s).fillna(False), (z >= s).fillna(False)
    stop, target = _risk(p)
    atr = I.atr(bars, p["atr_period"]) if "atr" in (stop.kind, target.kind) else None
    pos, events = simulate(bars["Close"], el, xl | stop_l, es, xs | stop_s, p["mode"], stop, target, atr,
                           _stop_block(z, e, s))
    for ev in events:
        zt = z.get(ev["date"], np.nan)
        if ev["reason"] == "exit_signal" and np.isfinite(zt) and abs(zt) >= s:
            ev["reason"] = "zscore_stop"
    return SignalResult(pos, events, {f"Rolling mean ({p['window']})": src.rolling(int(p["window"])).mean()},
                        {"Z-score": {"series": {"z-score": z}, "levels": [-s, -e, -x, x, e, s]}})


def _stop_block(z: pd.Series, e: float, s: float) -> pd.Series:
    """After |z| breaches the stop level, block entries until |z| returns inside the entry band."""
    blocked, out = False, []
    for v in z.to_numpy():
        if np.isfinite(v) and abs(v) >= s:
            blocked = True
        elif np.isfinite(v) and abs(v) < e:
            blocked = False
        out.append(blocked)
    return pd.Series(out, z.index)


# ------------------------------------------------------------------ RSI
def rsi_strategy(bars, p) -> SignalResult:
    src = I.price(bars, p["price_source"])
    r = I.rsi(src, p["period"])
    lo, hi, mid = float(p["oversold"]), float(p["overbought"]), float(p["exit_level"])
    if not (0 < lo < mid < hi < 100):
        raise ValueError("RSI levels must satisfy 0 < oversold < exit level < overbought < 100")
    idx = src.index
    if p["style"] == "reversion":
        el, es = C.cross_above(r, lo, idx), C.cross_below(r, hi, idx)        # recovering from extremes
        xl, xs = (r >= mid).fillna(False), (r <= mid).fillna(False)
    elif p["style"] == "momentum":
        el, es = C.cross_above(r, hi, idx), C.cross_below(r, lo, idx)        # strength continuation
        xl, xs = C.cross_below(r, mid, idx), C.cross_above(r, mid, idx)
    else:
        raise ValueError("style must be reversion or momentum")
    return _finish(bars, src, p, el, xl, es, xs, {},
                   {f"RSI ({p['period']})": {"series": {"RSI": r}, "levels": [lo, mid, hi], "range": [0, 100]}})


# ------------------------------------------------------------------ MACD
def macd_strategy(bars, p) -> SignalResult:
    src = I.price(bars, p["price_source"])
    m = I.macd(src, p["fast"], p["slow"], p["signal"])
    idx = src.index
    el, es = C.cross_above(m["macd"], m["signal"], idx), C.cross_below(m["macd"], m["signal"], idx)
    if p["zero_filter"]:
        el &= (m["macd"] > 0).fillna(False)
        es &= (m["macd"] < 0).fillna(False)
    xl, xs = C.cross_below(m["macd"], m["signal"], idx), C.cross_above(m["macd"], m["signal"], idx)
    return _finish(bars, src, p, el, xl, es, xs, {},
                   {f"MACD ({p['fast']},{p['slow']},{p['signal']})":
                    {"series": {"MACD": m["macd"], "Signal": m["signal"]}, "bars": m["histogram"], "levels": [0]}})


# ------------------------------------------------------------------ momentum
def momentum_strategy(bars, p) -> SignalResult:
    src = I.price(bars, p["price_source"])
    roc = I.rate_of_change(src, p["lookback"])
    thr, ex = float(p["entry_pct"]) / 100, float(p["exit_pct"]) / 100
    if ex > thr:
        raise ValueError("exit threshold must not exceed the entry threshold")
    idx = src.index
    el, xl = C.cross_above(roc, thr, idx), C.cross_below(roc, ex, idx)
    es, xs = C.cross_below(roc, -thr, idx), C.cross_above(roc, -ex, idx)
    return _finish(bars, src, p, el, xl, es, xs, {},
                   {f"Rate of change ({p['lookback']} bars)": {"series": {"ROC": roc}, "levels": [-thr, 0, thr],
                                                               "percent": True}})


# ------------------------------------------------------------------ breakout
def donchian_breakout(bars, p) -> SignalResult:
    src = bars["Close"]
    ent, ext = I.donchian(bars, p["entry_n"]), I.donchian(bars, p["exit_n"])
    if int(p["exit_n"]) > int(p["entry_n"]):
        raise ValueError("exit channel should not be longer than the entry channel")
    idx = src.index
    el, es = C.above(src, ent["upper"], idx), C.below(src, ent["lower"], idx)
    xl, xs = C.below(src, ext["lower"], idx), C.above(src, ext["upper"], idx)
    return _finish(bars, src, p, el, xl, es, xs,
                   {f"{p['entry_n']}-bar high": ent["upper"], f"{p['entry_n']}-bar low": ent["lower"],
                    f"{p['exit_n']}-bar exit low": ext["lower"]})


# ------------------------------------------------------------------ volatility
def volatility_breakout(bars, p) -> SignalResult:
    """Keltner-style: enter when the close escapes EMA(n) +/- k x ATR; exit back at the EMA."""
    src = I.price(bars, p["price_source"])
    mid = moving_average(src, p["period"], "ema")
    a = I.atr(bars, p["atr_window"])
    k = float(p["k"])
    up, lo = mid + k * a, mid - k * a
    idx = src.index
    close = bars["Close"]
    el, es = C.cross_above(close, up, idx), C.cross_below(close, lo, idx)
    xl, xs = C.cross_below(close, mid, idx), C.cross_above(close, mid, idx)
    return _finish(bars, src, p, el, xl, es, xs,
                   {f"EMA {p['period']}": mid, f"Upper (+{k:g} ATR)": up, f"Lower (-{k:g} ATR)": lo})


def trend_vol_target(bars, p) -> SignalResult:
    """Trend following: long while price is above its SMA (state rule, by design);
    position scaled by target volatility / realised volatility in the runner."""
    src = I.price(bars, p["price_source"])
    sma = moving_average(src, p["period"], "sma")
    idx = src.index
    el, xl = C.above(src, sma, idx), C.below(src, sma, idx)
    es, xs = C.below(src, sma, idx), C.above(src, sma, idx)
    res = _finish(bars, src, p, el, xl, es, xs, {f"SMA {p['period']}": sma})
    res.notes.append("State-based rule: the position follows price vs SMA on every bar, not only on crossings.")
    return res


@dataclass(frozen=True)
class EquityStrategy:
    key: str
    name: str
    fn: object
    params: tuple
    sizing_default: str = "fixed_fraction"


def _p(*extra):
    return tuple(extra) + tuple(COMMON)


EQUITY_STRATEGIES = {s.key: s for s in [
    EquityStrategy("ma_rules", "Moving-average rules (SMA/EMA)", ma_rules, _p(
        Param("mas", "Moving averages", "ma_list", MA_DEFAULT["mas"]),
        Param("entry", "Entry conditions (all must hold)", "conditions", MA_DEFAULT["entry"]),
        Param("exit", "Exit conditions (all must hold)", "conditions", MA_DEFAULT["exit"]),
        Param("allow_state_entry", "Allow state-based entry", "bool", False,
              help="Off: entries need at least one crossover event. On: a pure above/below rule may enter."))),
    EquityStrategy("bollinger_reversion", "Bollinger Band mean reversion", bollinger_reversion, _p(
        Param("period", "Band period", "int", 20, 2, 400),
        Param("ma_type", "Middle band type", "choice", "sma", choices=("sma", "ema")),
        Param("k", "Standard deviations", "float", 2.0, 0.25, 6.0, help="Common: 1, 1.5, 2, 2.5, 3."),
        Param("entry_rule", "Entry rule", "choice", "reentry", choices=("touch", "close_outside", "reentry"),
              help="touch: low/high reaches the band; close_outside: close beyond the band; "
                   "reentry: close crosses back inside the band."),
        Param("exit_rule", "Exit rule", "choice", "middle", choices=("middle", "opposite", "zscore")),
        Param("exit_z", "Exit z-score (zscore exit)", "float", 0.0, 0.0, 5.0))),
    EquityStrategy("zscore_reversion", "Z-score mean reversion", zscore_reversion, _p(
        Param("window", "Rolling window", "int", 20, 2, 400),
        Param("entry_z", "Entry |z|", "float", 2.0, 0.1, 10.0),
        Param("exit_z", "Exit |z|", "float", 0.5, 0.0, 10.0),
        Param("stop_z", "Stop |z|", "float", 3.5, 0.2, 20.0))),
    EquityStrategy("rsi", "RSI reversion / momentum", rsi_strategy, _p(
        Param("period", "RSI period", "int", 14, 2, 200),
        Param("style", "Style", "choice", "reversion", choices=("reversion", "momentum")),
        Param("oversold", "Oversold level", "float", 30.0, 1.0, 99.0),
        Param("exit_level", "Exit / mid level", "float", 50.0, 1.0, 99.0),
        Param("overbought", "Overbought level", "float", 70.0, 1.0, 99.0))),
    EquityStrategy("macd", "MACD crossover", macd_strategy, _p(
        Param("fast", "Fast EMA", "int", 12, 2, 200), Param("slow", "Slow EMA", "int", 26, 3, 400),
        Param("signal", "Signal EMA", "int", 9, 2, 100),
        Param("zero_filter", "Only long above zero / short below zero", "bool", False))),
    EquityStrategy("momentum", "Time-series momentum (rate of change)", momentum_strategy, _p(
        Param("lookback", "Lookback (bars)", "int", 126, 2, 756),
        Param("entry_pct", "Entry threshold (%)", "float", 5.0, 0.0, 200.0),
        Param("exit_pct", "Exit threshold (%)", "float", 0.0, -100.0, 200.0))),
    EquityStrategy("donchian_breakout", "Channel breakout (Donchian)", donchian_breakout, _p(
        Param("entry_n", "Entry channel (bars)", "int", 55, 2, 400),
        Param("exit_n", "Exit channel (bars)", "int", 20, 2, 400))),
    EquityStrategy("volatility_breakout", "Volatility breakout (ATR channel)", volatility_breakout, _p(
        Param("period", "EMA period", "int", 20, 2, 400), Param("atr_window", "ATR window", "int", 14, 2, 200),
        Param("k", "ATR multiple", "float", 2.0, 0.25, 10.0))),
    EquityStrategy("trend_vol_target", "Trend following with volatility targeting", trend_vol_target, _p(
        Param("period", "Trend SMA period", "int", 100, 2, 400)), sizing_default="vol_target"),
]}


def defaults(key: str) -> dict:
    s = EQUITY_STRATEGIES[key]
    return {p.name: p.default for p in s.params}


def validate_params(key: str, params: dict) -> dict:
    """Merge with defaults and check bounds/choices; unknown keys are rejected."""
    if key not in EQUITY_STRATEGIES:
        raise ValueError(f"unknown strategy {key!r}; choose from {sorted(EQUITY_STRATEGIES)}")
    spec = {p.name: p for p in EQUITY_STRATEGIES[key].params}
    unknown = set(params) - set(spec) - {"visible"}
    if unknown:
        raise ValueError(f"{key} does not accept {sorted(unknown)}")
    out = defaults(key) | dict(params)
    for name, p in spec.items():
        v = out[name]
        if p.kind == "int":
            if isinstance(v, bool) or not float(v).is_integer():
                raise ValueError(f"{p.label} must be a whole number")
            v = int(v)
        elif p.kind == "float":
            v = float(v)
            if not np.isfinite(v):
                raise ValueError(f"{p.label} must be a finite number")
        elif p.kind == "bool":
            v = bool(v)
        elif p.kind == "choice" and v not in p.choices:
            raise ValueError(f"{p.label} must be one of {list(p.choices)}")
        elif p.kind == "ma_list":
            if not v:
                raise ValueError("add at least one moving average")
            v = [{"type": str(m["type"]).lower(), "period": validate_period(m["period"])} for m in v]
            labels = [I.ma_label(m["type"], m["period"]) for m in v]
            if len(set(labels)) != len(labels):
                raise ValueError("duplicate moving averages in the list")
        elif p.kind == "conditions":
            v = [dict(c) for c in v]
            for c in v:
                if c.get("op") not in C.OPERATORS:
                    raise ValueError(f"condition operator must be one of {list(C.OPERATORS)}")
        if p.kind in ("int", "float") and ((p.min is not None and v < p.min) or (p.max is not None and v > p.max)):
            raise ValueError(f"{p.label} must be between {p.min:g} and {p.max:g}")
        out[name] = v
    return out


def generate(key: str, bars: pd.DataFrame, params: dict) -> SignalResult:
    return EQUITY_STRATEGIES[key].fn(bars, validate_params(key, params))
