"""Multi-leg option strategies and exact expiry-payoff analysis.

An expiry payoff is piecewise linear in the underlying price S, with kinks only
at the strikes. Evaluating it at S = 0, at every strike, and along the slope
beyond the highest strike therefore gives max profit, max loss and breakevens
*exactly*. The answer is analytical, not read off a sampled grid.

Leg types: CALL, PUT and FUTURE. A FUTURE leg is a linear position in the
underlying (payoff S - entry). NIFTY/BANKNIFTY options are cash-settled index
options, and the index itself cannot be bought or delivered. Strategies that
"own the underlying" (covered call, protective put, collar, wheel) therefore
need an index future or an index ETF. Here that leg is modelled at the index
level, as a proxy that ignores futures basis, carry and ETF tracking error.

Multi-expiry strategies (calendars, diagonals) have a back-month leg that is
still alive at the front expiry. Their payoff at that date depends on a model
value (Black-Scholes with an assumed volatility), so ``analyze`` refuses them
and ``analyze_multi_expiry`` returns model-based estimates instead.

Conventions: premiums and payoffs are in index points per unit of the
underlying. Rupee values = points x lot size x lots. ``side`` is +1 for long
(bought) and -1 for short (written).
"""

import math
from dataclasses import dataclass, field

import numpy as np

from qtap.options.contracts import normalise_option_type
from qtap.options.pricing import price_grid

FUTURE = "FUTURE"


def leg_type(value) -> str:
    v = str(value).strip().upper()
    return FUTURE if v in ("FUT", "FUTURE", "FUTURES", "UNDERLYING") else normalise_option_type(v)


@dataclass(frozen=True)
class Leg:
    option_type: str
    strike: float        # option strike, or entry price for a FUTURE leg
    side: int            # +1 long, -1 short
    premium: float       # entry premium in points (per unit); 0 for FUTURE legs
    lots: int = 1
    expiry: object = None
    slot: str = "front"  # front | back (multi-expiry strategies)

    def __post_init__(self):
        object.__setattr__(self, "option_type", leg_type(self.option_type))
        if self.side not in (1, -1):
            raise ValueError("side must be +1 (long) or -1 (short)")
        if not (self.strike > 0 and math.isfinite(self.strike)):
            raise ValueError("strike must be positive")
        if not (self.premium >= 0 and math.isfinite(self.premium)):
            raise ValueError("premium must be >= 0")
        if self.lots < 1:
            raise ValueError("lots must be >= 1")
        if self.slot not in ("front", "back"):
            raise ValueError("slot must be 'front' or 'back'")

    def intrinsic(self, S):
        S = np.asarray(S, dtype=float)
        if self.option_type == FUTURE:
            return S - self.strike
        return np.maximum(S - self.strike, 0.0) if self.option_type == "CALL" else np.maximum(self.strike - S, 0.0)

    def payoff(self, S):
        """P&L at expiry in points (per unit, times lots)."""
        return self.side * self.lots * (self.intrinsic(S) - self.premium)

    def model_value(self, S, T, sigma, r=0.065, q=0.0):
        """Black-Scholes option value per unit at time-to-expiry T."""
        if self.option_type == FUTURE:
            raise ValueError("a FUTURE leg has no option value; use intrinsic (S - entry)")
        return price_grid(self.option_type, np.asarray(S, dtype=float), self.strike, T, sigma, r, q)


@dataclass
class OptionStrategy:
    name: str
    legs: list[Leg]
    lot_size: int = 1
    meta: dict = field(default_factory=dict)

    @property
    def multi_expiry(self) -> bool:
        return any(leg.slot == "back" for leg in self.legs)

    def payoff(self, S):
        """Expiry P&L in points for one strategy unit (sum over legs, lots included)."""
        S = np.asarray(S, dtype=float)
        return sum(leg.payoff(S) for leg in self.legs)

    def payoff_rupees(self, S):
        return self.payoff(S) * self.lot_size

    @property
    def net_premium(self) -> float:
        """Points received (+) or paid (-) at entry for the option legs."""
        return float(sum(-leg.side * leg.premium * leg.lots for leg in self.legs))

    def _right_slope(self) -> float:
        return float(sum(leg.side * leg.lots for leg in self.legs if leg.option_type in ("CALL", FUTURE)))

    def margin_status(self) -> dict:
        short_opts = any(l.side < 0 and l.option_type != FUTURE for l in self.legs)
        futures = any(l.option_type == FUTURE for l in self.legs)
        if not short_opts and not futures:
            return {"status": "premium_only", "rupees": -self.net_premium * self.lot_size,
                    "note": "Option buyers pay the premium upfront; no exchange margin is required."}
        note = ("Strategies with short option legs need NSE SPAN + exposure margin, which this platform does "
                "not model. Obtain it from the broker or the NSE SPAN calculator.") if short_opts else ""
        if futures:
            note += (" The underlying leg needs an index future (exchange margin) or an index ETF (full cash "
                     "value); neither margin nor ETF cost is modelled.")
        return {"status": "unavailable", "rupees": None, "note": note.strip()}

    def analyze(self) -> dict:
        """Exact max profit, max loss, breakevens and net premium (points and rupees)."""
        if self.multi_expiry:
            raise ValueError("multi-expiry strategy: use analyze_multi_expiry (model-dependent values)")
        kinks = sorted({0.0, *(leg.strike for leg in self.legs)})
        values = [float(self.payoff(k)) for k in kinks]
        slope = self._right_slope()

        max_profit = math.inf if slope > 0 else max(values)
        max_loss = -math.inf if slope < 0 else min(values)

        breakevens = []
        for (a, va), (b, vb) in zip(zip(kinks, values), zip(kinks[1:], values[1:])):
            if va == 0 and a > 0:
                breakevens.append(a)
            if va * vb < 0:
                breakevens.append(a + (b - a) * va / (va - vb))
        if values[-1] == 0 and kinks[-1] > 0:
            breakevens.append(kinks[-1])
        if slope != 0:
            root = kinks[-1] - values[-1] / slope
            if root > kinks[-1]:
                breakevens.append(root)
        breakevens = sorted({round(b, 6) for b in breakevens})

        def rupees(x):
            return x if math.isinf(x) else x * self.lot_size

        return {
            "strategy": self.name,
            "legs": [{"type": l.option_type, "strike": l.strike, "side": "LONG" if l.side == 1 else "SHORT",
                      "lots": l.lots, "premium": l.premium, "slot": l.slot} for l in self.legs],
            "net_premium_points": self.net_premium,
            "net_premium_type": "credit" if self.net_premium > 0 else "debit",
            "net_premium_rupees": self.net_premium * self.lot_size,
            "max_profit_points": max_profit, "max_loss_points": max_loss,
            "max_profit_rupees": rupees(max_profit), "max_loss_rupees": rupees(max_loss),
            "max_profit_unlimited": math.isinf(max_profit), "max_loss_unlimited": math.isinf(max_loss),
            "breakevens": breakevens,
            "lot_size": self.lot_size,
            "model_dependent": False,
            "margin": self.margin_status(),
        }

    def value_at(self, spots, T_front, T_back, sigma, r=0.065, q=0.0):
        """Model P&L in points: front legs at T_front, back legs at T_back (both years to their expiry)."""
        spots = np.asarray(spots, dtype=float)
        total = np.zeros_like(spots)
        for leg in self.legs:
            T = T_back if leg.slot == "back" else T_front
            # a FUTURE leg is linear in spot at any date; an option at or past expiry is worth intrinsic
            v = leg.intrinsic(spots) if (T <= 0 or leg.option_type == FUTURE) else leg.model_value(spots, T, sigma, r, q)
            total = total + leg.side * leg.lots * (v - leg.premium)
        return total

    def analyze_multi_expiry(self, T_gap: float, sigma: float, spot: float, r=0.065, q=0.0, width=0.25) -> dict:
        """Model-based profile at the front expiry for calendars/diagonals.

        Back legs are valued with Black-Scholes at the remaining ``T_gap`` years and
        a single volatility. Max/min are taken over spot within +/- ``width`` of
        the current spot and are **estimates**: real calendar P&L also depends on
        how implied volatility of the back month changes.
        """
        grid = np.linspace(max(spot * (1 - width), 1e-6), spot * (1 + width), 801)
        values = self.value_at(grid, 0.0, T_gap, sigma, r, q)
        sign = np.sign(values)
        crossings = np.where(sign[:-1] * sign[1:] < 0)[0]
        breakevens = [float(grid[i] - values[i] * (grid[i + 1] - grid[i]) / (values[i + 1] - values[i]))
                      for i in crossings]
        return {
            "strategy": self.name,
            "legs": [{"type": l.option_type, "strike": l.strike, "side": "LONG" if l.side == 1 else "SHORT",
                      "lots": l.lots, "premium": l.premium, "slot": l.slot} for l in self.legs],
            "net_premium_points": self.net_premium,
            "net_premium_type": "credit" if self.net_premium > 0 else "debit",
            "net_premium_rupees": self.net_premium * self.lot_size,
            "max_profit_points": float(values.max()), "max_loss_points": float(values.min()),
            "max_profit_rupees": float(values.max()) * self.lot_size,
            "max_loss_rupees": float(values.min()) * self.lot_size,
            "max_profit_unlimited": False, "max_loss_unlimited": False,
            "breakevens": [round(b, 2) for b in breakevens],
            "lot_size": self.lot_size,
            "model_dependent": True,
            "model_note": (f"Values at the front expiry with the back leg priced by Black-Scholes at volatility "
                           f"{sigma:.1%} and {T_gap * 365:.0f} days remaining, over spot +/-{width:.0%}. A change in "
                           "back-month implied volatility moves this profile; these are estimates, not exact limits."),
            "margin": self.margin_status(),
        }

    def payoff_table(self, low: float, high: float, n: int = 201) -> dict:
        grid = np.linspace(low, high, n)
        return {"spot": grid.tolist(), "pnl_points": self.payoff(grid).tolist(),
                "pnl_rupees": self.payoff_rupees(grid).tolist()}

    def value_before_expiry(self, spots, T, sigma, r=0.065, q=0.0, T_back=None):
        """Mark-to-model P&L in points at time-to-expiry T (Black-Scholes, single sigma).

        For multi-expiry strategies pass ``T_back`` (back legs' remaining time).
        """
        return self.value_at(spots, T, T if T_back is None else T_back, sigma, r, q)


# --------------------------------------------------------------------- templates
# Leg spec: (type, side, strike offset in strike steps relative to ATM[, ratio[, slot]])
# o = offset (distance from ATM), w = width (spread/wing width). Offsets are in strike steps.
STRATEGY_TEMPLATES = {
    # directional
    "long_call": lambda o, w: [("CALL", 1, o)],
    "long_put": lambda o, w: [("PUT", 1, -o)],
    "bull_call_spread": lambda o, w: [("CALL", 1, o), ("CALL", -1, o + w)],
    "bear_put_spread": lambda o, w: [("PUT", 1, -o), ("PUT", -1, -o - w)],
    "bull_put_spread": lambda o, w: [("PUT", -1, -o), ("PUT", 1, -o - w)],
    "bear_call_spread": lambda o, w: [("CALL", -1, o), ("CALL", 1, o + w)],
    "call_ratio_backspread": lambda o, w: [("CALL", -1, o, 1), ("CALL", 1, o + w, 2)],
    "put_ratio_backspread": lambda o, w: [("PUT", -1, -o, 1), ("PUT", 1, -o - w, 2)],
    # neutral / range-bound
    "short_straddle": lambda o, w: [("CALL", -1, 0), ("PUT", -1, 0)],
    "short_strangle": lambda o, w: [("PUT", -1, -max(o, 1)), ("CALL", -1, max(o, 1))],
    "iron_condor": lambda o, w: [("PUT", 1, -o - w), ("PUT", -1, -o), ("CALL", -1, o), ("CALL", 1, o + w)],
    "iron_butterfly": lambda o, w: [("PUT", 1, -w), ("PUT", -1, 0), ("CALL", -1, 0), ("CALL", 1, w)],
    "long_iron_butterfly": lambda o, w: [("PUT", -1, -w), ("PUT", 1, 0), ("CALL", 1, 0), ("CALL", -1, w)],
    "jade_lizard": lambda o, w: [("PUT", -1, -max(o, 1)), ("CALL", -1, max(o, 1)), ("CALL", 1, max(o, 1) + w)],
    "short_box": lambda o, w: [("CALL", -1, -w), ("CALL", 1, w), ("PUT", -1, w), ("PUT", 1, -w)],
    # volatility
    "long_straddle": lambda o, w: [("CALL", 1, 0), ("PUT", 1, 0)],
    "long_strangle": lambda o, w: [("PUT", 1, -max(o, 1)), ("CALL", 1, max(o, 1))],
    "call_calendar": lambda o, w: [("CALL", -1, o, 1, "front"), ("CALL", 1, o, 1, "back")],
    "put_calendar": lambda o, w: [("PUT", -1, -o, 1, "front"), ("PUT", 1, -o, 1, "back")],
    "diagonal_spread": lambda o, w: [("CALL", 1, o, 1, "back"), ("CALL", -1, o + w, 1, "front")],
    # advanced multi-leg
    "call_butterfly": lambda o, w: [("CALL", 1, o - w), ("CALL", -1, o, 2), ("CALL", 1, o + w)],
    "put_butterfly": lambda o, w: [("PUT", 1, -o + w), ("PUT", -1, -o, 2), ("PUT", 1, -o - w)],
    "call_broken_wing_butterfly": lambda o, w: [("CALL", 1, o - w), ("CALL", -1, o, 2), ("CALL", 1, o + 2 * w)],
    "put_broken_wing_butterfly": lambda o, w: [("PUT", 1, -o + w), ("PUT", -1, -o, 2), ("PUT", 1, -o - 2 * w)],
    "call_ratio_spread": lambda o, w: [("CALL", 1, o, 1), ("CALL", -1, o + w, 2)],
    "put_ratio_spread": lambda o, w: [("PUT", 1, -o, 1), ("PUT", -1, -o - w, 2)],
    "double_calendar": lambda o, w: [("PUT", -1, -max(o, 1), 1, "front"), ("PUT", 1, -max(o, 1), 1, "back"),
                                     ("CALL", -1, max(o, 1), 1, "front"), ("CALL", 1, max(o, 1), 1, "back")],
    # income / portfolio (underlying via an index future or ETF proxy)
    "covered_call": lambda o, w: [("FUTURE", 1, 0), ("CALL", -1, max(o, 1))],
    "cash_secured_put": lambda o, w: [("PUT", -1, -max(o, 1))],
    "protective_put": lambda o, w: [("FUTURE", 1, 0), ("PUT", 1, -max(o, 1))],
    "collar": lambda o, w: [("FUTURE", 1, 0), ("PUT", 1, -max(o, 1)), ("CALL", -1, max(o, 1) + w)],
    "wheel_put_phase": lambda o, w: [("PUT", -1, -max(o, 1))],
    "wheel_call_phase": lambda o, w: [("FUTURE", 1, 0), ("CALL", -1, max(o, 1))],
}
STRATEGY_LABELS = {
    "long_call": "Long Call", "long_put": "Long Put", "bull_call_spread": "Bull Call Spread",
    "bear_put_spread": "Bear Put Spread", "iron_condor": "Iron Condor",
    "long_straddle": "Long Straddle", "long_strangle": "Long Strangle",
    "bull_put_spread": "Bull Put Spread", "bear_call_spread": "Bear Call Spread",
    "call_ratio_backspread": "Call Ratio Backspread", "put_ratio_backspread": "Put Ratio Backspread",
    "short_straddle": "Short Straddle", "short_strangle": "Short Strangle",
    "iron_butterfly": "Iron Butterfly", "long_iron_butterfly": "Long Iron Butterfly",
    "jade_lizard": "Jade Lizard", "short_box": "Short Box Spread",
    "call_calendar": "Call Calendar Spread", "put_calendar": "Put Calendar Spread",
    "diagonal_spread": "Diagonal Spread (call)",
    "call_butterfly": "Call Butterfly", "put_butterfly": "Put Butterfly",
    "call_broken_wing_butterfly": "Call Broken-Wing Butterfly",
    "put_broken_wing_butterfly": "Put Broken-Wing Butterfly",
    "call_ratio_spread": "Call Ratio Spread", "put_ratio_spread": "Put Ratio Spread",
    "double_calendar": "Double Calendar",
    "covered_call": "Covered Call", "cash_secured_put": "Cash-Secured Put", "protective_put": "Protective Put",
    "collar": "Collar", "wheel_put_phase": "Wheel - phase 1 (cash-secured put)",
    "wheel_call_phase": "Wheel - phase 2 (covered call)",
}
DEFAULT_PARAMS = {  # offset, width in strike steps
    "long_call": (0, 0), "long_put": (0, 0), "bull_call_spread": (0, 4), "bear_put_spread": (0, 4),
    "iron_condor": (4, 4), "long_straddle": (0, 0), "long_strangle": (4, 0),
    "bull_put_spread": (2, 4), "bear_call_spread": (2, 4), "call_ratio_backspread": (0, 4),
    "put_ratio_backspread": (0, 4), "short_straddle": (0, 0), "short_strangle": (4, 0),
    "iron_butterfly": (0, 6), "long_iron_butterfly": (0, 6), "jade_lizard": (4, 4), "short_box": (0, 4),
    "call_calendar": (0, 0), "put_calendar": (0, 0), "diagonal_spread": (0, 4),
    "call_butterfly": (0, 4), "put_butterfly": (0, 4), "call_broken_wing_butterfly": (0, 4),
    "put_broken_wing_butterfly": (0, 4), "call_ratio_spread": (0, 4), "put_ratio_spread": (0, 4),
    "double_calendar": (4, 0), "covered_call": (4, 0), "cash_secured_put": (4, 0), "protective_put": (4, 0),
    "collar": (4, 0), "wheel_put_phase": (4, 0), "wheel_call_phase": (4, 0),
}
NEEDS_WIDTH = {"bull_call_spread", "bear_put_spread", "bull_put_spread", "bear_call_spread", "iron_condor",
               "iron_butterfly", "long_iron_butterfly", "jade_lizard", "short_box", "call_ratio_backspread",
               "put_ratio_backspread", "diagonal_spread", "call_butterfly", "put_butterfly",
               "call_broken_wing_butterfly", "put_broken_wing_butterfly", "call_ratio_spread", "put_ratio_spread"}


def _norm_spec(spec):
    t, s, k = spec[0], spec[1], spec[2]
    ratio = spec[3] if len(spec) > 3 else 1
    slot = spec[4] if len(spec) > 4 else "front"
    return t, s, k, ratio, slot


def requirements(name: str) -> dict:
    """What a template needs: multiple expiries, an underlying position, short options, ratios."""
    specs = [_norm_spec(x) for x in STRATEGY_TEMPLATES[name](1, 1)]
    return {
        "multi_expiry": any(sl == "back" for *_, sl in specs),
        "underlying_leg": any(t == "FUTURE" for t, *_ in specs),
        "short_options": any(s < 0 and t != "FUTURE" for t, s, *_ in specs),
        "ratio": any(r != 1 for _, _, _, r, _ in specs),
        "cash_secured": name in ("cash_secured_put", "wheel_put_phase"),
    }


def strategy_legs(name: str, atm_strike: float, strike_step: float, offset=None, width=None) -> list[dict]:
    """Legs (type, side, strike, ratio, slot) for a named template around an ATM strike.

    FUTURE legs carry ``strike = None``; their entry price is the underlying price.
    """
    if name not in STRATEGY_TEMPLATES:
        raise ValueError(f"unknown strategy {name!r}; choose from {sorted(STRATEGY_TEMPLATES)}")
    o0, w0 = DEFAULT_PARAMS[name]
    o = o0 if offset is None else int(offset)
    w = w0 if width is None else int(width)
    if o < 0 or w < 0 or (name in NEEDS_WIDTH and w < 1):
        raise ValueError("offset must be >= 0 and spreads need width >= 1 strike step")
    legs = []
    for t, s, k, ratio, slot in (_norm_spec(x) for x in STRATEGY_TEMPLATES[name](o, w)):
        strike = None if t == "FUTURE" else atm_strike + k * strike_step
        if strike is not None and strike <= 0:
            raise ValueError("strike offsets produce a non-positive strike")
        legs.append({"type": t, "side": s, "strike": strike, "ratio": int(ratio), "slot": slot})
    return legs


def strategy_strikes(name: str, atm_strike: float, strike_step: float, offset=None, width=None):
    """Legs as (option_type, side, strike) for single-expiry, one-lot-per-leg option templates."""
    legs = strategy_legs(name, atm_strike, strike_step, offset, width)
    if any(l["ratio"] != 1 or l["slot"] != "front" or l["type"] == "FUTURE" for l in legs):
        raise ValueError(f"{name} has ratios, multiple expiries or an underlying leg; use strategy_legs")
    return [(l["type"], l["side"], l["strike"]) for l in legs]


def build_strategy(name: str, legs_with_premiums, lot_size: int, lots: int = 1, expiry=None) -> OptionStrategy:
    """``legs_with_premiums``: iterable of (type, side, strike, premium[, ratio[, slot]])."""
    legs = []
    for spec in legs_with_premiums:
        t, s, k, p = spec[:4]
        ratio = spec[4] if len(spec) > 4 else 1
        slot = spec[5] if len(spec) > 5 else "front"
        legs.append(Leg(t, k, s, p, lots * ratio, expiry, slot))
    return OptionStrategy(STRATEGY_LABELS.get(name, name), legs, lot_size, {"template": name})


def risk_warnings(name: str, analysis: dict | None = None) -> list[str]:
    """Strategy-specific risk warnings (in addition to the analysis numbers)."""
    req = requirements(name)
    out = []
    if analysis and analysis.get("max_loss_unlimited"):
        out.append("Loss is not capped: an adverse move in the underlying can exceed any premium received.")
    if req["short_options"]:
        out.append("Short options need exchange margin (SPAN + exposure), which is not modelled; margin can "
                   "increase sharply in volatile markets.")
        out.append("Short strikes near the money at expiry carry pin risk: small index moves flip the payoff.")
    if req["multi_expiry"]:
        out.append("Profit depends on back-month implied volatility at the front expiry; the payoff shown is a "
                   "Black-Scholes model estimate, not an exact limit.")
    if req["underlying_leg"]:
        out.append("NIFTY/BANKNIFTY cannot be held or delivered: the underlying leg needs an index future (margin, "
                   "rollover, basis) or an index ETF (tracking error). It is modelled at the index level.")
    if req["ratio"]:
        out.append("Ratio legs make the position's risk asymmetric; check which side has the open-ended exposure.")
    if req["cash_secured"]:
        out.append("Index options are cash-settled: there is no assignment of shares; an in-the-money put at expiry "
                   "is settled in cash. 'Cash-secured' means holding cash equal to strike x lot size.")
    if name == "short_box":
        out.append("A short box is effectively borrowing: its fixed payoff is repaid at expiry, so the economics are "
                   "the implied interest rate after costs. Four legs make costs significant.")
    if name.startswith("wheel"):
        out.append("The wheel relies on share assignment, which index options do not have; this is a cash-settled "
                   "analogue in two separate phases.")
    out.append("European, cash-settled contracts: no early exercise. Lot sizes and charges are unverified defaults.")
    return out
