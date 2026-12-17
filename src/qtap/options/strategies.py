"""Multi-leg option strategies and exact expiry-payoff analysis.

An expiry payoff is piecewise linear in the underlying price S, with kinks only
at the strikes. Evaluating it at S = 0, at every strike, and along the slope
beyond the highest strike therefore gives max profit, max loss and breakevens
*exactly*. The answer is analytical, not read off a sampled grid.

Conventions: premiums and payoffs are in index points per unit of the
underlying. Rupee values = points x lot size x lots. ``side`` is +1 for long
(bought) and -1 for short (written).
"""

import math
from dataclasses import dataclass, field

import numpy as np

from qtap.options.contracts import normalise_option_type
from qtap.options.pricing import price_grid


@dataclass(frozen=True)
class Leg:
    option_type: str
    strike: float
    side: int            # +1 long, -1 short
    premium: float       # entry premium in points (per unit)
    lots: int = 1
    expiry: object = None

    def __post_init__(self):
        object.__setattr__(self, "option_type", normalise_option_type(self.option_type))
        if self.side not in (1, -1):
            raise ValueError("side must be +1 (long) or -1 (short)")
        if not (self.strike > 0 and math.isfinite(self.strike)):
            raise ValueError("strike must be positive")
        if not (self.premium >= 0 and math.isfinite(self.premium)):
            raise ValueError("premium must be >= 0")
        if self.lots < 1:
            raise ValueError("lots must be >= 1")

    def intrinsic(self, S):
        S = np.asarray(S, dtype=float)
        return np.maximum(S - self.strike, 0.0) if self.option_type == "CALL" else np.maximum(self.strike - S, 0.0)

    def payoff(self, S):
        """P&L at expiry in points (per unit, times lots)."""
        return self.side * self.lots * (self.intrinsic(S) - self.premium)


@dataclass
class OptionStrategy:
    name: str
    legs: list[Leg]
    lot_size: int = 1
    meta: dict = field(default_factory=dict)

    def payoff(self, S):
        """Expiry P&L in points for one strategy unit (sum over legs, lots included)."""
        S = np.asarray(S, dtype=float)
        return sum(leg.payoff(S) for leg in self.legs)

    def payoff_rupees(self, S):
        return self.payoff(S) * self.lot_size

    @property
    def net_premium(self) -> float:
        """Points received (+) or paid (-) at entry."""
        return float(sum(-leg.side * leg.premium * leg.lots for leg in self.legs))

    def _right_slope(self) -> float:
        return float(sum(leg.side * leg.lots for leg in self.legs if leg.option_type == "CALL"))

    def analyze(self) -> dict:
        """Exact max profit, max loss, breakevens and net premium (points and rupees)."""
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

        all_long = all(leg.side == 1 for leg in self.legs)
        return {
            "strategy": self.name,
            "legs": [{"type": l.option_type, "strike": l.strike, "side": "LONG" if l.side == 1 else "SHORT",
                      "lots": l.lots, "premium": l.premium} for l in self.legs],
            "net_premium_points": self.net_premium,
            "net_premium_type": "credit" if self.net_premium > 0 else "debit",
            "net_premium_rupees": self.net_premium * self.lot_size,
            "max_profit_points": max_profit, "max_loss_points": max_loss,
            "max_profit_rupees": rupees(max_profit), "max_loss_rupees": rupees(max_loss),
            "max_profit_unlimited": math.isinf(max_profit), "max_loss_unlimited": math.isinf(max_loss),
            "breakevens": breakevens,
            "lot_size": self.lot_size,
            "margin": ({"status": "premium_only", "rupees": -self.net_premium * self.lot_size,
                        "note": "Option buyers pay the premium upfront; no exchange margin is required."}
                       if all_long else
                       {"status": "unavailable", "rupees": None,
                        "note": "Strategies with short legs need NSE SPAN + exposure margin, which this "
                                "platform does not model. Obtain it from the broker or the NSE SPAN calculator."}),
        }

    def payoff_table(self, low: float, high: float, n: int = 201) -> dict:
        grid = np.linspace(low, high, n)
        return {"spot": grid.tolist(), "pnl_points": self.payoff(grid).tolist(),
                "pnl_rupees": self.payoff_rupees(grid).tolist()}

    def value_before_expiry(self, spots, T, sigma, r=0.065, q=0.0):
        """Mark-to-model P&L in points at time-to-expiry T (Black-Scholes, single sigma)."""
        spots = np.asarray(spots, dtype=float)
        return sum(leg.side * leg.lots * (price_grid(leg.option_type, spots, leg.strike, T, sigma, r, q) - leg.premium)
                   for leg in self.legs)


# --------------------------------------------------------------------- templates
# (option_type, side, strike offset in strike steps relative to ATM); o = offset, w = width
STRATEGY_TEMPLATES = {
    "long_call": lambda o, w: [("CALL", 1, o)],
    "long_put": lambda o, w: [("PUT", 1, -o)],
    "bull_call_spread": lambda o, w: [("CALL", 1, o), ("CALL", -1, o + w)],
    "bear_put_spread": lambda o, w: [("PUT", 1, -o), ("PUT", -1, -o - w)],
    "iron_condor": lambda o, w: [("PUT", 1, -o - w), ("PUT", -1, -o), ("CALL", -1, o), ("CALL", 1, o + w)],
    "long_straddle": lambda o, w: [("CALL", 1, 0), ("PUT", 1, 0)],
    "long_strangle": lambda o, w: [("PUT", 1, -max(o, 1)), ("CALL", 1, max(o, 1))],
}
STRATEGY_LABELS = {
    "long_call": "Long Call", "long_put": "Long Put", "bull_call_spread": "Bull Call Spread",
    "bear_put_spread": "Bear Put Spread", "iron_condor": "Iron Condor",
    "long_straddle": "Long Straddle", "long_strangle": "Long Strangle",
}
DEFAULT_PARAMS = {  # offset, width in strike steps
    "long_call": (0, 0), "long_put": (0, 0), "bull_call_spread": (0, 4), "bear_put_spread": (0, 4),
    "iron_condor": (4, 4), "long_straddle": (0, 0), "long_strangle": (4, 0),
}


def strategy_strikes(name: str, atm_strike: float, strike_step: float, offset=None, width=None):
    """Legs as (option_type, side, strike) for a named template around an ATM strike."""
    if name not in STRATEGY_TEMPLATES:
        raise ValueError(f"unknown strategy {name!r}; choose from {sorted(STRATEGY_TEMPLATES)}")
    o0, w0 = DEFAULT_PARAMS[name]
    o = o0 if offset is None else int(offset)
    w = w0 if width is None else int(width)
    if o < 0 or w < 0 or (name in ("bull_call_spread", "bear_put_spread", "iron_condor") and w < 1):
        raise ValueError("offset must be >= 0 and spreads need width >= 1 strike step")
    legs = [(t, s, atm_strike + k * strike_step) for t, s, k in STRATEGY_TEMPLATES[name](o, w)]
    if any(k <= 0 for _, _, k in legs):
        raise ValueError("strike offsets produce a non-positive strike")
    return legs


def build_strategy(name: str, legs_with_premiums, lot_size: int, lots: int = 1, expiry=None) -> OptionStrategy:
    """``legs_with_premiums``: iterable of (option_type, side, strike, premium)."""
    return OptionStrategy(
        STRATEGY_LABELS.get(name, name),
        [Leg(t, k, s, p, lots, expiry) for t, s, k, p in legs_with_premiums],
        lot_size, {"template": name})
