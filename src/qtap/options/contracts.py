"""Date-aware contract specifications for NSE index options.

Exchange rules (lot sizes, weekly availability, expiry weekday) change over
time, so nothing here is a permanent constant. Rules live in an editable
JSON file (``contract_specs.json``) as dated entries, and every lookup takes
the trade date. Pass your own file to ``ContractRegistry`` to override them.

When historical option-chain data is supplied, the expiries *in the data*
are authoritative. Calendar-generated expiries are only used for simulation
and for consistency warnings.
"""

import json
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

DEFAULT_SPECS = Path(__file__).with_name("contract_specs.json")
WEEKDAYS = {"MON": 0, "TUE": 1, "WED": 2, "THU": 3, "FRI": 4}
OPTION_TYPES = ("CALL", "PUT")
# NSE equity derivatives close at 15:30 IST; expiry is treated as that instant
EXPIRY_TIME = time(15, 30)


def normalise_option_type(value) -> str:
    v = str(value).strip().upper()
    if v in ("C", "CE", "CALL"):
        return "CALL"
    if v in ("P", "PE", "PUT"):
        return "PUT"
    raise ValueError(f"unknown option type {value!r}; use CALL/PUT (or CE/PE)")


@dataclass(frozen=True)
class ContractRule:
    underlying: str
    effective_from: date
    lot_size: int
    strike_step: float
    weekly_expiry: bool
    expiry_weekday: int
    verified: bool
    index_symbol: str | None

    @property
    def contract_multiplier(self) -> int:
        """Rupees of P&L per 1 point of premium for one lot."""
        return self.lot_size


class ContractRegistry:
    def __init__(self, path: Path | str = DEFAULT_SPECS, specs: dict | None = None):
        raw = specs if specs is not None else json.loads(Path(path).read_text(encoding="utf-8"))
        self.holidays = {pd.Timestamp(h).date() for h in raw.get("holidays", [])}
        self._rules: dict[str, list[ContractRule]] = {}
        for name, u in raw["underlyings"].items():
            rules = []
            for r in u["rules"]:
                if int(r["lot_size"]) <= 0:
                    raise ValueError(f"{name}: lot_size must be positive")
                rules.append(ContractRule(
                    name.upper(), pd.Timestamp(r["effective_from"]).date(), int(r["lot_size"]),
                    float(r.get("strike_step", u["strike_step"])), bool(r["weekly_expiry"]),
                    WEEKDAYS[r["expiry_weekday"].upper()], bool(r.get("verified", False)),
                    u.get("index_symbol")))
            self._rules[name.upper()] = sorted(rules, key=lambda x: x.effective_from)

    @property
    def underlyings(self) -> list[str]:
        return sorted(self._rules)

    def rule(self, underlying: str, on) -> ContractRule:
        """The specification in force on date ``on``."""
        rules = self._rules.get(str(underlying).upper())
        if not rules:
            raise ValueError(f"unknown underlying {underlying!r}; configured: {self.underlyings}")
        d = pd.Timestamp(on).date()
        valid = [r for r in rules if r.effective_from <= d]
        if not valid:
            raise ValueError(f"no {underlying} contract rule in force on {d}")
        return valid[-1]

    def is_trading_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def _adjust(self, d: date) -> date:
        while not self.is_trading_day(d):
            d -= timedelta(days=1)
        return d

    def monthly_expiry(self, underlying: str, year: int, month: int) -> date:
        """Last ``expiry_weekday`` of the month (rule in force at month start), holiday-adjusted."""
        weekday = self.rule(underlying, date(year, month, 1)).expiry_weekday
        last = (pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)).date()
        while last.weekday() != weekday:
            last -= timedelta(days=1)
        return self._adjust(last)

    def expiries(self, underlying: str, start, end) -> list[date]:
        """Calendar expiries between ``start`` and ``end`` under the rules in force each week."""
        start, end = pd.Timestamp(start).date(), pd.Timestamp(end).date()
        out = set()
        m = date(start.year, start.month, 1)
        while m <= end:
            out.add(self.monthly_expiry(underlying, m.year, m.month))
            m = (pd.Timestamp(m) + pd.offsets.MonthBegin(1)).date()
        d = start
        while d <= end:
            r = self.rule(underlying, d)
            if r.weekly_expiry and d.weekday() == r.expiry_weekday:
                out.add(self._adjust(d))
            d += timedelta(days=1)
        return sorted(e for e in out if start <= e <= end)

    def next_expiry(self, underlying: str, on, min_days: int = 0, kind: str = "nearest") -> date:
        """First expiry at least ``min_days`` calendar days after ``on``.

        ``kind`` is 'nearest' (weekly where available) or 'monthly'.
        """
        on = pd.Timestamp(on).date()
        horizon = on + timedelta(days=min_days)
        candidates = self.expiries(underlying, on, on + timedelta(days=70 + min_days))
        if kind == "monthly":
            candidates = [e for e in candidates
                          if e == self.monthly_expiry(underlying, e.year, e.month)]
        for e in candidates:
            if e >= horizon:
                return e
        raise ValueError(f"no {underlying} expiry found after {horizon}")


def expiry_datetime(expiry) -> datetime:
    return datetime.combine(pd.Timestamp(expiry).date(), EXPIRY_TIME)


def round_to_strike(price: float, step: float) -> float:
    return round(price / step) * step


def moneyness(option_type: str, strike: float, spot: float, atm_band: float = 0.0) -> str:
    """ATM / ITM / OTM. Within ``atm_band`` (absolute points) of spot counts as ATM."""
    option_type = normalise_option_type(option_type)
    if abs(strike - spot) <= atm_band:
        return "ATM"
    itm = strike < spot if option_type == "CALL" else strike > spot
    return "ITM" if itm else "OTM"


_DEFAULT: ContractRegistry | None = None


def default_registry() -> ContractRegistry:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = ContractRegistry()
    return _DEFAULT
