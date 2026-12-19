"""Metric result types and unit handling for the fundamentals analytics engine.

A :class:`MetricResult` always says where a number came from (``origin``), whether it can be
used (``status``), how it was obtained (``formula``, ``source_fields``, ``inputs``) and the
period, statement type, unit and provenance it belongs to. A result that is not ``ok`` never
carries a value, so an unavailable metric can never be mistaken for zero.

Unit conversion is deliberately narrow: two amounts are combined only when both units are
defined, both are currency amounts in the same currency, and any scale (thousand, lakh,
million, crore, billion) is stated in the unit text. Percentages are never turned into
fractions or the reverse.
"""

import math
import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from qtap.fundamentals.models import UnitInfo

Origin = Literal["provider_reported", "qtap_calculated"]
Status = Literal["ok", "unavailable", "not_applicable", "unresolved", "not_meaningful"]

# unit labels of QTAP-calculated results
FRACTION = "fraction"                      # 0.125 = 12.5 %
FRACTION_PER_YEAR = "fraction per year"    # CAGR
MULTIPLE = "x"                             # e.g. debt-to-equity 0.4x
PERCENT = "percent"                        # shareholding, as DalalOS reports it
PERCENTAGE_POINTS = "percentage points"    # difference of two percentages


class InputRef(BaseModel):
    """One source value used by a metric (as reported, before any arithmetic)."""

    field: str                       # e.g. "income.revenue_from_operations"
    period_end: date | None = None
    value: object = None             # raw reported value (may be None or a non-number)
    unit: str | None = None          # unit text from the response definitions, if any


class MetricResult(BaseModel):
    name: str
    origin: Origin
    status: Status
    value: float | None = None
    unit: str | None = None
    formula: str | None = None
    period_end: date | None = None
    period_label: str | None = None
    compared_period_end: date | None = None
    period_months: int | None = None
    statement_type: str | None = None
    currency: str | None = None
    source: str | None = None
    as_of: str | None = None
    stale: bool | None = None
    filed_at: str | None = None
    source_fields: list[str] = Field(default_factory=list)
    inputs: list[InputRef] = Field(default_factory=list)
    explanation: str | None = None
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _value_matches_status(self):
        if self.status == "ok" and (self.value is None or not math.isfinite(self.value)):
            raise ValueError(f"{self.name}: an ok result needs a finite value")
        if self.status != "ok" and self.value is not None:
            raise ValueError(f"{self.name}: a {self.status} result must not carry a value")
        return self

    @property
    def classification(self) -> str:
        """provider_reported | qtap_calculated for usable values, otherwise the status."""
        return self.origin if self.status == "ok" else self.status


# ------------------------------------------------------------------ units
SCALE_FACTORS = {None: 1.0, "thousand": 1e3, "lakh": 1e5, "million": 1e6, "crore": 1e7, "billion": 1e9}
_CURRENCY_WORDS = {"inr": "INR", "rs": "INR", "rupee": "INR", "rupees": "INR"}


def currency_code(unit: UnitInfo) -> str | None:
    """The currency of an amount unit ('INR'), or None if the unit is not fully recognised.

    Every word must be a currency or scale word ("INR", "INR crore", "rupees in lakh"); a unit
    with any other word (an unknown scale, "per share", ...) is not treated as an amount.
    """
    if unit.kind != "currency" or not unit.unit:
        return None
    words = re.findall(r"[a-z]+", unit.unit.lower())
    if any(w not in _CURRENCY_WORDS and w not in SCALE_FACTORS and w != "in" for w in words):
        return None
    codes = {_CURRENCY_WORDS[w] for w in words if w in _CURRENCY_WORDS} | ({"INR"} if "₹" in unit.unit else set())
    return codes.pop() if len(codes) == 1 else None


def amount_factor(unit: UnitInfo) -> float | None:
    """Multiplier to the base currency unit, only for currency units with a known (or no) scale."""
    if currency_code(unit) is None or unit.scale not in SCALE_FACTORS:
        return None
    return SCALE_FACTORS[unit.scale]


def convert_amount(value: float, from_unit: UnitInfo, to_unit: UnitInfo) -> float | None:
    """``value`` re-expressed in ``to_unit``; None when the conversion is not supported."""
    if currency_code(from_unit) is None or currency_code(from_unit) != currency_code(to_unit):
        return None
    f_from, f_to = amount_factor(from_unit), amount_factor(to_unit)
    if f_from is None or f_to is None:
        return None
    return value * f_from / f_to


def amount_ratio(numerator: float, num_unit: UnitInfo, denominator: float, den_unit: UnitInfo) -> float | None:
    """numerator / denominator for two currency amounts, scaling only when both scales are stated."""
    converted = convert_amount(numerator, num_unit, den_unit)
    return None if converted is None else converted / denominator


def unit_problem(*units: UnitInfo) -> str | None:
    """Why amounts in these units cannot be combined, or None."""
    for u in units:
        if not u.unit:
            return f"unit of {u.section}.{u.field} is not defined in the response"
        if currency_code(u) is None:
            return f"unit of {u.section}.{u.field} ({u.unit!r}) is not a recognised currency amount"
        if u.scale not in SCALE_FACTORS:
            return f"scale of {u.section}.{u.field} ({u.unit!r}) is not supported"
    codes = {currency_code(u) for u in units}
    if len(codes) > 1:
        return f"currencies differ: {sorted(codes)}"
    return None
