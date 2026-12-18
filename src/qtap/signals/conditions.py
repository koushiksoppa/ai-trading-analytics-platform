"""Signal conditions.

* Event conditions (``cross_above``, ``cross_below``) are true only on the bar
  where the relationship changes: bar t is compared with bar t-1, and both
  sides must exist on both bars.
* State conditions (``above``, ``below``) are true on every bar where the
  relationship holds. Use them as filters/confirmations, or explicitly as a
  state-based rule.
"""

import pandas as pd

OPERATORS = ("cross_above", "cross_below", "above", "below")


def _as_series(x, index) -> pd.Series:
    if isinstance(x, pd.Series):
        return x.reindex(index)
    return pd.Series(float(x), index)


def cross_above(a, b, index=None) -> pd.Series:
    index = index if index is not None else a.index
    a, b = _as_series(a, index), _as_series(b, index)
    d, p = a - b, (a - b).shift(1)
    return (d.notna() & p.notna() & (d > 0) & (p <= 0)).astype(bool)


def cross_below(a, b, index=None) -> pd.Series:
    index = index if index is not None else a.index
    a, b = _as_series(a, index), _as_series(b, index)
    d, p = a - b, (a - b).shift(1)
    return (d.notna() & p.notna() & (d < 0) & (p >= 0)).astype(bool)


def above(a, b, index=None) -> pd.Series:
    index = index if index is not None else a.index
    a, b = _as_series(a, index), _as_series(b, index)
    return (a > b).fillna(False).astype(bool)


def below(a, b, index=None) -> pd.Series:
    index = index if index is not None else a.index
    a, b = _as_series(a, index), _as_series(b, index)
    return (a < b).fillna(False).astype(bool)


_FUNCS = {"cross_above": cross_above, "cross_below": cross_below, "above": above, "below": below}


def evaluate(op: str, a, b, index) -> pd.Series:
    if op not in _FUNCS:
        raise ValueError(f"unknown condition {op!r}; choose from {OPERATORS}")
    return _FUNCS[op](a, b, index)


def all_of(conditions: list[pd.Series], index) -> pd.Series:
    """AND of several conditions (an empty list is never true)."""
    if not conditions:
        return pd.Series(False, index)
    out = pd.Series(True, index)
    for c in conditions:
        out &= c.reindex(index).fillna(False).astype(bool)
    return out


def any_of(conditions: list[pd.Series], index) -> pd.Series:
    out = pd.Series(False, index)
    for c in conditions:
        out |= c.reindex(index).fillna(False).astype(bool)
    return out


def is_event(op: str) -> bool:
    return op.startswith("cross_")


__all__ = ["OPERATORS", "cross_above", "cross_below", "above", "below", "evaluate", "all_of", "any_of",
           "is_event"]
