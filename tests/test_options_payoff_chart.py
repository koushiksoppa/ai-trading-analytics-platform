"""Regression: the Index Options payoff chart must receive numeric, equal-length x/y arrays.

Production raised "Invalid value of type 'builtins.str' received for the 'x' property of
scatter" in ``charts.payoff_chart``: ``payoff['spot']`` reached Plotly as a string.
"""

import json
import math

import numpy as np
import pandas as pd
import pytest

from qtap import services
from qtap.dashboard import charts
from qtap.options import service as opt
from qtap.options.data import SIMULATED
from qtap.options.strategies import STRATEGY_LABELS

STRATEGIES = list(STRATEGY_LABELS)


@pytest.fixture(scope="module")
def nifty_chain():
    return opt.make_chain("NIFTY", SIMULATED, start="2024-01-01")


def _expiry_with_time_left(chain, ts):
    live = [e for e in chain.expiries(ts) if pd.Timestamp(e) > ts.normalize()]
    return live[0]


def _assert_numeric_payoff(payoff):
    spot = payoff["spot"]
    assert isinstance(spot, list) and len(spot) > 10
    assert all(isinstance(x, float) and math.isfinite(x) for x in spot)
    assert spot == sorted(spot)
    for name, values in payoff["curves"].items():
        assert isinstance(values, list), name
        assert len(values) == len(spot), name
        assert all(isinstance(v, float) and math.isfinite(v) for v in values), name


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_payoff_data_is_numeric_for_every_strategy(nifty_chain, strategy):
    ts = nifty_chain.timestamps()[-30]
    a = opt.strategy_from_chain(nifty_chain, ts, _expiry_with_time_left(nifty_chain, ts), strategy)
    _assert_numeric_payoff(a["payoff"])
    assert set(a["payoff"]["curves"]) == {"expiry", "today", "halfway"}
    decay = a["theta_decay"]
    assert len(decay["days_to_expiry"]) == len(decay["position_value_rupees"])
    assert all(isinstance(v, float) for v in decay["position_value_rupees"])


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_payoff_chart_builds_and_serialises_for_every_strategy(nifty_chain, strategy):
    ts = nifty_chain.timestamps()[-30]
    a = opt.strategy_from_chain(nifty_chain, ts, _expiry_with_time_left(nifty_chain, ts), strategy)
    fig = charts.payoff_chart(a["payoff"], a["analysis"]["breakevens"], a["spot"])
    for trace in fig.data:
        assert len(trace.x) == len(trace.y) == len(a["payoff"]["spot"])
        assert np.issubdtype(np.asarray(trace.x).dtype, np.number)
        assert np.issubdtype(np.asarray(trace.y).dtype, np.number)
    json.loads(fig.to_json())          # what Streamlit sends to the browser
    charts.theta_decay_chart(a["theta_decay"]).to_json()


def test_expiry_day_payoff_has_only_the_expiry_curve(nifty_chain):
    ts = next(t for t in reversed(nifty_chain.timestamps()) if t.date() in nifty_chain.expiries(t))
    a = opt.strategy_from_chain(nifty_chain, ts, ts.date(), "long_call")
    _assert_numeric_payoff(a["payoff"])
    assert set(a["payoff"]["curves"]) == {"expiry"}
    charts.payoff_chart(a["payoff"], a["analysis"]["breakevens"], a["spot"]).to_json()


@pytest.mark.parametrize("value", [
    np.linspace(1.0, 2.0, 5),
    np.linspace(1.0, 2.0, 5).astype(np.float32),
    np.arange(5),
    pd.Series([1.0, 2.0]).to_numpy(),
    pd.Index([1.0, 2.0]),
    pd.array([1.0, None], dtype="Float64"),
    np.float32(1.5), np.int64(3),
])
def test_to_jsonable_never_stringifies_numeric_containers(value):
    out = services.to_jsonable({"v": value})["v"]
    assert not isinstance(out, str), type(value)
    flat = out if isinstance(out, list) else [out]
    assert all(v is None or isinstance(v, (int, float)) for v in flat)


def _legacy_to_jsonable(obj, max_rows=None):
    """The pre-merge converter: no array branch, unknown objects fall through to str()."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(obj, (pd.Timestamp,)):
        return obj.date().isoformat()
    if isinstance(obj, dict):
        return {str(k): _legacy_to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_legacy_to_jsonable(v) for v in obj]
    return str(obj)


def test_payoff_stays_numeric_even_with_the_legacy_converter(monkeypatch):
    """Payoff data is built as float lists at the source, so a converter without
    array support (the production failure mode) can no longer stringify it."""
    monkeypatch.setattr(services, "to_jsonable", _legacy_to_jsonable)
    a = opt.strategy_analysis("NIFTY", "long_call", 22000.0, "2024-02-01", "2024-01-25", 0.14)
    _assert_numeric_payoff(a["payoff"])
    charts.payoff_chart(a["payoff"], a["analysis"]["breakevens"], a["spot"]).to_json()
    assert isinstance(_legacy_to_jsonable({"x": np.linspace(0, 1, 3)})["x"], str)  # the old failure mode


def test_chart_rejects_mismatched_or_non_numeric_series():
    with pytest.raises(ValueError, match="x values but"):
        charts.payoff_chart({"spot": [1.0, 2.0, 3.0], "curves": {"expiry": [1.0, 2.0]}}, [], 2.0)
    with pytest.raises(ValueError, match="not numeric"):
        charts.payoff_chart({"spot": "[1.0 2.0]", "curves": {"expiry": [1.0, 2.0]}}, [], 2.0)
