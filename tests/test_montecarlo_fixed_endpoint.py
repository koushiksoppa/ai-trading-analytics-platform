"""Fixed-endpoint shuffle analysis: every ordering of the complete history. Offline, deterministic.

Known-answer histories are SYNTHETIC: e.g. 28 zero returns plus +50% and -20%, where the max drawdown is
-20% in every ordering and the wealth dips below the start exactly when -20% comes before +50%
(probability 1/2 over uniformly random orderings).
"""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from qtap.research import montecarlo as mc
from qtap.research.validation import path_statistics

APP = Path(__file__).resolve().parents[1] / "src" / "qtap" / "dashboard" / "app.py"


@pytest.fixture
def history():
    return np.random.default_rng(7).normal(0.0004, 0.012, 400)


def test_every_path_is_a_permutation_using_each_return_once(history):
    paths = mc.shuffle_paths(history, 200, len(history), seed=3)          # the generator the analysis uses
    target = Counter(np.round(history, 15))
    for row in paths:
        assert Counter(np.round(row, 15)) == target                       # each return exactly once


def test_repeated_returns_are_each_used_exactly_as_often_as_in_history():
    r = np.r_[np.full(20, 0.01), np.full(15, -0.01), [0.05, -0.03]]
    for row in mc.shuffle_paths(r, 50, len(r), seed=1):
        assert Counter(row.tolist()) == Counter(r.tolist())


def test_identical_start_and_end_wealth(history):
    res = mc.fixed_endpoint_analysis(history, n_paths=300, seed=2, initial_capital=500_000)
    expected = float(np.prod(1 + history))
    assert res.terminal_multiple == pytest.approx(expected, rel=1e-12)
    assert res.terminal_wealth == pytest.approx(expected * 500_000, rel=1e-12)
    assert res.terminal_max_rel_deviation < 1e-12
    for path in res.sample_paths:
        assert path[0] == 500_000 and path[-1] == pytest.approx(expected * 500_000, rel=1e-12)
    for band in res.percentiles.values():                                 # every band starts and ends together
        assert band[0] == pytest.approx(500_000) and band[-1] == pytest.approx(expected * 500_000, rel=1e-12)
    assert res.horizon == len(history)


def test_trajectories_and_drawdowns_differ(history):
    res = mc.fixed_endpoint_analysis(history, n_paths=300, seed=2)
    middle = res.sample_paths[:, len(history) // 2]
    assert np.ptp(middle) > 0 and np.ptp(res.max_drawdown) > 0.01
    assert res.sample_max_drawdown == sorted(res.sample_max_drawdown)    # ranked by drawdown, deepest first


def test_max_drawdowns_match_the_shared_generator(history):
    res = mc.fixed_endpoint_analysis(history, n_paths=150, seed=9)
    paths = mc.shuffle_paths(history, 150, len(history), seed=9)
    assert np.allclose(res.max_drawdown, path_statistics(paths, include_start=True)["max_drawdown"])


KNOWN = np.r_[np.zeros(28), [0.5, -0.2]]   # max drawdown -20% in every order; ends at 1.2x


def test_known_answer_event_probabilities():
    res = mc.fixed_endpoint_analysis(KNOWN, n_paths=4000, seed=0, thresholds=(0.15, 0.20, 0.25))
    deeper_15, deeper_20, deeper_25 = res.drawdown_events
    assert deeper_15.probability == 1.0          # every ordering has a -20% drawdown
    assert deeper_20.probability == 0.0          # "deeper than 20%" is strict: exactly -20% does not count
    assert deeper_25.probability == 0.0
    assert res.terminal_multiple == pytest.approx(1.2)
    below = res.below_start                      # below the start iff -20% comes before +50%: p = 1/2
    assert abs(below.probability - 0.5) < 4 * below.standard_error
    assert below.ci_low < 0.5 < below.ci_high


def test_known_answer_path_statistics():
    wealth = np.array([[1.0, 1.1, 0.99, 1.2, 1.15]])
    risk = mc._path_risk(wealth)
    assert risk["max_drawdown"][0] == pytest.approx(0.99 / 1.1 - 1)      # -10%
    assert risk["below_start"][0]                                         # 0.99 < 1
    assert risk["longest_underwater"][0] == 1                             # only bar 2, then bar 4 separately
    assert risk["underwater_fraction"][0] == pytest.approx(2 / 4)         # bars 2 and 4 of 4


def test_event_probability_standard_error_and_wilson_interval():
    e = mc.event_probability(np.r_[np.ones(30, bool), np.zeros(70, bool)], "x", "y")
    assert (e.count, e.n, e.probability) == (30, 100, 0.3)
    assert e.standard_error == pytest.approx(np.sqrt(0.3 * 0.7 / 100))   # 0.04583
    z = 1.959963984540054
    centre = (0.3 + z * z / 200) / (1 + z * z / 100)
    half = z / (1 + z * z / 100) * np.sqrt(0.21 / 100 + z * z / 40000)
    assert (e.ci_low, e.ci_high) == (pytest.approx(centre - half), pytest.approx(centre + half))
    assert (round(e.ci_low, 4), round(e.ci_high, 4)) == (0.2189, 0.3958)  # standard Wilson values for 30/100
    zero = mc.event_probability(np.zeros(50, bool), "x", "y")
    assert zero.probability == 0 and zero.ci_low == 0 and 0 < zero.ci_high < 0.1


def test_same_seed_reproduces_and_different_seed_reorders(history):
    a = mc.fixed_endpoint_analysis(history, n_paths=100, seed=5)
    b = mc.fixed_endpoint_analysis(history, n_paths=100, seed=5)
    c = mc.fixed_endpoint_analysis(history, n_paths=100, seed=6)
    assert np.array_equal(a.max_drawdown, b.max_drawdown) and np.array_equal(a.sample_paths, b.sample_paths)
    assert not np.array_equal(a.max_drawdown, c.max_drawdown)
    assert a.terminal_multiple == c.terminal_multiple                     # the endpoint never depends on the seed


def test_limits_and_inputs_are_enforced(history):
    with pytest.raises(ValueError, match="number of paths"):
        mc.fixed_endpoint_analysis(history, n_paths=mc.MAX_PATHS + 1)
    long = np.random.default_rng(0).normal(0, 0.01, 2_000)
    with pytest.raises(ValueError, match="cells"):
        mc.fixed_endpoint_analysis(long, n_paths=10_000)                  # 10,000 x 2,000 > MAX_CELLS
    with pytest.raises(ValueError, match="at least 30"):
        mc.fixed_endpoint_analysis(history[:10])
    for bad in [(), (0.0,), (1.0,), (-0.1,), tuple(np.linspace(0.01, 0.5, 11))]:
        with pytest.raises(ValueError, match="thresholds"):
            mc.fixed_endpoint_analysis(history, thresholds=bad)
    with pytest.raises(ValueError, match="-100%"):
        mc.fixed_endpoint_analysis(np.r_[history, -1.5])


def test_existing_modes_are_unchanged(history):
    shuffle = mc.simulate(history, "shuffle", n_paths=100, horizon=len(history), seed=4)
    fixed = mc.fixed_endpoint_analysis(history, n_paths=100, seed=4)
    assert np.allclose(shuffle.max_drawdown, fixed.max_drawdown)          # same generator, same orderings
    assert np.allclose(shuffle.terminal, fixed.terminal_multiple)
    block = mc.simulate(history, "block_bootstrap", n_paths=100, horizon=200, seed=4)
    assert block.max_drawdown.shape == (100,) and block.terminal.std() > 0


def test_service_uses_real_strategy_returns():
    from qtap import services

    r = services.monte_carlo_fixed_endpoint("^NSEI", "ma_rules", n_paths=200, seed=1)
    assert r["config"]["horizon_bars"] == r["history"]["returns"]       # horizon = full history
    assert r["terminal"]["multiple"] == pytest.approx(1 + r["history"]["metrics"]["Total Return"], rel=1e-9)
    assert [e["label"] for e in r["events"]["drawdown"]] == [f"Max drawdown deeper than {h}%" for h in (5, 10, 15, 20)]
    assert "not a forecast" in r["measure"]


# ------------------------------------------------------------------ page
def test_page_mode_hides_the_horizon_and_shows_path_risk():
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    at.sidebar.radio[0].set_value("Monte Carlo Simulation Lab").run()
    at.radio(key="mc_mode").set_value("fixed_endpoint").run()
    assert not [s for s in at.select_slider if s.key == "mc_years"]       # no forward horizon control
    at.select_slider(key="mc_fe_paths").set_value(250)
    at.button(key="mc_fe_run").click().run()
    assert not at.exception, [e.value for e in at.exception]
    labels = {m.label for m in at.metric}
    assert {"Common terminal wealth", "History's max drawdown", "Median max drawdown"} <= labels
    assert not {"P(loss)", "P5 end value", "Median end value"} & labels   # no terminal loss metric here
    events = next(df.value for df in at.dataframe if "Event" in df.value.columns)
    assert list(events["Event"]) == ["Max drawdown deeper than 5%", "Max drawdown deeper than 10%",
                                     "Max drawdown deeper than 15%", "Max drawdown deeper than 20%",
                                     "Falls below initial capital"]
    assert "not a forecast" in "\n".join(w.value for w in at.warning)
    assert any("Permutation-ordering probabilities" in m.value and "Not forecasts" in m.value for m in at.markdown)
