"""Monte Carlo Simulation Lab page (Streamlit AppTest, real snapshot data)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "src" / "qtap" / "dashboard" / "app.py"
PAGE = "Monte Carlo Simulation Lab"


def open_page():
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    at.sidebar.radio[0].set_value(PAGE).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def texts(at):
    return "\n".join(str(x.value) for x in list(at.markdown) + list(at.caption) + list(at.warning) + list(at.info)
                     + list(at.error))


def run(at):
    at.button(key="mc_run").click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_page_explains_and_waits_for_run():
    at = open_page()
    assert at.header[0].value == PAGE
    assert "not predictions or guaranteed future outcomes" in texts(at)
    assert "Stationary block bootstrap" in texts(at)
    assert not at.metric


def test_block_bootstrap_run_shows_kpis_charts_and_disclaimer():
    at = open_page()
    at.select_slider(key="mc_paths").set_value(500)
    at.select_slider(key="mc_years").set_value(1)
    run(at)
    labels = {m.label for m in at.metric}
    assert {"Paths", "P(loss)", "Median end value", "P5 end value", "Median CAGR", "Median max DD",
            "Tail max DD"} <= labels
    assert next(m for m in at.metric if m.label == "Paths").value == "500"
    assert "HISTORICAL DATA" in texts(at)
    assert "not predictions" in "\n".join(w.value for w in at.warning)
    charts = at.get("plotly_chart")
    assert len(charts) == 4  # fan, terminal wealth, max drawdown, CAGR


def test_shuffle_run_and_switching_settings_flags_stale_results():
    at = open_page()
    at.radio(key="mc_method").set_value("shuffle").run()
    assert at.number_input(key="mc_block").disabled
    assert "removes all time-series dependence" in texts(at)
    at.select_slider(key="mc_paths").set_value(250)
    at.select_slider(key="mc_years").set_value(1)
    run(at)
    assert "resampled with the **random shuffle bootstrap**" in texts(at)
    at.number_input(key="mc_seed").set_value(7).run()
    assert "Settings changed since the last run" in texts(at)


def test_short_history_shows_helpful_errors_not_exceptions():
    at = open_page()
    at.date_input(key="mc_start").set_value("2024-01-01")
    at.date_input(key="mc_end").set_value("2024-02-15")
    run(at)  # the default MA strategy never enters within six weeks
    assert at.error and "never held a position" in at.error[0].value
    assert not at.metric
    at.selectbox(key="mc_key").set_value("buy_hold")
    at.number_input(key="mc_block").set_value(100)
    run(at)
    assert at.error and "block size 100" in at.error[0].value
    assert not at.metric
    at.date_input(key="mc_end").set_value("2023-06-01")
    run(at)
    assert at.error and "before" in at.error[0].value


def test_csv_exports_match_the_simulation():
    import io

    import pandas as pd

    from qtap import services
    from qtap.dashboard.monte_carlo_page import paths_csv, summary_csv

    r = services.monte_carlo_lab("^NSEI", services.BUY_AND_HOLD, method="shuffle", n_paths=120, horizon_bars=252,
                                 seed=3, initial_capital=500_000)
    paths = pd.read_csv(io.BytesIO(paths_csv(r)))
    assert len(paths) == 120 and paths["path"].tolist() == list(range(1, 121))
    assert paths["terminal_wealth"].tolist() == pytest.approx(r["distributions"]["terminal_wealth"])
    assert paths["max_drawdown"].tolist() == pytest.approx(r["distributions"]["max_drawdown"])
    assert paths["total_return"].tolist() == pytest.approx((paths["terminal_wealth"] / 500_000 - 1).tolist())
    assert (paths["seed"] == 3).all() and (paths["method"] == "shuffle").all()
    assert (paths["terminal_wealth"] < 500_000).mean() == pytest.approx(r["kpis"]["prob_loss"])
    summary = pd.read_csv(io.BytesIO(summary_csv(r)), index_col="percentile")
    assert list(summary.index) == ["p5", "p25", "p50", "p75", "p95"]
    assert summary.loc["p50", "Terminal wealth"] == pytest.approx(r["kpis"]["median_terminal"])
    assert summary.loc["p5", "Max drawdown"] == pytest.approx(r["kpis"]["tail_max_drawdown"])
