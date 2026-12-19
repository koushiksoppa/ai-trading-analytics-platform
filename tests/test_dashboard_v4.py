"""Dashboard v4: strategy labs, library, comparison, research validation, portfolio analytics."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "src" / "qtap" / "dashboard" / "app.py"


def open_page(name):
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    at.sidebar.radio[0].set_value(name).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def texts(at):
    return "\n".join(str(x.value) for x in list(at.markdown) + list(at.caption) + list(at.warning) + list(at.info)
                     + list(at.error))


def test_navigation_has_the_nine_primary_sections():
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    options = at.sidebar.radio[0].options
    assert options[:9] == ["Market Overview", "Equity Strategy Lab", "Options Strategy Lab", "Strategy Comparison",
                           "Backtesting & Research", "Monte Carlo Simulation Lab", "Risk Analytics",
                           "Portfolio Analytics", "AI Research Assistant"]


def test_equity_lab_default_multi_ma_strategy_renders_chart_and_metrics():
    at = open_page("Equity Strategy Lab")
    labels = {m.label for m in at.metric}
    assert {"Total return", "CAGR", "Sharpe", "Max drawdown", "Trades", "Win rate", "Profit factor"} <= labels
    assert "HISTORICAL DATA" in texts(at)
    assert at.selectbox(key="eq_lib_pick").value == "ma_rules"
    show = at.multiselect(key="eq_show")
    assert {"EMA 9", "EMA 21", "SMA 200"} <= set(show.value)


@pytest.mark.parametrize("key", ["bollinger_reversion", "zscore_reversion", "macd", "donchian_breakout", "pairs"])
def test_equity_lab_strategies(key):
    at = open_page("Equity Strategy Lab")
    at.selectbox(key="eq_lib_pick").set_value(key).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_equity_lab_library_search_and_status_filter():
    at = open_page("Equity Strategy Lab")
    at.text_input(key="eq_lib_q").set_value("bollinger").run()
    pick = at.selectbox(key="eq_lib_pick")
    assert pick.value == "bollinger_reversion" and len(pick.options) == 1
    at.text_input(key="eq_lib_q").set_value("").run()
    at.selectbox(key="eq_lib_status").set_value("Requires additional data").run()
    assert at.selectbox(key="eq_lib_pick").value == "vwap"
    assert "intraday" in texts(at).lower()


def test_equity_lab_next_open_execution_is_reported():
    at = open_page("Equity Strategy Lab")
    at.selectbox(key="eq_exec").set_value("next_open").run()
    assert not at.exception
    assert any("open of bar t+1" in c.value for c in at.caption)


def test_nifty_vs_banknifty_tab():
    at = open_page("Equity Strategy Lab")
    labels = {m.label for m in at.metric}
    assert {"Return correlation", "BANKNIFTY beta to NIFTY"} <= labels


def test_options_lab_library_categories_and_details():
    at = open_page("Options Strategy Lab")
    at.selectbox(key="opt_cat").set_value("Volatility").run()
    assert at.selectbox(key="opt_strategy").value in {"long_straddle", "long_strangle", "call_calendar",
                                                      "put_calendar", "diagonal_spread", "double_calendar",
                                                      "short_straddle", "short_strangle"}
    at.selectbox(key="opt_strategy").set_value("call_calendar").run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert at.selectbox(key="opt_back").value is not None
    assert any("model est." in m.label for m in at.metric)
    at.selectbox(key="opt_cat").set_value("Income & portfolio").run()
    at.selectbox(key="opt_strategy").set_value("covered_call").run()
    assert "index level as a proxy" in texts(at)


def test_options_templates_and_intraday_warning():
    at = open_page("Options Strategy Lab")
    at.selectbox(key="bt_template").set_value("zero_dte_iron_condor").run()
    assert "needs timestamped **intraday** option-chain data" in texts(at)
    at.selectbox(key="bt_template").set_value("dte45_short_strangle").run()
    assert at.selectbox(key="bt_kind_dte45_short_strangle").value == "target_dte"
    run = next(b for b in at.button if b.label == "Run backtest")
    run.click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["opt_bt"]["stats"]["data_source"] == "SIMULATED"


def test_strategy_comparison_preset_runs():
    at = open_page("Strategy Comparison")
    at.selectbox(key="cmp_preset").set_value("NIFTY vs BANKNIFTY (Donchian breakout)").run()
    next(b for b in at.button if b.key == "cmp_run").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert "^NSEBANK breakout" in at.session_state["cmp_result"]["metrics"]
    assert any("Comparison window" in s.value for s in at.subheader)


def test_research_validation_runs_small_grid():
    at = open_page("Backtesting & Research")
    at.selectbox(key="rv_key").set_value("momentum").run()
    at.text_input(key="rv_grid_momentum").set_value("lookback: 63, 126").run()
    next(b for b in at.button if b.key == "rv_run").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert any("not a reliable prediction" in w.value for w in at.warning)
    assert any(m.label.startswith("Test") for m in at.metric)


def test_research_grid_parse_errors_are_shown():
    from qtap.dashboard.research_pages import _parse_grid
    assert _parse_grid("entry_n: 20, 55; exit_n: 10") == {"entry_n": [20, 55], "exit_n": [10]}
    with pytest.raises(ValueError):
        _parse_grid("entry_n 20")


def test_portfolio_page():
    at = open_page("Portfolio Analytics")
    assert {"Effective number of positions", "Largest weight"} <= {m.label for m in at.metric}
    assert "not exchange or broker margin requirements" in texts(at)
