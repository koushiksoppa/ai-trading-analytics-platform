"""Index Options dashboard page: rendering, labels, strategy selection, BANKNIFTY handling, backtest."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from qtap.options.strategies import STRATEGY_LABELS
from test_options import synthetic_chain_df

APP = Path(__file__).resolve().parents[1] / "src" / "qtap" / "dashboard" / "app.py"


def open_options_page(**session):
    at = AppTest.from_file(str(APP), default_timeout=240)
    for k, v in session.items():
        at.session_state[k] = v
    at.run()
    at.sidebar.radio[0].set_value("Options Strategy Lab").run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def texts(at):
    parts = [m.value for m in at.markdown] + [w.value for w in at.warning] + [i.value for i in at.info] + \
            [e.value for e in at.error] + [c.value for c in at.caption]
    return "\n".join(str(p) for p in parts)


@pytest.fixture
def nifty_only_csv(monkeypatch):
    """Patch the file uploader to return a synthetic NIFTY-only chain (mechanics test data, not market data)."""
    df, _ = synthetic_chain_df(n_days=30)
    content = df.drop(columns="data_source").to_csv(index=False).encode()
    fake = SimpleNamespace(getvalue=lambda: content, name="synthetic_nifty_chain.csv", size=len(content))
    monkeypatch.setattr(st, "file_uploader", lambda *a, **k: fake)
    return fake


def test_simulated_nifty_page_renders_with_label():
    at = open_options_page()
    assert at.header[0].value == "Options Strategy Lab"
    body = texts(at)
    assert "SIMULATED DATA" in body and "not NSE quotes" in body
    assert any(m.label == "Delta" for m in at.metric)
    assert any(m.label.startswith("Net premium") for m in at.metric)
    assert any("unverified" in c.value for c in at.caption)


@pytest.mark.parametrize("strategy", list(STRATEGY_LABELS))
def test_every_strategy_renders(strategy):
    at = open_options_page()
    at.selectbox(key="opt_strategy").set_value(strategy).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    labels = {m.label for m in at.metric}
    # multi-expiry strategies label their limits "(model est.)": they are model-dependent estimates
    assert any(l.startswith("Max profit") for l in labels) and any(l.startswith("Max loss") for l in labels)
    assert {"Breakevens", "Theta / day", "Vega / 1% vol"} <= labels


def test_banknifty_simulation_unavailable_is_explained(monkeypatch):
    """Configuration without a BANKNIFTY index series: explained, never replaced by NIFTY."""
    from qtap import services
    from qtap.options import service as opt_service
    from qtap.options.contracts import ContractRegistry
    from test_options import TEST_SPECS
    monkeypatch.setattr(services, "list_datasets", lambda: [])
    monkeypatch.setattr(opt_service, "default_registry", lambda: ContractRegistry(specs=TEST_SPECS))
    at = open_options_page()
    at.radio(key="opt_underlying").set_value("BANKNIFTY").run()
    assert not at.exception
    body = texts(at)
    assert "BANKNIFTY simulation is unavailable" in body and "NIFTY data is not substituted" in body
    assert "SIMULATED DATA" not in body          # nothing was priced
    assert not any(m.label == "Delta" for m in at.metric)


def test_historical_mode_without_file_shows_empty_state():
    at = open_options_page()
    at.radio(key="opt_source").set_value("HISTORICAL").run()
    assert "Upload historical NIFTY or BANKNIFTY option-chain data" in texts(at)


def test_historical_banknifty_missing_from_file_is_not_substituted(nifty_only_csv):
    at = open_options_page()
    at.radio(key="opt_source").set_value("HISTORICAL").run()
    at.radio(key="opt_underlying").set_value("BANKNIFTY").run()
    assert not at.exception
    body = texts(at)
    assert "contains no **BANKNIFTY** rows" in body and "not substituted" in body
    assert "HISTORICAL DATA" not in body and not any(m.label == "Delta" for m in at.metric)


def test_historical_nifty_is_labelled_historical(nifty_only_csv):
    at = open_options_page()
    at.radio(key="opt_source").set_value("HISTORICAL").run()
    assert not at.exception, [e.value for e in at.exception]
    body = texts(at)
    assert "HISTORICAL DATA" in body and "SIMULATED DATA" not in body
    assert "premiums from HISTORICAL data" in body
    assert any(m.label == "Call IV" for m in at.metric)


def test_backtest_runs_and_shows_metrics():
    at = open_options_page()
    run = next(b for b in at.button if b.label == "Run backtest")
    run.click().run()
    assert not at.exception, [e.value for e in at.exception]
    labels = {m.label for m in at.metric}
    assert {"Total return", "Win rate", "Profit factor", "Max drawdown", "Trades"} <= labels
    assert at.session_state["opt_bt"]["stats"]["data_source"] == "SIMULATED"
    assert any(s.value == "Trade history" for s in at.subheader)


def test_unlimited_profit_is_shown_not_na():
    at = open_options_page()
    at.selectbox(key="opt_strategy").set_value("long_call").run()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Max profit"] == "Unlimited" and metrics["Max loss"].startswith("-₹")
