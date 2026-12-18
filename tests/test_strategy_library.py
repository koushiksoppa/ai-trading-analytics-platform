"""Strategy library: completeness, specificity and status honesty."""

from pathlib import Path

import pytest

from qtap.options.strategies import STRATEGY_TEMPLATES, requirements
from qtap.signals.strategies import EQUITY_STRATEGIES
from qtap.strategy_library import CATALOG, STATUSES, categories, get, search, to_markdown
from qtap.strategy_library.catalog import FIELDS


def test_every_implemented_strategy_is_described_and_vice_versa():
    equity_keys = {e.key for e in CATALOG.values() if e.lab == "equity"}
    options_keys = {e.key for e in CATALOG.values() if e.lab == "options"}
    assert set(EQUITY_STRATEGIES) <= equity_keys
    assert {"ma_crossover", "pairs", "vwap"} <= equity_keys
    assert options_keys == set(STRATEGY_TEMPLATES)
    for e in CATALOG.values():
        if e.engine == "equity_rule":
            assert e.key in EQUITY_STRATEGIES, e.key


@pytest.mark.parametrize("key", list(CATALOG))
def test_all_description_fields_present(key):
    e = CATALOG[key]
    for f in FIELDS:
        assert isinstance(getattr(e, f), str) and len(getattr(e, f)) >= 8, (key, f)
    assert e.status in STATUSES and e.backtest


def test_descriptions_are_strategy_specific():
    for f in ("summary", "construction", "entry"):
        values = [getattr(e, f) for e in CATALOG.values()]
        dupes = {v for v in values if values.count(v) > 1}
        assert not dupes, (f, dupes)


def test_status_matches_the_implementation():
    for e in CATALOG.values():
        if e.lab == "options":
            req = requirements(e.key)
            expected = "Payoff simulation available" if req["underlying_leg"] else "Historical backtesting available"
            assert e.status == expected, e.key
    assert get("vwap").status == "Requires additional data"
    assert get("macd").status == "Historical backtesting available"
    assert "futures or ETF" in get("covered_call").backtest


def test_categories_and_search():
    eq, op = categories("equity"), categories("options")
    assert {"Trend following", "Mean reversion", "Breakout", "Volatility", "Statistical arbitrage"} <= set(eq)
    assert {"Directional", "Neutral & range-bound", "Volatility", "Advanced multi-leg",
            "Income & portfolio"} <= set(op)
    assert {e.key for e in search("bollinger")} == {"bollinger_reversion"}
    assert all(e.lab == "options" for e in search("spread", lab="options"))
    assert {e.key for e in search("", lab="options", category="Volatility")} >= {"call_calendar", "long_straddle"}
    assert all(e.status == "Payoff simulation available" for e in search(status="Payoff simulation available"))
    with pytest.raises(KeyError):
        get("martingale")


def test_strategy_reference_doc_is_in_sync():
    doc = Path(__file__).resolve().parents[1] / "docs" / "STRATEGIES.md"
    assert doc.read_text(encoding="utf-8") == to_markdown() + "\n", "run: python -m qtap strategy-docs"
    for e in CATALOG.values():
        assert e.name in doc.read_text(encoding="utf-8")
