"""Headless smoke test: every dashboard page renders without an exception."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "src" / "qtap" / "dashboard" / "app.py"
PAGES = ["Market Overview", "Equity Strategy Lab", "Risk Analytics", "Statistical Research",
         "AI Research Workflow", "AI Research Assistant", "Datasets & Knowledge", "Options Strategy Lab",
         "Strategy Comparison", "Backtesting & Research", "Portfolio Analytics", "Monte Carlo Simulation Lab",
         "Fundamental Analysis"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.header[0].value


def test_workflow_button_produces_report():
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    at.sidebar.radio[0].set_value("AI Research Workflow").run()
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Research report" in m.value for m in at.markdown)
