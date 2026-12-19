"""Fundamental Research Agent: digest construction, grounding, policy checks and the LLM call. Offline.

The fundamentals are SYNTHETIC (built with the dashboard test fixtures over httpx.MockTransport) and the LLM
is the scripted FakeLLM from conftest: no network, no API key.
"""

import json

import httpx
import pytest

from qtap import services
from qtap.ai.llm import LLMNotConfigured
from qtap.fundamentals import research
from qtap.fundamentals.client import DalalOSClient
from qtap.settings import Settings, get_settings

from test_fundamentals_dashboard import FAKE_KEY, Router   # noqa: E402 - synthetic fixtures

GROQ_KEY = "gsk_" + "fakeTestKey0" * 4


@pytest.fixture
def loaded(monkeypatch, tmp_path):
    monkeypatch.setenv("DALALOS_API_KEY", FAKE_KEY)
    monkeypatch.setenv("DALALOS_CACHE_DIR", str(tmp_path / "cache"))
    get_settings.cache_clear()
    router = Router()
    monkeypatch.setattr(services, "make_fundamentals_client",
                        lambda: DalalOSClient.from_settings(transport=httpx.MockTransport(router)))
    result = services.load_fundamentals("TCS")
    result.update(services.load_corporate_events("TCS", 5))
    result.update(services.load_peers("TCS", 8))
    yield result, router
    monkeypatch.undo()
    get_settings.cache_clear()


@pytest.fixture
def groq(monkeypatch):
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_digest_carries_only_ok_values_with_provenance(loaded):
    digest = research.build_digest(loaded[0])
    assert digest["company"]["name"] == "Synthetic Software Ltd" and digest["symbol"] == "TCS"
    assert digest["statements"]["served_statement_type"] == "consolidated"
    assert set(digest["sources"]) == {"profile", "financials", "shareholding", "corporate_actions", "dividends",
                                      "peers"}
    for section in ("growth", "profitability", "financial_health", "valuation", "shareholding"):
        for m in digest[section]:
            assert ("value" in m) == (m["status"] == "ok"), m       # no value for a non-ok metric
            assert "origin" in m and ("reason" in m or m["status"] == "ok")
    growth = {m["name"]: m for m in digest["growth"]}
    assert growth["revenue_growth_yoy"]["value"] == pytest.approx(650 / 600 - 1)
    assert growth["revenue_growth_yoy"]["period_end"] == "2026-09-30"
    roe = {m["name"]: m for m in digest["financial_health"]}.get("roe")
    assert roe is None or "value" not in roe                        # quarterly data: no annual ROE value


def test_digest_keeps_phase4_data_as_reported(loaded):
    digest = research.build_digest(loaded[0])
    split = next(a for a in digest["corporate_actions"] if a["event_type"] == "split")
    assert split["ratio_text_as_reported"] == "10:1" and "amount_as_reported" not in split
    assert digest["dividends"]["trailing_12m_dividend"] == 34.0 and "yield" in digest["dividends"]["note"]
    assert "dividend_yield" not in json.dumps(digest["dividends"]).replace("dividend yield", "")
    rows = {r["nse_symbol"]: r for r in digest["peers"]["rows"]}
    assert rows["PTWO"]["basis_vs_query"] == "different" and "pe" not in rows["PTWO"]["comparable"]
    assert "roe" not in rows["PONE"]["comparable"] and "roe" in rows["PONE"]["withheld"]


def test_digest_lists_sections_that_were_not_loaded(loaded):
    result = dict(loaded[0])
    for key in ("corporate_actions", "dividends", "peers"):
        result.pop(key)
    missing = research.build_digest(result)["missing_sections"]
    assert "corporate actions (not loaded)" in missing and "peer comparison (not loaded)" in missing


def test_digest_is_deterministic(loaded):
    assert json.dumps(research.build_digest(loaded[0])) == json.dumps(research.build_digest(loaded[0]))


GOOD = "\n".join(f"## {s}\nText for {s.lower()}." for s in research.SECTIONS).replace(
    "Text for revenue and earnings growth.", "Revenue grew 8.3% YoY in the quarter ending 2026-09-30 (calculated "
    "by QTAP).")


def test_review_flags_invented_numbers_missing_sections_and_recommendations(loaded):
    digest = research.build_digest(loaded[0])
    ok = research.review(GOOD, digest)
    assert ok["grounding"]["grounded"] and ok["missing_sections"] == [] and ok["policy_flags"] == []
    bad = research.review("## Valuation\nWe recommend to buy with a target price of 4,200. Margins are 31.7%.",
                          digest)
    assert "31.7%" in bad["grounding"]["ungrounded_numbers"] and "4,200" in bad["grounding"]["ungrounded_numbers"]
    assert len(bad["missing_sections"]) == 9
    assert any("recommend" in f.lower() for f in bad["policy_flags"])
    assert any("target price" in f.lower() for f in bad["policy_flags"])


def test_generate_report_sends_the_digest_without_tools(loaded, groq, fake_llm):
    result, router = loaded
    before = len(router.requests)
    client = fake_llm([GOOD])
    rep = services.fundamental_research_report(result, client=client)
    sent = client.requests[0]
    assert sent["model"] == "openai/gpt-oss-120b" and "tools" not in sent and "tool_choice" not in sent
    assert json.loads(sent["messages"][1]["content"]) == rep["digest"]
    assert "Balanced research conclusion" in sent["messages"][0]["content"]
    assert rep["grounding"]["grounded"] and rep["missing_sections"] == [] and rep["provider"] == "groq"
    assert "Not investment advice" in rep["disclaimer"]
    assert len(router.requests) == before                            # no DalalOS call


def test_generate_report_records_the_run(loaded, groq, fake_llm):
    from qtap.ai.orchestrator import get_run

    rep = services.fundamental_research_report(loaded[0], client=fake_llm([GOOD]))
    run = get_run(rep["run_id"])
    assert run["mode"] == "fundamental_research" and run["model"] == "openai/gpt-oss-120b"
    assert GROQ_KEY not in json.dumps(run)


def test_report_needs_a_configured_llm(loaded):
    with pytest.raises(services.ServiceError, match="OPENAI_API_KEY"):
        services.fundamental_research_report(loaded[0])
    with pytest.raises(LLMNotConfigured):
        research.generate_report(research.build_digest(loaded[0]))


def test_provider_errors_are_safe(loaded, groq):
    import openai

    class Failing:
        def __init__(self):
            self.chat = self
            self.completions = self

        def create(self, **kw):
            response = httpx.Response(401, request=httpx.Request("POST", "https://api.groq.com/openai/v1/x"))
            raise openai.AuthenticationError(f"bad key {GROQ_KEY}", response=response, body=None)

    with pytest.raises(services.ServiceError) as exc:
        services.fundamental_research_report(loaded[0], client=Failing())
    assert "Groq API key was rejected" in str(exc.value) and GROQ_KEY not in str(exc.value)


def test_public_deployment_blocks_the_report(loaded, groq, monkeypatch, fake_llm):
    monkeypatch.setenv("PUBLIC_DEPLOYMENT", "true")
    get_settings.cache_clear()
    with pytest.raises(services.ServiceError, match="private"):
        services.fundamental_research_report(loaded[0], client=fake_llm([GOOD]))


def test_price_derived_figures_never_reach_the_llm_provider(loaded):
    digest = research.build_digest(loaded[0])
    assert not {m["name"] for m in digest["valuation"]} & research.PRICE_DERIVED_METRICS
    assert {m["name"] for m in digest["valuation"]} >= {"face_value", "bse_reported_roe"}   # filing data kept
    for row in digest["peers"]["rows"]:
        assert not set(row["comparable"]) & research.PRICE_DERIVED_PEER_FIELDS
        assert not set(row["withheld"]) & research.PRICE_DERIVED_PEER_FIELDS
    text = json.dumps(digest)
    for value in ("3500.0", "12500000000000", "1.25e+13", "25.0", "\"pe\"", "market_cap\": 1"):
        assert value not in text, value                           # profile price, market cap and P/E absent
    assert digest["valuation_note"].startswith("Price-derived figures")


@pytest.mark.parametrize("text", [
    "We recommend buying the stock.", "Strong buy rating.", "Our target price is 4,200.",
    "A price target of 4,200 is reasonable.", "The stock will outperform peers.", "Returns are guaranteed.",
    "Investors should buy on dips.", "We rate it a Hold.", "Accumulate below 3,000.",
    "Expect 20% upside over 12 months.", "Fair value of 3,900.", "The expected return is 12%.", "Rated Overweight."])
def test_recommendation_and_forecast_language_is_flagged(text):
    assert research.review(text, {})["policy_flags"]


@pytest.mark.parametrize("text", [
    "Revenue grew 8.3% YoY (calculated by QTAP).", "The buyback was announced in 2025.",
    "Promoter holding fell 1.0 pp.", "No recommendation is made.", "The company may add capacity.",
    "Margins held at 20.0% in the quarter ending 2026-09-30.", "Bonus 1:1 was issued."])
def test_neutral_research_language_is_not_flagged(text):
    assert research.review(text, {})["policy_flags"] == []
