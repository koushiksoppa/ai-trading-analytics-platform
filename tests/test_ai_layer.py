"""Agentic layer: tool validation, approvals, grounding, RAG and the orchestrator.

The LLM is a scripted fake (see conftest.FakeLLM), so these tests are offline
and deterministic.
"""

import json

import pytest

from qtap import services
from qtap.ai import agents, orchestrator
from qtap.ai.grounding import check_grounding, extract_claims
from qtap.ai.llm import LLMError, LLMNotConfigured
from qtap.ai.rag import KnowledgeBase, chunk_markdown, default_sources
from qtap.ai.tools import TOOLS, run_tool, tool_schemas, validate_output
from qtap.ai.trace import ExecutionTrace


# ------------------------------------------------------------------ tools
def test_unknown_tool_is_rejected():
    res = run_tool("place_order", {"ticker": "TCS.NS", "qty": 100})
    assert res.status == "error" and "not available" in res.error


@pytest.mark.parametrize("name, args, fragment", [
    ("get_risk_metrics", {"instrument": "TCS.NS; rm -rf /"}, "instrument"),
    ("get_risk_metrics", {"instrument": "TCS.NS", "leverage": 10}, "Extra inputs"),
    ("backtest_strategy", {"instrument": "TCS.NS", "strategy": "martingale"}, "strategy"),
    ("validate_strategy_oos", {"instrument": "TCS.NS", "strategy": "ma_crossover",
                               "param_grid": {"fast": list(range(1, 9)), "slow": list(range(100, 108))}}, "limit is 60"),
    ("correlation_analysis", {"instruments": ["TCS.NS"]}, "at least 2"),
    ("get_risk_metrics", {"instrument": "TCS.NS", "start": "2024-01-01", "end": "2023-01-01"}, "start must be before"),
])
def test_invalid_arguments_never_reach_the_quant_code(name, args, fragment):
    trace = ExecutionTrace("test", "x")
    res = run_tool(name, args, trace)
    assert res.status == "error" and fragment in res.error
    assert trace.steps[-1].status == "error"


def test_malformed_json_arguments():
    assert run_tool("get_risk_metrics", "{not json").error == "arguments are not valid JSON"


def test_service_errors_are_returned_not_raised():
    res = run_tool("get_risk_metrics", {"instrument": "ZZZZ.NS"})
    assert res.status == "error" and "unknown instrument" in res.error


def test_tool_outside_allowed_set_is_rejected():
    res = run_tool("backtest_strategy", {"instrument": "TCS.NS", "strategy": "ma_crossover"},
                   allowed={"market_overview"})
    assert res.status == "error"


def test_consequential_tools_require_approval():
    assert {n for n, t in TOOLS.items() if t.consequential} == {"scan_cointegrated_pairs", "save_research_report"}
    res = run_tool("save_research_report", {"title": "Test", "content_markdown": "# heading\n\nsome content here"})
    assert res.status == "approval_required" and res.output["tool"] == "save_research_report"


def test_successful_tool_output_is_logged_and_json_safe():
    trace = ExecutionTrace("test", "x")
    res = run_tool("market_overview", {"instrument": "reliance.ns"}, trace, agent="market")
    assert res.status == "ok" and res.arguments["instrument"] == "RELIANCE.NS"
    json.dumps(res.output)  # must be serialisable
    assert trace.steps[-1].agent == "market" and trace.steps[-1].duration_ms > 0


def test_validate_output_trims_large_lists():
    out = validate_output({"rows": list(range(5000))}, limit=2000)
    assert out["_truncated"] and len(json.dumps(out)) <= 2000


def test_tool_schemas_are_valid_function_definitions():
    schemas = tool_schemas()
    assert len(schemas) == len(TOOLS)
    for s in schemas:
        assert s["type"] == "function" and s["function"]["parameters"]["type"] == "object"
        json.dumps(s)


# ------------------------------------------------------------------ agents
def test_every_tool_belongs_to_an_agent_and_routing_is_deterministic():
    covered = {t for a in agents.AGENTS.values() for t in a.tools}
    assert covered == set(TOOLS)
    assert agents.route("Is TCS cointegrated with INFY?") == ["quant"]
    assert "backtest" in agents.route("Backtest an RSI mean reversion strategy")
    assert set(agents.route("What is the drawdown and VaR?")) == {"risk"}
    assert agents.route("hello") == ["market", "risk"]


# ------------------------------------------------------------------ grounding
def test_grounding_accepts_rounded_and_percent_forms():
    outputs = [{"Sharpe": 0.4967, "CAGR": 0.17674, "Max Drawdown": -0.4512, "n": 2950}]
    g = check_grounding("Sharpe 0.50, CAGR 17.7% and a max drawdown of 45.1% over 2,950 days in 2024.", outputs)
    assert g["grounded"], g


def test_grounding_flags_invented_numbers():
    g = check_grounding("The strategy returned 23.4% with a Sharpe of 1.85.", [{"CAGR": 0.1767, "Sharpe": 0.4967}])
    assert set(g["ungrounded_numbers"]) == {"23.4%", "1.85"}


def test_grounding_ignores_dates_tickers_and_small_counts():
    claims = extract_claims("On 2024-03-05, RELIANCE.NS and ^NSEI: 3 strategies, step 2, 52-week high, 21d vol, "
                            "run 36859abc.")
    assert claims == []
    assert [c["text"] for c in extract_claims("Sharpe 0.74. Leverage 1.5x, cost 8 bps, 45.1% drawdown")] == \
        ["0.74", "1.5x", "8 bps", "45.1%"]


# ------------------------------------------------------------------ RAG
def test_chunk_markdown_splits_on_headings_and_drops_images():
    chunks = chunk_markdown("# A\n\nalpha text\n\n![x](img.png)\n\n## B\n\nbeta text", "doc.md")
    assert [(c.heading, c.text) for c in chunks] == [("A", "alpha text"), ("B", "beta text")]


def test_knowledge_base_retrieves_relevant_section():
    kb = KnowledgeBase.from_paths(default_sources())
    hits = kb.search("what is expected shortfall CVaR", k=3)
    assert hits and any("CVaR" in h["heading"] for h in hits)
    assert kb.search("   ") == []


def test_search_knowledge_tool():
    res = run_tool("search_knowledge", {"query": "how to read the KPSS test"})
    assert res.status == "ok" and res.output["results"][0]["source"].startswith("docs/knowledge/")


# ------------------------------------------------------------------ workflow
@pytest.fixture(scope="module")
def workflow_result():
    return orchestrator.run_research_workflow("TCS.NS")


def test_workflow_runs_all_agents_without_llm(workflow_result):
    r = workflow_result
    assert r["status"] == "completed" and r["narrative"] is None
    agents_used = {s["agent"] for s in r["trace"]["steps"] if s["kind"] == "tool"}
    assert agents_used == {"market", "quant", "backtest", "risk"}
    assert all(s["status"] == "ok" for s in r["trace"]["steps"] if s["kind"] == "tool")
    for section in ("Market conditions", "Statistical profile", "Strategy evaluation", "Risk assessment",
                    "Assumptions and limitations", "Execution trace", "Not investment advice"):
        assert section in r["report_markdown"]


def test_workflow_numbers_come_from_tools(workflow_result):
    r = workflow_result
    sharpe = r["outputs"]["risk"]["metrics"]["Sharpe"]
    assert f"| Sharpe | {sharpe:.2f} |" in r["report_markdown"]
    g = check_grounding(r["report_markdown"].split("## 6.")[0], list(r["outputs"].values()))
    assert g["grounded"], g


def test_workflow_run_is_persisted(workflow_result):
    run = orchestrator.get_run(workflow_result["run_id"])
    assert run["status"] == "completed" and run["answer"].startswith("# Research report: TCS.NS")


def test_workflow_unknown_instrument_fails_cleanly():
    r = orchestrator.run_research_workflow("NOPE.NS", persist=False)
    assert r["status"] == "failed" and "unknown instrument" in r["error"]


def test_workflow_narrative_is_grounding_checked(fake_llm):
    client = fake_llm(["The asset's Sharpe ratio was 9.99, an exceptional result."])
    r = orchestrator.run_research_workflow("ITC.NS", client=client, persist=False)
    assert r["narrative"]["grounding"]["ungrounded_numbers"] == ["9.99"]
    assert "could not be matched" in r["report_markdown"]
    # the model only ever sees the deterministic findings digest, never raw tools
    sent = client.requests[0]["messages"][1]["content"]
    assert json.loads(sent)["instrument"] == "ITC.NS"


# ------------------------------------------------------------------ assistant loop
def test_ask_requires_configuration():
    with pytest.raises(LLMNotConfigured):
        orchestrator.ask("What is the Sharpe ratio of TCS?")


def test_ask_tool_loop_grounded_answer(fake_llm):
    sharpe = services.get_risk_metrics("TCS.NS")["metrics"]["Sharpe"]
    client = fake_llm([[("get_risk_metrics", {"instrument": "TCS.NS"})],
                       f"TCS.NS had a Sharpe ratio of {sharpe:.2f} over the window."])
    r = orchestrator.ask("What is the Sharpe ratio and drawdown of TCS?", client=client)
    assert r["status"] == "completed" and r["tools_used"] == ["get_risk_metrics"]
    assert r["grounding"]["grounded"] and r["agents"] == ["risk"]
    # the model was only offered the risk agent's tools
    offered = {t["function"]["name"] for t in client.requests[0]["tools"]}
    assert offered == set(agents.AGENTS["risk"].tools)
    # second request carries the tool result back to the model
    tool_msg = client.requests[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and "Sharpe" in tool_msg["content"]


def test_ask_rejects_invented_and_out_of_scope_tools(fake_llm):
    client = fake_llm([[("place_order", {"ticker": "TCS.NS"}), ("backtest_strategy", {"instrument": "TCS.NS",
                                                                                       "strategy": "ma_crossover"})],
                       "I cannot place orders."])
    r = orchestrator.ask("What is the volatility of TCS?", client=client)
    errors = [s for s in r["trace"]["steps"] if s["kind"] == "tool"]
    assert [s["status"] for s in errors] == ["error", "error"]
    assert r["tools_used"] == []


def test_ask_consequential_tool_creates_pending_approval(fake_llm):
    client = fake_llm([[("scan_cointegrated_pairs", {"start": "2023-01-01", "same_sector_only": True})],
                       "I have requested approval for the pairs scan."])
    r = orchestrator.ask("Scan the universe for cointegrated pairs", client=client)
    assert r["status"] == "awaiting_approval" and len(r["approvals"]) == 1
    approval = r["approvals"][0]
    assert approval["status"] == "pending" and approval["tool_name"] == "scan_cointegrated_pairs"
    assert "approval_id" in client.requests[1]["messages"][-1]["content"]
    assert any(a["id"] == approval["id"] for a in orchestrator.list_approvals("pending"))

    done = orchestrator.decide_approval(approval["id"], approve=True)
    assert done["status"] == "executed" and "pairs" in done["result"]
    with pytest.raises(ValueError, match="already executed"):
        orchestrator.decide_approval(approval["id"], approve=True)


def test_rejected_approval_never_executes(fake_llm):
    req = orchestrator.create_approval(None, "save_research_report",
                                       {"title": "x report", "content_markdown": "# never written to disk"}, "test")
    out = orchestrator.decide_approval(req["id"], approve=False)
    assert out["status"] == "rejected" and out["result"] is None
    with pytest.raises(ValueError):
        orchestrator.create_approval(None, "get_risk_metrics", {}, "not consequential")


def test_ask_stops_after_round_limit(fake_llm):
    loop = [[("list_instruments", {})]] * 20
    with pytest.raises(LLMError, match="too many steps"):
        orchestrator.ask("overview of the market", client=fake_llm(loop))
