"""Single orchestrator for the agentic research layer.

Two entry points:

* ``run_research_workflow``: a fixed, deterministic pipeline through the five
  agent capabilities (market -> quant -> backtest -> risk -> reporting). It
  needs no LLM, so every number in the report comes straight from a tool.
  If an OpenAI key is configured, an optional narrative summary is
  added and grounding-checked.
* ``ask``: conversational research assistant. The model may call only the
  tools of the agents routed for the question. Consequential tools create a
  pending ``ApprovalRequest`` instead of running.

The application calculates; the model explains.
"""

import json
import logging
from typing import Any

from qtap.ai import agents as agent_registry
from qtap.ai.grounding import check_grounding
from qtap.ai.llm import LLMError, build_client, describe_error
from qtap.ai.tools import TOOLS, run_tool, tool_schemas
from qtap.ai.trace import ExecutionTrace, Timer, TraceStep
from qtap.config import BENCHMARK
from qtap.settings import get_settings

logger = logging.getLogger("qtap.ai")

DISCLAIMER = ("Research output on historical data. Not investment advice. Past performance, including "
              "backtested performance, does not indicate future results.")

MAX_HISTORY_MESSAGES = 12

OOS_GRID = {"fast": [10, 20, 50], "slow": [100, 150, 200]}


# ====================================================================== formatting
def _pct(x, d=1):
    return "n/a" if x is None else f"{x * 100:.{d}f}%"


def _num(x, d=2):
    return "n/a" if x is None else f"{x:.{d}f}"


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


# ====================================================================== risk flags
def derive_risk_flags(out: dict) -> list[dict]:
    """Deterministic rules over tool outputs -> list of {severity, area, message}."""
    flags = []

    def add(sev, area, msg):
        flags.append({"severity": sev, "area": area, "message": msg})

    m = _get(out, "risk", "metrics") or {}
    mdd, sharpe, beta = m.get("Max Drawdown"), m.get("Sharpe"), m.get("Beta")
    if mdd is not None and mdd < -0.30:
        add("high", "drawdown", f"Deep historical drawdown of {_pct(mdd)} over the analysed window.")
    if sharpe is not None and sharpe < 0:
        add("medium", "return", f"Sharpe ratio {_num(sharpe)}: return did not exceed the 6.5% risk-free rate.")
    if beta is not None and beta > 1.2:
        add("medium", "market", f"High market sensitivity (beta {_num(beta)}).")

    ov = out.get("market") or {}
    if ov.get("volatility_regime") == "ELEVATED":
        add("medium", "volatility", f"Volatility regime elevated: 21-day {_pct(ov.get('volatility_21d_ann'))} "
                                    f"vs 1-year {_pct(ov.get('volatility_1y_ann'))}.")
    if (ov.get("unusual_moves_3m") or 0) >= 3:
        add("low", "market", f"{ov['unusual_moves_3m']} unusual price/volume moves in the last 3 months.")

    dist = out.get("distribution") or {}
    if _get(dist, "jarque_bera", "reject_normality") and (dist.get("excess_kurtosis") or 0) > 1:
        msg = (f"Fat-tailed returns (excess kurtosis {_num(dist.get('excess_kurtosis'))}): "
               f"{_pct(dist.get('share_beyond_3sd'), 2)} of days moved more than 3 standard deviations vs "
               f"{_pct(dist.get('normal_share_beyond_3sd'), 2)} under a normal distribution.")
        v99 = _get(out, "risk", "var_99_1d") or {}
        if (v99.get("historical") or 0) > (v99.get("gaussian") or 0) > 0:
            msg += (f" At 99%, Gaussian VaR {_pct(v99['gaussian'], 2)} understates historical VaR "
                    f"{_pct(v99['historical'], 2)}.")
        add("medium", "tail risk", msg)

    mt = out.get("mean_test") or {}
    if mt and not mt.get("reject_null"):
        add("low", "evidence", f"Mean daily return is not statistically different from zero "
                               f"(p = {_num(mt.get('p_value'), 3)}); the historical drift is weak evidence.")

    comp = _get(out, "comparison", "strategies") or {}
    bh = _get(comp, "buy_and_hold", "Sharpe")
    strat = {k: v.get("Sharpe") for k, v in comp.items() if k != "buy_and_hold" and v.get("Sharpe") is not None}
    if bh is not None and strat and max(strat.values()) <= bh:
        add("medium", "strategy", f"No tested strategy beat buy & hold on Sharpe ratio ({_num(bh)}) after costs.")

    oos = out.get("oos") or {}
    if oos.get("test_score") is not None and oos.get("train_score") is not None:
        if oos["test_score"] < oos["train_score"] - 0.3 or oos["test_score"] < 0:
            add("medium", "overfitting", f"Out-of-sample Sharpe {_num(oos['test_score'])} vs in-sample "
                                         f"{_num(oos['train_score'])}: performance did not hold up on unseen data.")
        if oos.get("test_rank") and oos.get("n_candidates") and oos["test_rank"] > oos["n_candidates"] / 2:
            add("low", "overfitting", f"Parameters chosen in-sample ranked {oos['test_rank']} of "
                                      f"{oos['n_candidates']} on the test window.")
    return flags


# ====================================================================== report
def _strategy_table(comp: dict) -> str:
    rows = ["| Strategy | CAGR | Volatility | Sharpe | Max drawdown | Trades | Win rate | Turnover/yr |",
            "|---|---|---|---|---|---|---|---|"]
    for name, m in comp.items():
        trades = m.get("n_trades")
        rows.append(f"| {name} | {_pct(m.get('CAGR'))} | {_pct(m.get('Volatility'))} | {_num(m.get('Sharpe'))} | "
                    f"{_pct(m.get('Max Drawdown'))} | {int(trades) if trades is not None else '-'} | "
                    f"{_pct(m.get('win_rate'), 0) if m.get('win_rate') is not None else '-'} | "
                    f"{_num(m.get('Ann. Turnover'), 1) if m.get('Ann. Turnover') is not None else '-'} |")
    return "\n".join(rows)


def build_report(instrument: str, out: dict, flags: list[dict], trace: ExecutionTrace,
                 narrative: dict | None = None) -> str:
    ov, risk, dist = out.get("market") or {}, out.get("risk") or {}, out.get("distribution") or {}
    L = [f"# Research report: {instrument}", "",
         f"*Data as of {ov.get('as_of', 'n/a')}. Run `{trace.run_id[:8]}`. {DISCLAIMER}*", ""]

    if narrative and narrative.get("text"):
        L += ["## Executive summary (AI-generated, grounding-checked)", "", narrative["text"], ""]
        g = narrative.get("grounding") or {}
        L.append("> Grounding check: every number matches a tool output." if g.get("grounded") else
                 f"> Grounding check: these numbers could not be matched to a tool output and should be "
                 f"verified: {', '.join(g.get('ungrounded_numbers', []))}")
        L.append("")

    L += ["## 1. Market conditions (Market Research Agent)", ""]
    if ov:
        L += [f"- Last close {_num(ov.get('last_close'))}; returns 1m {_pct(ov.get('return_1m'))}, "
              f"3m {_pct(ov.get('return_3m'))}, 1y {_pct(ov.get('return_1y'))}.",
              f"- 52-week range {_num(ov.get('low_52w'))} - {_num(ov.get('high_52w'))}; "
              f"{_pct(ov.get('pct_below_52w_high'))} from the 52-week high.",
              f"- Rule-based trend label: **{ov.get('trend_label')}** (RSI {_num(ov.get('rsi_14'), 1)}; "
              f"long-term regime: {ov.get('long_term_regime') or 'n/a'}). This label is descriptive and "
              "has not been validated as a predictive signal.",
              f"- Volatility regime **{ov.get('volatility_regime')}** (21-day {_pct(ov.get('volatility_21d_ann'))} "
              f"vs 1-year {_pct(ov.get('volatility_1y_ann'))}); 1-year max drawdown {_pct(ov.get('max_drawdown_1y'))}.",
              f"- Unusual moves in the last 3 months: {ov.get('unusual_moves_3m')}."]
    else:
        L.append("- Market overview unavailable (see trace).")
    um = out.get("unusual") or {}
    if um.get("most_recent"):
        L += ["", "Most recent flagged moves (return z-score above 3, or volume above 3x the trailing median):", "",
              "| Date | Return | z-score | Volume / median |", "|---|---|---|---|"]
        L += [f"| {r['date']} | {_pct(r.get('return'), 2)} | {_num(r.get('return_z'), 1)} | "
              f"{_num(r.get('volume_ratio'), 1)}x |" for r in um["most_recent"][-5:]]

    L += ["", "## 2. Statistical profile (Quantitative Research Agent)", ""]
    for key, label in (("stationarity_price", "Log price"), ("stationarity_returns", "Log returns")):
        s = out.get(key)
        if s:
            L.append(f"- {label}: **{s['verdict']}** - ADF p = {_num(_get(s, 'adf', 'p_value'), 4)}, "
                     f"KPSS p = {_num(_get(s, 'kpss', 'p_value'), 4)}. {s['interpretation']}")
    if dist:
        L.append(f"- Return distribution: skew {_num(dist.get('skew'))}, excess kurtosis "
                 f"{_num(dist.get('excess_kurtosis'))}. {dist.get('interpretation')}")
    if out.get("mean_test"):
        L.append(f"- Mean return test: {out['mean_test']['interpretation']}")
    reg = out.get("regression")
    if reg:
        L.append(f"- Market model vs {reg['benchmark']}: beta {_num(reg.get('beta'))}, annualised alpha "
                 f"{_pct(reg.get('alpha_annualised'))} (p = {_num(_get(reg, 'coefficients', 'const', 'p_value'), 3)}), "
                 f"R-squared {_num(reg.get('r_squared'), 3)}.")

    L += ["", "## 3. Strategy evaluation (Backtesting Agent)", ""]
    comp = out.get("comparison")
    if comp:
        L += [f"Net of {comp['costs_bps_per_unit_turnover']:.0f} bps per unit turnover, 1-bar execution lag, "
              "common evaluation window. In-sample with fixed default parameters.", "",
              _strategy_table(comp["strategies"]), ""]
    oos = out.get("oos")
    if oos:
        label = "SMA crossover" if oos["strategy"] == "ma_crossover" else oos["strategy"]
        L += [f"**Out-of-sample check** ({label}, {oos['n_candidates']} parameter sets, split "
              f"{oos['split_date']}): chosen {oos['chosen_params']} with training Sharpe "
              f"{_num(oos['train_score'])}; test Sharpe **{_num(oos['test_score'])}** (rank {oos['test_rank']} of "
              f"{oos['n_candidates']} on the test window). Buy & hold test Sharpe "
              f"{_num(_get(oos, 'buy_and_hold_test_metrics', 'Sharpe'))}.", ""]

    L += ["## 4. Risk assessment (Risk Analysis Agent)", ""]
    m = risk.get("metrics") or {}
    if m:
        var = risk.get("var_95_1d") or {}
        L += ["| Metric | Value |", "|---|---|",
              f"| CAGR | {_pct(m.get('CAGR'))} |", f"| Volatility | {_pct(m.get('Volatility'))} |",
              f"| Sharpe | {_num(m.get('Sharpe'))} |", f"| Sortino | {_num(m.get('Sortino'))} |",
              f"| Max drawdown | {_pct(m.get('Max Drawdown'))} |",
              f"| VaR 95% 1d (historical / Gaussian / Cornish-Fisher) | {_pct(var.get('historical'), 2)} / "
              f"{_pct(var.get('gaussian'), 2)} / {_pct(var.get('cornish-fisher'), 2)} |",
              f"| CVaR 95% 1d | {_pct(m.get('CVaR 95% (1d)'), 2)} |",
              f"| VaR 99% 1d (historical / Gaussian) | {_pct(_get(risk, 'var_99_1d', 'historical'), 2)} / "
              f"{_pct(_get(risk, 'var_99_1d', 'gaussian'), 2)} |",
              f"| Beta vs {risk.get('benchmark') or '-'} | {_num(m.get('Beta'))} |",
              "", f"Window {risk.get('window_start')} to {risk.get('window_end')} ({risk.get('n_obs')} days).", ""]
    L += ["**Risk flags**", ""]
    L += [f"- [{f['severity'].upper()}] {f['area']}: {f['message']}" for f in flags] or ["- No rule-based flags raised."]

    L += ["", "## 5. Assumptions and limitations", "",
          "- Daily bars from a Yahoo Finance snapshot (split/dividend adjusted); not institutional-grade data.",
          "- Costs: 3 bps commission + 5 bps slippage per unit turnover; no market impact or borrow cost.",
          "- Survivorship bias: the universe is today's NIFTY 50 membership; single-stock results describe one "
          "surviving company.",
          "- Strategy comparison uses fixed parameters (in-sample); only the train/test check is out of sample.",
          "- Statistical tests assume the sample is representative; structural breaks weaken conclusions.", "",
          "## 6. Execution trace", "", "| # | Agent | Tool | Status | ms |", "|---|---|---|---|---|"]
    L += [f"| {i} | {s.agent or '-'} | {s.name} | {s.status}{' - ' + s.error if s.error else ''} | {s.duration_ms:.0f} |"
          for i, s in enumerate(trace.steps, 1) if s.kind in ("tool", "llm")]
    return "\n".join(L) + "\n"


# ====================================================================== narrative
NARRATIVE_PROMPT = """You are the Financial Reporting Agent of a quantitative research platform.
Write a concise executive summary (120-200 words, 3 short paragraphs) of the findings JSON you are given.
Rules:
- Use ONLY numbers present in the JSON. Do not compute, round differently, or invent any figure.
- Never claim a strategy will be profitable; describe historical, backtested results only.
- Mention the most important risk flags and the out-of-sample result.
- Distinguish statistical evidence from interpretation. No investment advice, no buy/sell recommendations.
"""


def _narrative(findings: dict, trace: ExecutionTrace, client) -> dict:
    settings = get_settings()
    with Timer() as t:
        try:
            resp = client.chat.completions.create(
                model=settings.llm_model, temperature=0.2,
                messages=[{"role": "system", "content": NARRATIVE_PROMPT},
                          {"role": "user", "content": json.dumps(findings, default=str)}])
            text = (resp.choices[0].message.content or "").strip()
        except Exception as exc:  # noqa: BLE001
            trace.add(TraceStep(kind="llm", name="narrative", agent="reporting", status="error",
                                error=describe_error(exc)))
            return {"text": None, "error": describe_error(exc)}
    grounding = check_grounding(text, [findings])
    trace.add(TraceStep(kind="llm", name="narrative", agent="reporting", duration_ms=round(t.ms, 1),
                        summary=f"{settings.provider_label} {settings.llm_model}: {len(text)} chars; "
                                f"grounded={grounding['grounded']}"))
    return {"text": text, "grounding": grounding, "model": settings.llm_model, "provider": settings.provider}


def _findings_digest(instrument: str, out: dict, flags: list[dict]) -> dict:
    """The compact, fully deterministic facts handed to the narrative model."""
    comp = _get(out, "comparison", "strategies") or {}
    return {
        "instrument": instrument,
        "market": {k: (out.get("market") or {}).get(k) for k in (
            "as_of", "last_close", "return_1y", "trend_label", "volatility_regime", "volatility_21d_ann",
            "volatility_1y_ann", "max_drawdown_1y", "unusual_moves_3m")},
        "risk": {k: _get(out, "risk", "metrics", k) for k in (
            "CAGR", "Volatility", "Sharpe", "Sortino", "Max Drawdown", "CVaR 95% (1d)", "Beta")},
        "var_95_1d": _get(out, "risk", "var_95_1d"),
        "stationarity": {"log_price": _get(out, "stationarity_price", "verdict"),
                         "log_returns": _get(out, "stationarity_returns", "verdict")},
        "distribution": {k: (out.get("distribution") or {}).get(k) for k in ("skew", "excess_kurtosis")},
        "mean_return_test_p": _get(out, "mean_test", "p_value"),
        "strategies_sharpe": {k: v.get("Sharpe") for k, v in comp.items()},
        "strategies_cagr": {k: v.get("CAGR") for k, v in comp.items()},
        "out_of_sample": {k: (out.get("oos") or {}).get(k) for k in (
            "strategy", "chosen_params", "train_score", "test_score", "test_rank", "n_candidates", "split_date")},
        "risk_flags": [f["message"] for f in flags],
    }


# ====================================================================== workflow
def run_research_workflow(instrument: str, benchmark: str = BENCHMARK, narrative: bool = True,
                          client: Any | None = None, persist: bool = True) -> dict:
    trace = ExecutionTrace(mode="workflow", request=f"research workflow: {instrument}")
    out: dict[str, Any] = {}

    def step(key, agent, tool, **args):
        res = run_tool(tool, args, trace, agent=agent)
        if res.status == "ok":
            out[key] = res.output
        return res

    first = step("market", "market", "market_overview", instrument=instrument)
    if first.status != "ok":
        result = {"run_id": trace.run_id, "status": "failed", "error": first.error, "trace": trace.to_dict(False)}
        if persist:
            _save_run(trace, "failed", first.error, None)
        return result
    step("unusual", "market", "detect_unusual_moves", instrument=instrument)

    step("stationarity_price", "quant", "stationarity_test", instrument=instrument, series="log_price")
    step("stationarity_returns", "quant", "stationarity_test", instrument=instrument, series="log_returns")
    step("distribution", "quant", "return_distribution", instrument=instrument)
    step("mean_test", "quant", "mean_return_test", instrument=instrument)
    bench_ok = benchmark and instrument.upper() != benchmark.upper()
    if bench_ok:
        step("regression", "quant", "market_regression", instrument=instrument, benchmark=benchmark)

    step("comparison", "backtest", "compare_strategies", instrument=instrument)
    step("oos", "backtest", "validate_strategy_oos", instrument=instrument, strategy="ma_crossover",
         param_grid=OOS_GRID)

    step("risk", "risk", "get_risk_metrics", instrument=instrument, benchmark=benchmark if bench_ok else None)
    flags = derive_risk_flags(out)
    trace.note(f"{len(flags)} risk flags derived by deterministic rules", agent="risk")

    findings = _findings_digest(first.output.get("ticker", instrument), out, flags)
    story = None
    settings = get_settings()
    if narrative and (client is not None or settings.llm_configured):
        try:
            story = _narrative(findings, trace, client or build_client(settings))
        except LLMError as exc:
            story = {"text": None, "error": str(exc)}
    elif narrative:
        trace.note(f"narrative skipped: {settings.llm_status}", agent="reporting")

    report = build_report(findings["instrument"], out, flags, trace, story)
    trace.add(TraceStep(kind="note", name="build_report", agent="reporting", summary=f"{len(report)} chars"))
    status = "completed"
    if persist:
        _save_run(trace, status, report, story.get("model") if story else None)
    return {"run_id": trace.run_id, "status": status, "instrument": findings["instrument"],
            "report_markdown": report, "findings": findings, "risk_flags": flags,
            "narrative": story, "outputs": out, "trace": trace.to_dict(include_outputs=False)}


# ====================================================================== assistant
SYSTEM_PROMPT = """You are the AI research assistant of a quantitative finance research platform
covering NSE (NIFTY 50) equities and user-uploaded OHLCV datasets.

You coordinate specialised capabilities (market research, quantitative research, backtesting,
risk analysis, reporting) by calling the tools provided. The platform calculates; you explain.

GROUNDING RULES
- Every number you state must appear in a tool result from this conversation. Quote it at the
  same precision or rounded; never compute, estimate or recall figures yourself.
- If a tool does not return what is needed, say it is unavailable. Never invent metrics.
- Use search_knowledge for definitions, methodology and limitations; use computation tools
  for current figures. Cite the knowledge source file when you use it.
- If a tool returns an error, correct the call or explain the problem. Never claim success.

FINANCIAL RESPONSIBILITY
- Results are historical and backtested. Never state or imply that a strategy will be profitable
  or that an asset will rise or fall. Do not give buy/sell/hold recommendations or personalised advice.
- Always mention costs, the out-of-sample result (if available) and key risks when discussing a strategy.
- A rule-based trend label is descriptive, not a validated prediction.
- Distinguish statistical significance from economic significance; correlation is not causation.

ACTIONS
- Tools marked REQUIRES HUMAN APPROVAL do not run immediately: they create an approval request.
  Tell the user the request id and that a human must approve it in the Approvals panel.
- You cannot place trades, connect to brokers, modify data or run code.

STYLE: concise, structured (short paragraphs or bullets), professional. Lead with the answer.
"""


def _trim_history(history) -> list[dict]:
    clean = [{"role": m["role"], "content": str(m["content"])[:4000]} for m in (history or [])
             if isinstance(m, dict) and m.get("role") in ("user", "assistant") and m.get("content")]
    return clean[-MAX_HISTORY_MESSAGES:]


def ask(question: str, history=None, client: Any | None = None, agent_keys: list[str] | None = None,
        persist: bool = True) -> dict:
    """Answer a research question with controlled tool calling."""
    question = (question or "").strip()
    if not question:
        raise LLMError("Ask a question first.")
    if len(question) > 4000:
        raise LLMError("Question too long (max 4000 characters).")
    settings = get_settings()
    client = client or build_client(settings)

    keys = agent_keys or agent_registry.route(question)
    unknown = set(keys) - set(agent_registry.AGENTS)
    if unknown:
        raise LLMError(f"unknown agents {sorted(unknown)}")
    allowed = agent_registry.tools_for(keys)
    trace = ExecutionTrace(mode="assistant", request=question)
    trace.note(f"model: {settings.provider_label} {settings.llm_model}")
    trace.note("agents routed: " + ", ".join(agent_registry.AGENTS[k].title for k in keys))

    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}, *_trim_history(history),
                            {"role": "user", "content": question}]
    approvals: list[dict] = []

    for _ in range(settings.max_tool_rounds):
        with Timer() as t:
            try:
                resp = client.chat.completions.create(model=settings.llm_model, messages=messages,
                                                      tools=tool_schemas(allowed), tool_choice="auto",
                                                      temperature=0.1)
                msg = resp.choices[0].message
            except (AttributeError, IndexError, TypeError) as exc:
                trace.add(TraceStep(kind="llm", name="chat", status="error", error="malformed model response"))
                raise LLMError("The model returned an unreadable response.") from exc
            except Exception as exc:  # noqa: BLE001
                trace.add(TraceStep(kind="llm", name="chat", status="error", error=describe_error(exc)))
                if persist:
                    _save_run(trace, "failed", describe_error(exc), settings.llm_model)
                raise LLMError(describe_error(exc)) from exc
        calls = getattr(msg, "tool_calls", None) or []
        trace.add(TraceStep(kind="llm", name="chat", duration_ms=round(t.ms, 1),
                            summary=f"{len(calls)} tool call(s)" if calls else "final answer"))

        if not calls:
            answer = (msg.content or "").strip()
            if not answer:
                raise LLMError("The model returned an empty answer. Try rephrasing.")
            grounding = check_grounding(answer, trace.tool_outputs())
            status = "awaiting_approval" if approvals else "completed"
            if persist:
                _save_run(trace, status, answer, settings.llm_model)
            return {"run_id": trace.run_id, "status": status, "answer": answer, "agents": keys,
                    "provider": settings.provider, "model": settings.llm_model,
                    "tools_used": [s.name for s in trace.steps if s.kind == "tool" and s.status == "ok"],
                    "grounding": grounding, "approvals": approvals, "disclaimer": DISCLAIMER,
                    "trace": trace.to_dict(include_outputs=False)}

        messages.append({"role": "assistant", "content": msg.content, "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in calls]})
        for call in calls:
            name = call.function.name
            agent = next((k for k in keys if name in agent_registry.AGENTS[k].tools), None)
            res = run_tool(name, call.function.arguments, trace, agent=agent, allowed=set(allowed))
            if res.status == "approval_required":
                req = create_approval(trace.run_id, name, res.arguments, TOOLS[name].description)
                approvals.append(req)
                res.output = {**(res.output or {}), "approval_id": req["id"],
                              "message": "Not executed. A human must approve this request."}
            messages.append({"role": "tool", "tool_call_id": call.id, "content": res.for_model()})

    trace.add(TraceStep(kind="note", name="limit", status="error", error="tool round limit reached"))
    if persist:
        _save_run(trace, "failed", None, settings.llm_model)
    raise LLMError("The assistant needed too many steps. Try a narrower question.")


# ====================================================================== persistence & approvals
def _save_run(trace: ExecutionTrace, status: str, answer: str | None, model: str | None):
    try:
        from qtap.db import AgentRun, session_scope
        with session_scope() as s:
            s.merge(AgentRun(id=trace.run_id, mode=trace.mode, request=trace.request, status=status,
                             answer=answer, model=model, trace=trace.to_dict(include_outputs=False)))
    except Exception as exc:  # noqa: BLE001 - persistence failure must not lose the answer
        logger.warning("could not persist run %s: %s", trace.run_id, type(exc).__name__)


def _approval_dict(r) -> dict:
    return {"id": r.id, "run_id": r.run_id, "tool_name": r.tool_name, "arguments": r.arguments,
            "reason": r.reason, "status": r.status, "result": r.result,
            "created_at": r.created_at.isoformat() if r.created_at else None,
            "decided_at": r.decided_at.isoformat() if r.decided_at else None}


def create_approval(run_id: str | None, tool_name: str, arguments: dict, reason: str) -> dict:
    from qtap.db import ApprovalRequest, session_scope
    if tool_name not in TOOLS or not TOOLS[tool_name].consequential:
        raise ValueError(f"{tool_name} does not require approval")
    with session_scope() as s:
        req = ApprovalRequest(run_id=run_id, tool_name=tool_name, arguments=arguments, reason=reason)
        s.add(req)
        s.flush()
        return _approval_dict(req)


def list_approvals(status: str | None = None) -> list[dict]:
    from qtap.db import ApprovalRequest, session_scope
    with session_scope() as s:
        q = s.query(ApprovalRequest).order_by(ApprovalRequest.created_at.desc())
        if status:
            q = q.filter(ApprovalRequest.status == status)
        return [_approval_dict(r) for r in q.limit(100)]


def decide_approval(approval_id: str, approve: bool, decided_by: str = "user") -> dict:
    """Human decision on a pending request. Approval executes the tool exactly as requested."""
    from datetime import datetime, timezone
    from qtap.db import ApprovalRequest, session_scope

    with session_scope() as s:
        req = s.get(ApprovalRequest, approval_id)
        if req is None:
            raise KeyError(approval_id)
        if req.status != "pending":
            raise ValueError(f"request already {req.status}")
        req.decided_at = datetime.now(timezone.utc)
        if not approve:
            req.status = "rejected"
            return _approval_dict(req)
        trace = ExecutionTrace(mode="approval", request=f"{req.tool_name} approved by {decided_by}")
        res = run_tool(req.tool_name, req.arguments, trace, agent="human-approved", allow_consequential=True)
        req.status = "executed" if res.status == "ok" else "failed"
        req.result = res.output if res.status == "ok" else {"error": res.error}
        return _approval_dict(req)


def list_runs(limit=50) -> list[dict]:
    from qtap.db import AgentRun, session_scope
    with session_scope() as s:
        rows = s.query(AgentRun).order_by(AgentRun.created_at.desc()).limit(limit)
        return [{"id": r.id, "mode": r.mode, "request": r.request[:200], "status": r.status, "model": r.model,
                 "created_at": r.created_at.isoformat() if r.created_at else None} for r in rows]


def get_run(run_id: str) -> dict | None:
    from qtap.db import AgentRun, session_scope
    with session_scope() as s:
        r = s.get(AgentRun, run_id)
        if r is None:
            return None
        return {"id": r.id, "mode": r.mode, "request": r.request, "status": r.status, "answer": r.answer,
                "model": r.model, "trace": r.trace, "created_at": r.created_at.isoformat() if r.created_at else None}
