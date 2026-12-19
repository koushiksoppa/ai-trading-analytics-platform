"""Fundamental Research Agent: a grounded narrative over a deterministic fundamentals digest.

* ``build_digest`` turns already-loaded fundamentals into a compact JSON-safe dict: only ``ok``
  metrics carry values (with period, unit, origin and statement basis); every other metric is listed
  by status and reason. No DalalOS request is made.
* ``generate_report`` sends that digest to the configured LLM provider (Groq ``openai/gpt-oss-120b`` by
  default) through the existing client factory, with no tools: the model cannot fetch or compute
  anything. The answer is checked with the existing grounding check, for the ten required sections and
  for recommendation/target language, and the run is recorded in the existing trace store.
"""

import json
import re
from datetime import date

from qtap.ai.grounding import check_grounding
from qtap.ai.llm import LLMError, build_client, describe_error
from qtap.ai.trace import ExecutionTrace, Timer, TraceStep
from qtap.fundamentals.events import compare_peers
from qtap.fundamentals.metrics import MetricResult
from qtap.settings import get_settings

SECTIONS = ("Business and industry overview", "Revenue and earnings growth", "Profitability and returns",
            "Financial health", "Valuation", "Ownership and promoter pledges", "Corporate actions",
            "Peer comparison", "Risks and missing information", "Balanced research conclusion")
DISCLAIMER = ("AI-assisted internal research on reported and historical data. Not investment advice and not a "
              "recommendation to buy, sell or hold any security. Figures come from DalalOS and QTAP calculations "
              "as of the dates shown; they may be incomplete or out of date.")
SYSTEM_PROMPT = f"""You are QTAP's Fundamental Research Agent. Write an internal research note about one company
from the JSON digest you are given, using exactly these ten markdown sections, in this order, each as a
'## ' heading: {'; '.join(SECTIONS)}.

Rules:
- Use ONLY facts and numbers present in the digest. Do not compute new figures, round differently,
  convert units, or bring in outside knowledge, business facts, news or forecasts.
- Every figure you state must name its reporting period or as-of date and say whether it is
  "reported by DalalOS" (origin provider_reported) or "calculated by QTAP" (origin qtap_calculated).
  Fractions (unit "fraction") may be written as percentages.
- A metric whose status is not "ok" has no value: say it is unavailable, unresolved, not applicable or
  not meaningful, and give the stated reason. Never guess its value.
- Keep consolidated and standalone figures apart and say which basis a figure uses.
- No buy, sell or hold recommendation, no price target, no expected return, no prediction.
- Price-derived figures (price, market capitalisation, P/E, P/B) are deliberately not in the digest. In
  'Valuation' say so; do not estimate them.
- If a section has no data in the digest, say so in one sentence.
- In 'Risks and missing information' list the unavailable and unresolved items that matter.
- The conclusion must be balanced: strengths, weaknesses and open questions, with no recommendation."""

# Exchange-derived (price-based) figures stay inside QTAP: they are never sent to the external LLM provider.
PRICE_DERIVED_METRICS = {"pe", "pb", "market_cap", "price"}
PRICE_DERIVED_PEER_FIELDS = {"pe", "pb", "market_cap", "price"}
PRICE_NOTE = ("Price-derived figures (price, market capitalisation, P/E, P/B) are withheld from this digest: "
              "exchange-derived data is kept inside QTAP and not sent to the AI provider.")

_ACTIONS = r"(buy|sell|hold|accumulate|reduce|exit|add|trim|overweight|underweight|outperform|underperform)"
_POLICY_PATTERNS = (
    r"\b(strong\s+)?(buy|sell|hold)\s+(rating|recommendation|call)\b",
    r"\brecommend(ed|s|ing)?\s+(to\s+)?(buy|sell|hold|accumulat|invest|exit|reduc)",
    r"\b(price|target)\s+target\b", r"\btarget\s+price\b", r"\bfair\s+value\s+(of|is|at)\b",
    r"\bguarantee", r"\bwill\s+(rise|fall|outperform|underperform|double|rally|crash)\b",
    r"\b(should|must|could|may\s+want\s+to)\s+" + _ACTIONS + r"\b",
    r"\brat(e|ed|ing)\s+(it|the\s+stock|the\s+shares)?\s*(an?\s+)?" + _ACTIONS + r"\b",
    r"(^|[.!?:]\s+)" + _ACTIONS + r"\s+(below|above|at|on|around|near)\b",
    r"\b\d+(\.\d+)?\s*%\s*(upside|downside)\b", r"\b(upside|downside)\s+(of|to|potential)\b",
    r"\bexpected\s+returns?\b",
)


def _metric(r: MetricResult) -> dict:
    out = {"name": r.name, "status": r.status, "origin": r.origin}
    if r.status == "ok":
        out.update(value=r.value, unit=r.unit)
    else:
        out["reason"] = r.explanation or "not reported"
    for key in ("period_end", "compared_period_end", "period_label", "statement_type"):
        value = getattr(r, key)
        if value is not None:
            out[key] = value.isoformat() if isinstance(value, date) else value
    return out


def _latest_per_name(results: list[MetricResult]) -> list[dict]:
    best: dict[str, MetricResult] = {}
    for r in results:
        cur = best.get(r.name)
        if cur is None or (r.period_end or date.min) > (cur.period_end or date.min):
            best[r.name] = r
    return [_metric(best[k]) for k in sorted(best)]


def _source(meta) -> dict:
    return {"source": meta.source, "as_of": meta.as_of, "stale": meta.stale, "cached_at": meta.cached_at}


def build_digest(result: dict) -> dict:
    """Deterministic digest of a ``services.load_fundamentals`` result (plus any loaded phase 4 data)."""
    profile, fin, holdings, analysis = (result.get(k) for k in ("profile", "financials", "holdings", "analysis"))
    digest: dict = {"symbol": result.get("symbol"), "sources": {}, "missing_sections": []}
    if profile:
        digest["company"] = {k: getattr(profile, k) for k in ("name", "nse_symbol", "isin", "sector", "industry")}
        digest["sources"]["profile"] = _source(profile.meta)
    else:
        digest["missing_sections"].append("company profile")
    if fin:
        digest["statements"] = {"period_type": fin.requested_period_type,
                                "requested_statement_type": fin.requested_statement_type,
                                "served_statement_type": fin.served_statement_type, "currency": fin.currency,
                                "periods": [p.period_end.isoformat() for p in fin.periods if p.period_end]}
        digest["sources"]["financials"] = _source(fin.meta)
    else:
        digest["missing_sections"].append("financial statements")
    if holdings:
        digest["sources"]["shareholding"] = _source(holdings.meta)
    else:
        digest["missing_sections"].append("shareholding")
    if analysis:
        digest["company_class"] = analysis.company_class
        for section in ("growth", "profitability", "financial_health", "valuation", "shareholding"):
            results = getattr(analysis, section)
            if section == "valuation":
                results = [m for m in results if m.name not in PRICE_DERIVED_METRICS]
            digest[section] = _latest_per_name(results)
        digest["valuation_note"] = PRICE_NOTE
        digest["warnings"] = list(analysis.warnings)
    actions = result.get("corporate_actions")
    if actions:
        digest["corporate_actions"] = [
            {k: (v.isoformat() if isinstance(v, date) else v) for k, v in {
                "event_type": a.event_type, "sub_type": a.sub_type, "ex_date": a.ex_date, "record_date": a.record_date,
                "ratio_text_as_reported": a.ratio_text, "amount_as_reported": a.amount,
                "purpose_as_reported": a.raw_purpose}.items() if v is not None} for a in actions.actions[:15]]
        digest["sources"]["corporate_actions"] = _source(actions.meta)
    else:
        digest["missing_sections"].append("corporate actions (not loaded)")
    dividends = result.get("dividends")
    if dividends:
        digest["dividends"] = {
            "unit": "INR per share (as documented by DalalOS)",
            "trailing_12m_dividend": dividends.trailing_12m_dividend,
            "annual_totals": [{"fy": t.fy, "total": t.total, "count": t.count} for t in dividends.annual_totals],
            "recent": [{"ex_date": d.ex_date.isoformat() if d.ex_date else None, "type": d.type,
                        "amount": d.amount, "amount_status": d.amount_status} for d in dividends.dividends[:8]],
            "note": "No dividend yield is given: its unit is not settled in the provider documentation."}
        digest["sources"]["dividends"] = _source(dividends.meta)
    peers = result.get("peers")
    if peers:
        digest["peers"] = {"grain": peers.grain, "grain_value": peers.grain_value, "rows": [
            {"name": c.row.name, "nse_symbol": c.row.nse_symbol, "is_query": c.row.is_query,
             "ttm_basis": c.row.ttm_basis, "basis_vs_query": c.basis,
             "comparable": {k: v for k, v in c.comparable.items()
                            if v is not None and k not in PRICE_DERIVED_PEER_FIELDS},
             "withheld": {k: v for k, v in c.withheld.items() if k not in PRICE_DERIVED_PEER_FIELDS}}
            for c in compare_peers(peers)],
            "units": {"revenue_ttm": "INR", "net_income_ttm": "INR", "debt_to_equity": "x",
                      "net_margin": "fraction", "roe": "fraction", "roa": "fraction", "roce": "fraction"},
            "note": PRICE_NOTE}
        digest["sources"]["peers"] = _source(peers.meta)
    else:
        digest["missing_sections"].append("peer comparison (not loaded)")
    return json.loads(json.dumps(digest, default=str))


def review(text: str, digest: dict) -> dict:
    """Grounding, required sections and policy language of a generated report."""
    headings = [h.strip().lower() for h in re.findall(r"^#{2,3}\s*(?:\d+[.)]\s*)?(.+?)\s*$", text, re.M)]
    missing = [s for s in SECTIONS if not any(s.lower() in h for h in headings)]
    flags = sorted({m.group(0) for p in _POLICY_PATTERNS for m in re.finditer(p, text, re.I)})
    return {"grounding": check_grounding(text, [digest]), "missing_sections": missing, "policy_flags": flags}


def generate_report(digest: dict, client=None, persist: bool = True) -> dict:
    """One LLM call with no tools; raises ``LLMError`` (or ``LLMNotConfigured``) with a safe message."""
    from qtap.ai.orchestrator import _save_run

    settings = get_settings()
    client = client or build_client(settings)
    trace = ExecutionTrace(mode="fundamental_research", request=f"fundamental research report: {digest.get('symbol')}")
    trace.note(f"model: {settings.provider_label} {settings.llm_model}; digest only, no tools, no data requests")
    with Timer() as t:
        try:
            resp = client.chat.completions.create(
                model=settings.llm_model, temperature=0.2,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": json.dumps(digest, ensure_ascii=False)}])
            text = (resp.choices[0].message.content or "").strip()
        except (AttributeError, IndexError, TypeError) as exc:
            trace.add(TraceStep(kind="llm", name="fundamental_report", status="error", error="malformed response"))
            raise LLMError("The model returned an unreadable response.") from exc
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001
            message = describe_error(exc, settings)
            trace.add(TraceStep(kind="llm", name="fundamental_report", status="error", error=message))
            if persist:
                _save_run(trace, "failed", message, settings.llm_model)
            raise LLMError(message) from None
    if not text:
        raise LLMError("The model returned an empty report. Try again.")
    checks = review(text, digest)
    trace.add(TraceStep(kind="llm", name="fundamental_report", agent="fundamentals", duration_ms=round(t.ms, 1),
                        summary=f"{settings.provider_label} {settings.llm_model}: {len(text)} chars; "
                                f"grounded={checks['grounding']['grounded']}; "
                                f"policy_flags={len(checks['policy_flags'])}"))
    if persist:
        _save_run(trace, "completed", text, settings.llm_model)
    return {"report": text, **checks, "model": settings.llm_model, "provider": settings.provider,
            "run_id": trace.run_id, "disclaimer": DISCLAIMER}
