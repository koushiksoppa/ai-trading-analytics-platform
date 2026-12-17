"""FastAPI backend.

Analysis endpoints execute the *same* validated tools the agents use
(``qtap.ai.tools.run_tool``), so the API and the assistant cannot disagree on
inputs or numbers. Consequential tools return 202 with a pending approval
instead of running.

Security: set ``API_TOKEN`` to require an ``X-API-Key`` header on every route
except ``/health``. Without it the API is meant for local use only. There
are no trading or broker endpoints.
"""

import secrets
from enum import Enum

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from qtap import __version__, services
from qtap.ai import orchestrator
from qtap.ai.llm import LLMError, LLMNotConfigured
from qtap.ai.tools import TOOLS, run_tool
from qtap.config import BENCHMARK
from qtap.data.upload import DatasetValidationError
from qtap.settings import get_settings


def require_token(x_api_key: str | None = Header(default=None)):
    token = get_settings().api_token
    if token and token.get_secret_value():
        if not x_api_key or not secrets.compare_digest(x_api_key, token.get_secret_value()):
            raise HTTPException(401, "missing or invalid X-API-Key")


app = FastAPI(
    title="AI Trading Analytics Platform",
    version=__version__,
    description="Quantitative research, statistical testing, backtesting and an agentic AI research "
                "assistant on historical data. Research only - no order execution.",
)
secured = [Depends(require_token)]

AnalysisTool = Enum("AnalysisTool", {n: n for n, t in TOOLS.items()
                                     if n not in ("list_instruments", "list_strategies")}, type=str)


def _tool_response(name: str, body: dict):
    res = run_tool(name, body, agent="api")
    if res.status == "ok":
        return res.output
    if res.status == "approval_required":
        req = orchestrator.create_approval(None, name, res.arguments, TOOLS[name].description)
        return JSONResponse(status_code=202, content={"status": "approval_required", "approval": req})
    if res.error.startswith("invalid arguments") or res.error.startswith("arguments"):
        raise HTTPException(422, res.error)
    raise HTTPException(400, res.error)


def _service(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (services.ServiceError, DatasetValidationError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc


# ------------------------------------------------------------------ meta
@app.get("/health", tags=["meta"])
def health():
    settings = get_settings()
    return {"status": "ok", "version": __version__, "llm_configured": settings.llm_configured,
            "model": settings.openai_model if settings.llm_configured else None,
            "database": settings.database_url.split(":", 1)[0], "order_execution": "disabled"}


@app.get("/instruments", tags=["data"], dependencies=secured)
def instruments():
    return services.list_instruments()


@app.get("/strategies", tags=["backtesting"], dependencies=secured)
def strategies():
    return services.list_strategies()


# ------------------------------------------------------------------ market data
@app.get("/market/{instrument}/overview", tags=["market"], dependencies=secured)
def market_overview(instrument: str):
    return _tool_response("market_overview", {"instrument": instrument})


@app.get("/market/{instrument}/history", tags=["market"], dependencies=secured)
def market_history(instrument: str, start: str | None = None, end: str | None = None,
                   indicators: bool = True, limit: int = Query(1000, ge=10, le=5000)):
    frame = _service(services.get_price_history, instrument, start, end, indicators).iloc[-limit:]
    frame = frame.reset_index().rename(columns={frame.index.name or "index": "Date"})
    return {"instrument": instrument, "rows": len(frame),
            "data": services.to_jsonable(frame.to_dict(orient="records"))}


@app.get("/risk/{instrument}", tags=["risk"], dependencies=secured)
def risk_metrics(instrument: str, start: str | None = None, end: str | None = None,
                 benchmark: str | None = BENCHMARK):
    body = {"instrument": instrument, "start": start, "end": end, "benchmark": benchmark or None}
    return _tool_response("get_risk_metrics", {k: v for k, v in body.items() if v is not None or k == "benchmark"})


@app.post("/analysis/{tool}", tags=["analysis"], dependencies=secured)
def analysis(tool: AnalysisTool, body: dict):
    """Run any analysis tool with the same validated arguments the agents use (see /docs schemas)."""
    return _tool_response(tool.value, body)


# ------------------------------------------------------------------ datasets
@app.get("/datasets", tags=["data"], dependencies=secured)
def datasets():
    return services.list_datasets()


@app.post("/datasets", tags=["data"], status_code=201, dependencies=secured)
async def upload_dataset(file: UploadFile = File(...), name: str | None = Form(None)):
    content = await file.read()
    return _service(services.register_dataset, content, file.filename or "upload.csv", name)


# ------------------------------------------------------------------ research workflow
class WorkflowRequest(BaseModel):
    instrument: str = Field(min_length=1, max_length=50)
    benchmark: str = BENCHMARK
    narrative: bool = True


@app.post("/research/workflow", tags=["agents"], dependencies=secured)
def research_workflow(req: WorkflowRequest):
    result = orchestrator.run_research_workflow(req.instrument, req.benchmark, req.narrative)
    if result["status"] == "failed":
        raise HTTPException(400, result["error"])
    result.pop("outputs", None)
    return result


@app.get("/runs", tags=["agents"], dependencies=secured)
def runs(limit: int = Query(50, ge=1, le=200)):
    return orchestrator.list_runs(limit)


@app.get("/runs/{run_id}", tags=["agents"], dependencies=secured)
def run_detail(run_id: str):
    run = orchestrator.get_run(run_id)
    if run is None:
        raise HTTPException(404, "run not found")
    return run


# ------------------------------------------------------------------ assistant
class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[dict] = Field(default_factory=list, max_length=20)
    agents: list[str] | None = None


@app.post("/assistant/ask", tags=["agents"], dependencies=secured)
def assistant_ask(req: AskRequest):
    try:
        return orchestrator.ask(req.question, req.history, agent_keys=req.agents)
    except LLMNotConfigured as exc:
        raise HTTPException(503, str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(502, str(exc)) from exc


class Decision(BaseModel):
    approve: bool


@app.get("/approvals", tags=["agents"], dependencies=secured)
def approvals(status: str | None = Query(None, pattern="^(pending|rejected|executed|failed)$")):
    return orchestrator.list_approvals(status)


@app.post("/approvals/{approval_id}/decision", tags=["agents"], dependencies=secured)
def decide(approval_id: str, decision: Decision):
    try:
        return orchestrator.decide_approval(approval_id, decision.approve, decided_by="api")
    except KeyError as exc:
        raise HTTPException(404, "approval not found") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


# ------------------------------------------------------------------ knowledge base
class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    k: int = Field(4, ge=1, le=8)


@app.post("/knowledge/search", tags=["knowledge"], dependencies=secured)
def knowledge_search(req: SearchRequest):
    return _tool_response("search_knowledge", req.model_dump())


@app.post("/knowledge/documents", tags=["knowledge"], status_code=201, dependencies=secured)
async def knowledge_upload(file: UploadFile = File(...)):
    from qtap.ai.rag import add_document
    return _service(add_document, await file.read(), file.filename or "document.md")
