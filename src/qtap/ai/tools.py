"""The controlled tool layer: the only way an agent can touch data.

Rules enforced here:

1. **Allowlist.** Only tools in ``TOOLS`` can be called. An invented name is an error.
2. **Input validation.** Arguments are parsed by a strict Pydantic model
   (``extra="forbid"``, bounded ranges and list sizes). Invalid input never
   reaches the quant code.
3. **Output validation.** Handlers return JSON-safe dicts. Oversized outputs
   are trimmed or rejected, so a tool result cannot flood the model context.
4. **Consequential actions need a human.** Tools flagged ``consequential``
   (writing files, universe-wide scans) return ``approval_required`` unless the
   caller passes ``allow_consequential=True``, which only the approval flow does.
5. **Deterministic numbers.** Handlers call ``qtap.services``. The model
   never computes metrics.

No tool places orders, contacts a broker or executes arbitrary code.
"""

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Annotated, Any, Callable, Literal

from pydantic import (
    AfterValidator, BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator,
)

from qtap import services
from qtap.ai.trace import ExecutionTrace, Timer, TraceStep, compact
from qtap.backtest.strategies import STRATEGIES
from qtap.config import BENCHMARK
from qtap.data.upload import DatasetValidationError
from qtap.signals.strategies import EQUITY_STRATEGIES

INSTRUMENT_RE = re.compile(r"^(\^?[A-Z0-9&.\-]{1,20}|dataset:[0-9a-f]{32})$")
StrategyName = Literal[tuple(STRATEGIES)]  # type: ignore[valid-type]
Allocator = Literal["equal_weight", "inverse_vol", "min_variance", "max_sharpe", "risk_parity", "hrp"]


class ToolError(Exception):
    """A tool could not run. The message is safe to show the model and user."""


# ------------------------------------------------------------------ argument models
def _instrument(v: str) -> str:
    v = v.strip()
    v = v if v.startswith(services.DATASET_PREFIX) else v.upper()
    if not INSTRUMENT_RE.match(v):
        raise ValueError("instrument must be a ticker like 'RELIANCE.NS' / '^NSEI' or 'dataset:<id>'")
    return v


Instrument = Annotated[str, AfterValidator(_instrument)]


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Window(Args):
    start: date | None = Field(None, description="Optional ISO start date (inclusive)")
    end: date | None = Field(None, description="Optional ISO end date (inclusive)")

    @model_validator(mode="after")
    def _ordered(self):
        if self.start and self.end and self.start >= self.end:
            raise ValueError("start must be before end")
        return self


class NoArgs(Args):
    pass


class InstrumentArgs(Window):
    instrument: Instrument = Field(description="Ticker from list_instruments, e.g. 'RELIANCE.NS', or 'dataset:<id>'")


class OverviewArgs(Args):
    instrument: Instrument
    end: date | None = Field(None, description="Optional as-of date; defaults to the latest bar")


class UnusualArgs(InstrumentArgs):
    z_threshold: float = Field(3.0, ge=2.0, le=6.0)


class RiskArgs(InstrumentArgs):
    benchmark: Instrument | None = Field(BENCHMARK, description="Benchmark for beta / info ratio; null to skip")


class StationarityArgs(InstrumentArgs):
    series: Literal["log_price", "log_returns"] = "log_price"


class RegressionArgs(InstrumentArgs):
    benchmark: Instrument = BENCHMARK


class MultiArgs(Window):
    instruments: list[Instrument] = Field(min_length=2, max_length=15)


class CorrelationArgs(MultiArgs):
    method: Literal["pearson", "spearman"] = "pearson"


class PortfolioArgs(MultiArgs):
    method: Allocator = "equal_weight"
    lookback: int = Field(252, ge=63, le=756)


class CointegrationArgs(Window):
    instrument_y: Instrument
    instrument_x: Instrument


# str covers SMA/EMA type parameters of the moving-average strategies (validated by the strategy)
ParamValue = bool | int | float | Annotated[str, Field(max_length=10)]


class StrategySpec(Args):
    strategy: StrategyName
    params: dict[str, ParamValue] = Field(default_factory=dict, max_length=6)
    sizing: Literal["full", "fixed_fraction", "vol_target"] = "full"
    name: str | None = Field(None, max_length=60)


class BacktestArgs(InstrumentArgs):
    strategy: StrategyName
    params: dict[str, ParamValue] = Field(default_factory=dict, max_length=6,
                                          description="Overrides of the strategy defaults (see list_strategies)")
    sizing: Literal["full", "fixed_fraction", "vol_target"] = "full"
    commission_bps: float = Field(3.0, ge=0, le=100)
    slippage_bps: float = Field(5.0, ge=0, le=100)


class CompareArgs(InstrumentArgs):
    strategies: list[StrategySpec] | None = Field(None, max_length=6,
                                                  description="Omit to compare the four default strategies")
    commission_bps: float = Field(3.0, ge=0, le=100)
    slippage_bps: float = Field(5.0, ge=0, le=100)


class ValidationArgs(InstrumentArgs):
    strategy: StrategyName
    param_grid: dict[str, list[ParamValue]] = Field(max_length=4)
    train_fraction: float = Field(0.7, ge=0.5, le=0.85)

    @field_validator("param_grid")
    @classmethod
    def _size(cls, v):
        n = 1
        for values in v.values():
            if not 1 <= len(values) <= 8:
                raise ValueError("each parameter needs 1-8 candidate values")
            n *= len(values)
        if n > 60:
            raise ValueError(f"grid has {n} combinations; the limit is 60")
        return v


class SearchArgs(Args):
    query: str = Field(min_length=3, max_length=500)
    k: int = Field(4, ge=1, le=8)


class PairScanArgs(Window):
    same_sector_only: bool = True


class DescribeArgs(Args):
    key: str | None = Field(None, max_length=40, description="Library key, e.g. 'iron_condor' or 'bollinger_reversion'")
    query: str | None = Field(None, max_length=100, description="Search words when the key is unknown")

    @model_validator(mode="after")
    def _one(self):
        if not (self.key or self.query):
            raise ValueError("give a strategy key or a search query")
        return self


EquityKey = Literal[tuple(EQUITY_STRATEGIES)]  # type: ignore[valid-type]


class RuleBacktestArgs(Window):
    instrument: Instrument
    strategy: EquityKey
    params: dict[str, Any] = Field(default_factory=dict, max_length=15,
                                   description="Overrides of the strategy schema defaults (see describe_strategy)")
    timeframe: Literal["daily", "weekly", "monthly"] = "daily"
    execution: Literal["signal_close", "next_open"] = "signal_close"


class SaveReportArgs(Args):
    title: str = Field(min_length=3, max_length=120)
    content_markdown: str = Field(min_length=20, max_length=60_000)


# ------------------------------------------------------------------ handlers
def _w(a: Window) -> dict:
    return {"start": a.start, "end": a.end}


def _search_knowledge(a: SearchArgs) -> dict:
    from qtap.ai.rag import get_knowledge_base
    hits = get_knowledge_base().search(a.query, a.k)
    return {"query": a.query, "results": hits,
            "note": "Reference material for definitions and past studies. Compute current metrics with tools."}


def _describe_strategy(a: DescribeArgs) -> dict:
    from qtap.strategy_library import get, search
    if a.key:
        try:
            return get(a.key).as_dict()
        except KeyError as exc:
            raise ToolError(f"no strategy '{a.key}' in the library") from exc
    hits = search(a.query or "")[:8]
    return {"query": a.query, "matches": [{"key": h.key, "name": h.name, "lab": h.lab, "category": h.category,
                                           "status": h.status} for h in hits]}


def _rule_backtest(a: RuleBacktestArgs) -> dict:
    out = services.run_equity_strategy(a.instrument, a.strategy, a.params, a.timeframe, a.start, a.end,
                                       execution=a.execution, include_series=False)
    out["trades"] = out["trades"][-15:]
    return out


def _save_report(a: SaveReportArgs) -> dict:
    from qtap.settings import APP_DATA_DIR
    folder = APP_DATA_DIR / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", a.title.lower()).strip("_")[:60]
    path = folder / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{slug}.md"
    path.write_text(a.content_markdown, encoding="utf-8")
    return {"saved": True, "path": path.name, "bytes": len(a.content_markdown.encode())}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any], dict]
    agents: tuple[str, ...]
    consequential: bool = False

    def schema(self) -> dict:
        params = self.args_model.model_json_schema()
        params.pop("title", None)
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": params}}


ALL = ("market", "quant", "backtest", "risk", "reporting")

_TOOL_LIST = [
    Tool("list_instruments", "List tickers in the bundled NSE snapshot (with sectors and date range) and uploaded datasets.",
         NoArgs, lambda a: services.list_instruments(), ALL),
    Tool("list_strategies", "List backtestable strategies with their default parameters.",
         NoArgs, lambda a: services.list_strategies(), ("backtest", "quant", "reporting")),
    Tool("search_knowledge", "Search the research knowledge base (metric definitions, methodology, statistical "
         "test guides, limitations, past research reports). Use for explanations, not for current figures.",
         SearchArgs, _search_knowledge, ALL),
    Tool("market_overview", "Latest market snapshot for one instrument: price, 1m/3m/1y returns, 52-week range, "
         "RSI, rule-based trend label, volatility regime, 1y drawdown, recent unusual moves.",
         OverviewArgs, lambda a: services.get_market_overview(a.instrument, a.end), ("market", "reporting")),
    Tool("detect_unusual_moves", "Days with outsized returns (z-score vs trailing window) or volume spikes.",
         UnusualArgs, lambda a: services.get_unusual_moves(a.instrument, z_threshold=a.z_threshold, **_w(a)),
         ("market",)),
    Tool("get_risk_metrics", "Risk/return metrics for one instrument: CAGR, volatility, Sharpe, Sortino, max "
         "drawdown, Calmar, VaR (historical/Gaussian/Cornish-Fisher), CVaR, beta, rolling volatility.",
         RiskArgs, lambda a: services.get_risk_metrics(a.instrument, benchmark=a.benchmark, **_w(a)),
         ("risk", "quant", "reporting")),
    Tool("portfolio_risk", "Allocate across 2-15 instruments with an allocator and report weights, risk "
         "contributions, ex-ante volatility, diversification ratio and a monthly-rebalanced backtest.",
         PortfolioArgs, lambda a: services.get_portfolio_risk(a.instruments, a.method, lookback=a.lookback, **_w(a)),
         ("risk",)),
    Tool("stationarity_test", "ADF + KPSS stationarity tests on log prices or log returns, with a reconciled verdict.",
         StationarityArgs, lambda a: services.run_stationarity(a.instrument, a.series, **_w(a)), ("quant",)),
    Tool("return_distribution", "Return distribution: moments, quantiles, tail frequency and Jarque-Bera normality test.",
         InstrumentArgs, lambda a: services.run_distribution(a.instrument, **_w(a)), ("quant", "risk")),
    Tool("mean_return_test", "One-sample t-test of whether the mean daily return differs from zero.",
         InstrumentArgs, lambda a: services.run_mean_return_test(a.instrument, **_w(a)), ("quant",)),
    Tool("market_regression", "Market-model OLS regression (alpha, beta, R-squared) with Newey-West errors.",
         RegressionArgs, lambda a: services.run_market_regression(a.instrument, a.benchmark, **_w(a)), ("quant", "risk")),
    Tool("correlation_analysis", "Correlation and covariance of daily returns across 2-15 instruments.",
         CorrelationArgs, lambda a: services.run_correlation(a.instruments, a.method, include_matrix=len(a.instruments) <= 8, **_w(a)),
         ("quant", "risk")),
    Tool("cointegration_test", "Engle-Granger cointegration test, hedge ratio and spread half-life for two instruments.",
         CointegrationArgs, lambda a: services.run_cointegration(a.instrument_y, a.instrument_x, **_w(a)), ("quant",)),
    Tool("backtest_strategy", "Backtest one strategy on one instrument with costs, slippage and position sizing "
         "(1-bar execution lag). Returns metrics, buy-and-hold baseline, trade statistics and recent trades.",
         BacktestArgs, lambda a: services.run_strategy_backtest(
             a.instrument, a.strategy, a.params, a.sizing, commission_bps=a.commission_bps,
             slippage_bps=a.slippage_bps, **_w(a)), ("backtest",)),
    Tool("compare_strategies", "Compare several strategies and buy & hold on a common window, net of costs.",
         CompareArgs, lambda a: services.run_strategy_comparison(
             a.instrument, [s.model_dump() for s in a.strategies] if a.strategies else None,
             commission_bps=a.commission_bps, slippage_bps=a.slippage_bps, **_w(a)), ("backtest",)),
    Tool("validate_strategy_oos", "Out-of-sample validation: choose parameters on a training window only, "
         "report the untouched test window and the overfitting gap.",
         ValidationArgs, lambda a: services.run_oos_validation(
             a.instrument, a.strategy, a.param_grid, a.train_fraction, **_w(a)), ("backtest",)),
    Tool("scan_cointegrated_pairs", "Screen the whole snapshot universe for cointegrated pairs (hundreds of tests, "
         "slow, prone to false discoveries). REQUIRES HUMAN APPROVAL.",
         PairScanArgs, lambda a: services.scan_cointegrated_pairs(same_sector_only=a.same_sector_only, **_w(a)),
         ("quant",), consequential=True),
    Tool("describe_strategy", "Strategy library entry: what a strategy does, outlook, construction, entry/exit, "
         "risks, max profit/loss, breakevens, Greeks, data needs and implementation status. Use for explanations.",
         DescribeArgs, _describe_strategy, ALL),
    Tool("backtest_rule_strategy", "Backtest an equity/technical rule strategy (moving-average rules, Bollinger, "
         "z-score, RSI, MACD, momentum, breakouts, volatility) with costs and the chosen execution model.",
         RuleBacktestArgs, _rule_backtest, ("backtest",)),
    Tool("save_research_report", "Save a markdown research report to the server. REQUIRES HUMAN APPROVAL.",
         SaveReportArgs, _save_report, ("reporting",), consequential=True),
]

TOOLS: dict[str, Tool] = {t.name: t for t in _TOOL_LIST}


def tool_schemas(names=None) -> list[dict]:
    return [TOOLS[n].schema() for n in (names or TOOLS)]


# ------------------------------------------------------------------ execution
@dataclass
class ToolResult:
    status: str                  # ok | error | approval_required
    output: dict | None = None
    error: str | None = None
    arguments: dict | None = None

    def for_model(self) -> str:
        if self.status == "ok":
            return json.dumps(self.output, default=str)
        if self.status == "approval_required":
            return json.dumps({"status": "approval_required", **(self.output or {})})
        return json.dumps({"error": self.error})


def validate_output(output: Any, limit: int) -> dict:
    """Ensure a JSON-safe dict within ``limit`` characters (trimming long lists)."""
    output = services.to_jsonable(output)
    if not isinstance(output, dict):
        raise ToolError("tool returned a non-object result")
    text = json.dumps(output)
    if len(text) <= limit:
        return output

    def trim(obj, n):
        if isinstance(obj, list):
            return [trim(x, n) for x in obj[:n]] + ([f"... {len(obj) - n} more"] if len(obj) > n else [])
        if isinstance(obj, dict):
            return {k: trim(v, n) for k, v in obj.items()}
        return obj

    for n in (20, 10, 5):
        trimmed = trim(output, n)
        if len(json.dumps(trimmed)) <= limit:
            trimmed["_truncated"] = True
            return trimmed
    raise ToolError("tool output too large; narrow the request (fewer instruments or a shorter window)")


def run_tool(name: str, arguments: str | dict | None, trace: ExecutionTrace | None = None,
             agent: str | None = None, allow_consequential=False, allowed: set[str] | None = None,
             output_limit: int | None = None) -> ToolResult:
    """Validate, execute and log one tool call. Never raises for bad input."""
    from qtap.settings import get_settings
    limit = output_limit or get_settings().max_tool_output_chars

    def log(result: ToolResult, ms=0.0, summary=None):
        if trace is not None:
            trace.add(TraceStep(kind="tool", name=name, agent=agent, status=result.status,
                                arguments=result.arguments, error=result.error, duration_ms=round(ms, 1),
                                summary=summary, output=result.output if result.status == "ok" else None))
        return result

    tool = TOOLS.get(name)
    if tool is None or (allowed is not None and name not in allowed):
        return log(ToolResult("error", error=f"tool '{name}' is not available"))

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            return log(ToolResult("error", error="arguments are not valid JSON"))
    arguments = arguments or {}
    if not isinstance(arguments, dict):
        return log(ToolResult("error", error="arguments must be a JSON object"))

    try:
        parsed = tool.args_model.model_validate(arguments)
    except ValidationError as exc:
        msg = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in exc.errors()[:5])
        return log(ToolResult("error", error=f"invalid arguments - {msg}", arguments=arguments))
    clean_args = parsed.model_dump(mode="json")

    if tool.consequential and not allow_consequential:
        return log(ToolResult("approval_required", arguments=clean_args,
                              output={"tool": name, "reason": tool.description}))

    with Timer() as t:
        try:
            output = validate_output(tool.handler(parsed), limit)
            result = ToolResult("ok", output=output, arguments=clean_args)
        except (ToolError, services.ServiceError, DatasetValidationError, ValueError, KeyError) as exc:
            result = ToolResult("error", error=str(exc).strip("'\"") or type(exc).__name__, arguments=clean_args)
        except Exception as exc:  # noqa: BLE001 - never leak internals to the model
            result = ToolResult("error", error=f"internal error in {name} ({type(exc).__name__})",
                                arguments=clean_args)
    return log(result, t.ms, compact(result.output) if result.output else None)
