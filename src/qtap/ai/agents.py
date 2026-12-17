"""Agent capabilities.

The five "agents" are capability bundles: a role description plus the subset
of allowlisted tools that role may call. A single orchestrator
(``orchestrator.py``) activates one or more of them per request. No agent can
call another agent or a tool outside its bundle.
"""

import re
from dataclasses import dataclass

from qtap.ai.tools import TOOLS


@dataclass(frozen=True)
class AgentSpec:
    key: str
    title: str
    role: str

    @property
    def tools(self) -> tuple[str, ...]:
        return tuple(name for name, t in TOOLS.items() if self.key in t.agents)


AGENTS: dict[str, AgentSpec] = {a.key: a for a in [
    AgentSpec("market", "Market Research Agent",
              "Analyse market datasets, identify trends and unusual movements, summarise market conditions."),
    AgentSpec("quant", "Quantitative Research Agent",
              "Run approved statistical analyses (stationarity, distributions, regression, correlation, "
              "cointegration, hypothesis tests) and compare quantitative results."),
    AgentSpec("backtest", "Backtesting Agent",
              "Run approved backtests, compare strategies against buy & hold, validate out of sample."),
    AgentSpec("risk", "Risk Analysis Agent",
              "Measure volatility, drawdown, Sharpe/Sortino, VaR/CVaR and portfolio risk; highlight weaknesses."),
    AgentSpec("reporting", "Financial Reporting Agent",
              "Consolidate outputs into a structured research report in plain language."),
]}

# Keyword routing is deterministic and explainable. The LLM never picks its own toolset.
_ROUTES = {
    "market": r"trend|overview|price|moving|unusual|spike|rally|crash|52|condition|rsi|macd|momentum|summar",
    "quant": r"stationar|adf|kpss|cointegr|pair|regress|beta|alpha|correl|distribut|normal|t-test|hypothes|"
             r"significan|statistic|kurtosis|skew",
    "backtest": r"backtest|strateg|crossover|reversion|momentum|tsmom|bollinger|rsi|trade|out.of.sample|"
                r"overfit|walk.forward|validat|sizing|slippage|cost",
    "risk": r"risk|volatil|drawdown|sharpe|sortino|var\b|value at risk|cvar|shortfall|portfolio|diversif|"
            r"allocat|hedge|tail",
    "reporting": r"report|write.?up|summar|memo|save",
}


def route(question: str) -> list[str]:
    """Pick the agents relevant to a question. Falls back to market + risk."""
    q = question.lower()
    picked = [k for k, pattern in _ROUTES.items() if re.search(pattern, q)]
    return picked or ["market", "risk"]


def tools_for(agent_keys) -> list[str]:
    names = []
    for k in agent_keys:
        for t in AGENTS[k].tools:
            if t not in names:
                names.append(t)
    return names
