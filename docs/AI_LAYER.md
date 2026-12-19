# Agentic AI layer

Moved from the README in v4. Design notes are also in [ARCHITECTURE.md](ARCHITECTURE.md).


**Two modes, one orchestrator.**

1. **Research workflow** (`python -m qtap research TICKER`, dashboard, `POST /research/workflow`).
   A fixed, deterministic pipeline: the Market Research Agent (overview, unusual moves), then
   the Quantitative Research Agent (stationarity, distribution, mean-return test, market model),
   then the Backtesting Agent (strategy comparison, out-of-sample check), then the Risk Analysis
   Agent (metrics, rule-based risk flags), then the Financial Reporting Agent (structured
   markdown report). It needs **no API key**. With a key, the reporting agent adds an executive
   summary written only from a findings digest, and that summary is grounding-checked.
2. **Research assistant** (dashboard chat, `POST /assistant/ask`, `python -m qtap ask "..."`).
   Tool calling (OpenAI or Groq, selected by `LLM_PROVIDER`) restricted to the tools of the agents
   routed for the question.

**Guard rails** (all enforced in code and covered by tests):

* Only allowlisted tools are callable. An invented tool name ("place_order") is rejected.
* Tool arguments are parsed by strict Pydantic models (no extra fields, bounded ranges, at
  most 60 parameter combinations, a regex for instrument names) before any quant code runs.
* Tool outputs are converted to JSON-safe values and size-capped.
* Consequential tools (`scan_cointegrated_pairs`, `save_research_report`) never run from the
  LLM loop. They create a pending approval that a human approves or rejects in the dashboard
  or through the API.
* The tool-round limit, history trimming and question length bound the cost of every request.
* Each run is persisted with a step-by-step execution trace (agent, tool, arguments, status,
  duration, errors).
* The grounding check matches every figure in an answer (allowing for rounding and
  percentages) against tool outputs and flags the rest.
* RAG retrieval is reference material (definitions, methodology, past studies). The prompt
  forbids using it in place of a fresh computation.
* No hardcoded keys: `OPENAI_API_KEY` / `GROQ_API_KEY` are read from the environment, `.env` or
  Streamlit secrets as a `SecretStr` and are never logged, stored or returned. The selected
  provider and model are recorded in each run's trace.
* AI access is disabled on public deployments (keys in Streamlit secrets, or `PUBLIC_DEPLOYMENT=true`)
  until usage controls exist. See [CONFIGURATION.md](CONFIGURATION.md#llm-providers).

## Example: what the research workflow finds

`python -m qtap research RELIANCE.NS` on the bundled snapshot (2015 to 2026-12-15) produces
these deterministic risk flags:

* **HIGH, drawdown:** deep historical drawdown of -45.1% over the analysed window.
* **MEDIUM, tail risk:** excess kurtosis 8.70. 1.22% of days moved more than 3 standard
  deviations vs 0.27% under a normal distribution. At 99%, Gaussian VaR (3.88%) understates
  historical VaR (3.95%).
* **MEDIUM, strategy:** no tested strategy beat buy & hold on Sharpe ratio (0.51) after costs.
* **MEDIUM, overfitting:** the SMA crossover chosen in-sample (training Sharpe 0.38) had an
  out-of-sample Sharpe of -0.19.

| Strategy (net of 8 bps/turnover) | CAGR | Sharpe | Max drawdown |
|---|---|---|---|
| SMA crossover 50/200 | 9.5% | 0.23 | -45.5% |
| Time-series momentum | 4.2% | -0.11 | -27.2% |
| RSI mean reversion | 4.8% | -0.07 | -34.2% |
| Bollinger mean reversion | 3.9% | -0.11 | -34.2% |
| Buy & hold | 18.1% | 0.51 | -45.1% |

This is the intended behaviour. The platform reports negative findings as plainly as positive
ones, and the AI layer cannot describe a strategy as profitable unless the evidence shows it.
