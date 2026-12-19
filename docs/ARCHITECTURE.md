# Architecture - AI-Powered Agentic Financial & Trading Intelligence Platform

This document is the Phase 1 blueprint for the v3 upgrade. It records what the
repository contained before the upgrade, what the upgrade adds, and the rules the
AI layer has to follow.

## 1. Existing architecture assessment (v2.0, `qtap` package)

The repository went through two stages before this upgrade:

* **v1.0**: flat scripts (`src/main.py`, `src/indicators/*.py`) that downloaded one
  ticker from Yahoo Finance, printed indicators and plotted matplotlib charts.
* **v2.0** (merged from the `quant-trading-analytics-platform` development line with its
  history intact): a tested research package `src/qtap` built on an offline NSE data
  snapshot.

| Area | v2.0 implementation | Assessment |
|---|---|---|
| Data | `data/loader.py`: wide CSV panels (32 NIFTY 50 stocks + index, 2015-2026), Yahoo download | Reproducible, offline. No user-uploaded datasets. |
| Indicators | `indicators/technical.py`: SMA, EMA, Wilder RSI, MACD, Bollinger, ATR | Correct and vectorised. Kept unchanged. |
| Risk | `analytics/risk.py`: CAGR, vol, Sharpe, Sortino, Calmar, MDD, VaR (3 methods), CVaR, beta, IR | Complete. No log returns or rolling volatility. |
| Backtesting | `backtest/engine.py` (lagged execution, drift, turnover costs), 4 strategies, walk-forward | Solid core and tested look-ahead guard. No position sizing layer, trade log or simple train/test split. |
| Research | factors + IC, Engle-Granger pairs, half-life | Strong. No general statistical test suite (ADF, KPSS, regression, hypothesis tests, distribution analysis). |
| Portfolio / ML | 6 allocators, purged walk-forward GBM | Complete. Kept unchanged. |
| Reporting | matplotlib PNGs + markdown reports, CLI `python -m qtap` | Static only. No API, no interactive dashboard. |
| AI | none | The v1 README listed "AI" in the name only. |
| Tests | 21 unit tests, GitHub Actions on Python 3.11 | Good base to extend. |

Technical debt: the trend classifier labels the latest bar BUY/SELL from indicator rules.
This is not an evidence-backed recommendation. The AI layer is told to present it as a
rule-based label, not advice.

**Note on the brief.** The upgrade brief refers to a FastAPI/Streamlit/SQLAlchemy stack
("preserve the existing FastAPI backend..."). That stack lives in the separate
`ai-business-intelligence-platform` repository, not in this one. Here it is **added**,
and the assistant reuses that project's proven pattern: the application calculates, the
model explains, and only allowlisted tools are callable. Prophet is not added, because
this platform forecasts nothing. The ML module (scikit-learn) already covers predictive
modelling, and a price forecast would invite unsupported profit claims.

## 2. Proposed architecture

```
                 +--------------------------+      +------------------------+
 Streamlit  ---> |   qtap.services          | <--- |  FastAPI  (qtap.api)   |
 dashboard       |   (one service layer,    |      |  REST + OpenAPI docs   |
                 |    JSON-safe outputs)    |      +------------------------+
                 +-----------+--------------+
                             |
        +--------------------+-----------------------------+
        |                    |                             |
 deterministic quant    qtap.ai (agentic layer)       persistence (SQLAlchemy)
 - indicators           - tools.py   allowlisted,      - uploaded datasets
 - analytics.risk                    validated tools   - agent run traces
 - analytics.market     - agents.py  5 capabilities    - approval requests
 - research.statistics  - orchestrator.py  single      SQLite dev / PostgreSQL prod
 - backtest.*                         orchestrator     (DATABASE_URL)
 - research.pairs ...   - rag.py     FAISS retrieval
                        - grounding.py number check
                        - llm.py     OpenAI SDK client: OpenAI or Groq
```

Key decisions:

1. **One service layer.** `qtap.services` turns library results into JSON-safe dicts.
   The API, the dashboard and the agent tools all call it, so the three cannot drift apart.
2. **Deterministic first.** Every number reaches the user from Python. The LLM selects
   tools and writes prose. `grounding.py` checks that each number in an LLM answer appears
   in a tool output from the same run, and flags any that do not.
3. **Single orchestrator, modular agents.** The five "agents" are capability bundles
   (role prompt + tool subset), not separate processes. The orchestrator either runs a
   **fixed research workflow** (deterministic, works without an API key) or an **LLM
   tool-calling loop** restricted to the active agent's tools.
4. **No LangChain.** The tool loop is about 150 lines on the OpenAI SDK, the same approach
   as the BI platform. LangChain would add a large dependency surface and gain nothing here.
   FAISS is used directly.
5. **RAG works offline.** Embeddings come from OpenAI when a key is present. Otherwise a
   local TF-IDF + SVD embedder is used, so retrieval is testable and reproducible without
   network access.
6. **Human approval.** Tools flagged `consequential` (writing a report to disk, long
   multi-asset studies) are not executed by the LLM loop. The loop creates a pending
   approval. A human approves it through the API or dashboard, and then the tool runs.
7. **No order execution.** No broker integration exists or is planned in this scope.
   Strategies run on historical data only.

## 3. Repository changes

| Change | Path |
|---|---|
| New quant functions | `analytics/market.py` (log returns, rolling vol, unusual moves, market overview), `research/statistics.py` (ADF, KPSS, OLS, cointegration, hypothesis tests, distributions), `backtest/research.py` (position sizing, trade log, strategy comparison, train/test validation) |
| Uploads | `data/upload.py` (OHLCV CSV validation) |
| Config | `settings.py` (env-based, `.env.example`), `db.py` (SQLAlchemy models) |
| Service layer | `services.py` |
| AI layer | `ai/{llm,tools,agents,orchestrator,rag,grounding,trace}.py`, `docs/knowledge/*.md` corpus |
| API | `api/main.py` (FastAPI) |
| Dashboard | `dashboard/app.py` (Streamlit + Plotly) |
| Tests | `tests/test_market.py`, `test_statistics.py`, `test_backtest_research.py`, `test_ai_*.py`, `test_api.py` |

## 4. New dependencies

| Package | Purpose |
|---|---|
| fastapi, uvicorn, python-multipart, httpx (tests) | REST API (optional `X-API-Key` via `API_TOKEN`) |
| sqlalchemy | persistence (SQLite / PostgreSQL) |
| pydantic, pydantic-settings | tool argument validation, settings |
| openai | LLM tool calling and embeddings (optional at runtime) |
| faiss-cpu | vector index for RAG |
| streamlit, plotly | dashboard |

## 5. Milestones

| # | Milestone | Verification |
|---|---|---|
| M1 | Merge v2 history, blueprint, progress tracker | existing 21 tests pass |
| M2 | Quant engine additions: market analytics, log returns, rolling vol | unit tests |
| M3 | Statistical research module + backtest research layer | unit tests on synthetic data with known answers |
| M4 | Settings, DB, service layer, dataset upload | unit tests |
| M5 | Tool registry, trace, grounding, RAG | unit tests, no network |
| M6 | Orchestrator: deterministic workflow + LLM loop + approvals | tests with a scripted fake LLM client |
| M7 | FastAPI | TestClient integration tests |
| M8 | Streamlit dashboard | smoke run (`streamlit run`), page render check |
| M9 | Docs, CI update | full suite in CI |

## 6. Testing strategy

* **Known-answer unit tests** for every new metric and test: a random walk must fail
  ADF, white noise must pass it, a synthetic cointegrated pair must be detected, and a
  regression on `y = 2x + noise` must recover a slope near 2.
* **Bias guards**: sizing and trade extraction must keep the 1-bar execution lag. The
  train/test split must select parameters only on the training window.
* **AI layer without network**: the OpenAI client is injected. Tests use a scripted fake
  client to check tool routing, rejection of unknown tools and invalid arguments, the
  round limit, approval gating and grounding flags. RAG tests use the local embedder.
* **API integration** with FastAPI `TestClient` against a temporary SQLite database.
* **Regression**: the original 21 v2 tests stay green after every milestone.

---

# v4 architecture: strategy research platform

```
                      Streamlit (8 primary sections)        FastAPI           Agent tools
                                    \                         |                  /
                                     +---- qtap.services (JSON-safe) ---------+
                                     |            |              |            |
   strategy_library  <---- describes ---  signals (equity rules)   options (33 templates)
   (catalog, statuses)                    indicators/conditions    pricing, contracts, data,
                                          state machine, runner    costs, backtest, templates
                                                   \                    /
                                         backtest.engine (signal_close | next_open)
                                         backtest.results.StandardResult
                                                   |
                         compare (one window/capital + disclosures)   research.validation
                                                   |
                                     portfolio.optimizers + portfolio.analytics
```

Design rules:

1. **One standard result.** Every engine returns `StandardResult` (returns, trades, data source,
   timeframe, execution, capital, costs). Comparison and validation work on that, so every
   strategy is measured the same way.
2. **Signal timing is separate from fill timing.** Strategies only decide positions at closes;
   the engine fills them per the execution model.
3. **Status is derived, not declared.** The library computes each strategy's status from its
   engine and data needs, and tests enforce it against the options requirement flags.
4. **No silent substitution.** Missing BANKNIFTY data, missing quotes and missing opens are
   reported, never replaced.
5. **Labels travel with results.** `data_source` (HISTORICAL / SIMULATED), execution model and
   cost model are part of every payload and are shown in the UI.

| Module | Responsibility |
|---|---|
| `signals/indicators.py`, `conditions.py` | Price sources, Bollinger, z-score, RSI, MACD, ROC, Donchian, ATR, VWAP (intraday only); crossover events vs state |
| `signals/engine.py` | Sequential state machine: entries, exits, stops/targets (% / ATR, close-based), reversals, re-entry blocks |
| `signals/strategies.py`, `runner.py` | Strategy families with parameter schemas; sizing and backtest through the engine |
| `options/strategies.py` | 33 templates, FUTURE (proxy) / ratio / back-month legs, exact and model-based analysis, warnings |
| `options/backtest.py`, `templates.py` | Multi-leg, multi-expiry, filters, intraday sessions; research templates |
| `strategy_library/catalog.py` | Descriptions, categories, statuses; generates `docs/STRATEGIES.md` |
| `compare.py`, `research/validation.py`, `portfolio/analytics.py` | Comparison, validation, portfolio analytics |
| `research/montecarlo.py`, `dashboard/monte_carlo_page.py` | Monte Carlo Simulation Lab: block and shuffle bootstrap paths, percentile bands, distributions (v5) |
| `dashboard/components.py`, `equity_lab.py`, `options_page.py`, `research_pages.py` | Reusable UI components and the new pages |
