# Build progress - v3 agentic research upgrade

Branch: `feature/agentic-research-platform`. A phase is marked **Done** only when its code
exists and its tests pass (`pytest`: 105 passed, offline, Python 3.11.9).

| Phase | Description | Status | Evidence |
|---|---|---|---|
| 0 | Merge the v2 `qtap` research package (quant-trading-analytics-platform history, fast-forward, 12 commits) | Done | v2 suite: 21 tests |
| 1 | Repository audit and architecture blueprint | Done | [`ARCHITECTURE.md`](ARCHITECTURE.md) |
| 2 | Quant engine additions: log returns, rolling volatility, unusual moves, market overview | Done | `tests/test_quant_research.py` |
| 3 | Statistical research (ADF, KPSS, OLS/HAC, Engle-Granger, t-tests, Jarque-Bera, correlation) and backtest research (sizing, trade log, comparison, train/test) | Done | `tests/test_quant_research.py` (21 tests) |
| 4 | Settings, persistence (SQLite/PostgreSQL), dataset upload, shared service layer | Done | `tests/test_services.py` |
| 5 | Agentic layer: tool registry, agents, orchestrator, approvals, traces, RAG (FAISS), grounding | Done | `tests/test_ai_layer.py` (scripted fake LLM) |
| 6 | FastAPI backend | Done | `tests/test_api.py` (TestClient) |
| 7 | Streamlit dashboard | Done | `tests/test_dashboard.py` (AppTest renders all 7 pages) + manual check in a browser |
| 8 | CLI (`research`, `ask`), packaging, lock file, CI, README | Done | CI workflow runs tests + CLI smoke |

## Verified vs not verified

* **Verified by tests:** every quant and statistics function (known-answer synthetic data),
  look-ahead guards, train/test isolation, tool validation, approval gating, grounding,
  RAG retrieval, the full research workflow on real snapshot data, every API endpoint, and
  every dashboard page rendering.
* **Not verified:** the conversational assistant with a *real* OpenAI model. No API key was
  available during development. The tool loop is tested end to end with a scripted fake
  client that reproduces the OpenAI response shape. Run `python -m qtap ask "..."` with
  `OPENAI_API_KEY` set to try it live.
* **Not verified:** PostgreSQL. The code is database-agnostic SQLAlchemy and was run on SQLite.

## Decisions

* **No LangChain.** A short, explicit tool loop on the OpenAI SDK (the pattern from the
  ai-business-intelligence-platform assistant) is easier to audit and test.
* **No Prophet.** Price forecasting is out of scope for a research platform that must not
  imply future profits. Predictive modelling stays in the walk-forward ML module, which
  reports its weak out-of-sample skill.
* **Local embeddings by default.** TF-IDF + FAISS keeps RAG offline and reproducible.
  OpenAI embeddings are optional.
* **Approval for consequential actions** covers universe-wide scans and writing reports to
  disk. There is no order execution to approve, by design.

## Next steps

1. Benchmark the assistant with a real model on a fixed question set and score its grounding.
2. Point-in-time NIFTY 50 membership to remove survivorship bias.
3. User accounts on the API if it is deployed beyond a single user.
