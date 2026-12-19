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

---

# Build progress - index options engine (NIFTY / BANKNIFTY)

Branch: `feature/index-options-engine` (from `main` at `03787b3`). Full suite: 163 passed
(105 existing + 44 options engine + 14 options dashboard).

| Milestone | Description | Status | Evidence |
|---|---|---|---|
| O1 | Date-aware contract specs (lot size, strike step, expiry weekday, weekly availability, holidays) | Done | `tests/test_options.py` (custom spec fixtures) |
| O2 | Black-Scholes-Merton pricing, Greeks, implied volatility, time to expiry, edge cases | Done | reference values, put-call parity, finite-difference Greeks, IV round trips |
| O3 | Seven strategies with exact max profit/loss, breakevens, payoff curves; margin flagged | Done | brute-force grid comparison on random multi-leg positions |
| O4 | Option-chain CSV loader/validator; historical and simulated chain providers | Done | validation drop/warning counts; source labels |
| O5 | Cost and fill model (statutory charges, spread, slippage) | Done | charge arithmetic tests |
| O6 | Multi-leg backtester (lagged execution, sizing, exits, expiry settlement, missing data) | Done | P&L accounting, settlement = payoff function, no-look-ahead, missing-quote tests |
| O7 | Streamlit "Index options" page | Done | `tests/test_options_dashboard.py` (AppTest) + browser check at desktop and 375px width |

## Not verified / not available

* **Contract specifications and charge rates** are unverified defaults (`"verified": false`).
  They must be checked against NSE circulars and the broker's tariff.
* **No real option-chain data was available.** The historical path is tested only with synthetic
  chains built inside the tests. No backtest of real NSE option prices has been run.
* **BANKNIFTY** cannot be simulated from the bundled snapshot (no index series). It needs an
  uploaded index series or option-chain file.
* **Short-option margin** (NSE SPAN + exposure) is not implemented and is reported as unavailable.

## Next steps for genuine historical NIFTY/BANKNIFTY backtesting

1. Obtain licensed historical option-chain data (e.g. NSE bhavcopy archives or a data vendor)
   and convert it to the documented CSV format.
2. Add a BANKNIFTY index series (or rely on `underlying_price` in the chain file).
3. Verify `contract_specs.json` rules and `CostModel` rates for the backtest period.
4. Add a SPAN-style margin model before evaluating short-premium strategies on capital.

---

# Build progress - configurable moving averages (Strategy Lab)

Branch: `feature/advanced-moving-averages` (based on `feature/index-options-engine`, so merge it
after the options PR).

| Item | Status | Evidence |
|---|---|---|
| Audit: the original strategy uses SMA for both lines (state-based); relabelled "SMA crossover", calculation unchanged | Done | test asserts the original formula |
| SMA/EMA helper with integer-period validation | Done | `tests/test_moving_averages.py` |
| Configurable crossover (independent fast/slow types and periods), event-based BUY/SELL on previous-vs-current bar | Done | crossover-detection, mixed-type and no-future-data tests |
| Single moving-average price rule | Done | rule test |
| Timeframe (daily/weekly/monthly), date range, price source; annualisation per timeframe | Done | resampling and price-source tests |
| Backtest integration (existing engine, costs, 1-bar lag): total return, CAGR, Sharpe, max drawdown, win rate, trades, equity vs buy & hold | Done | signal-timing and metric-consistency tests |
| Comparison of several configurations on an identical window, capital and costs | Done | identical-window test |
| Strategy Lab "Moving averages" tab (signals chart, validation messages, comparison editor) | Done | AppTest dashboard tests |
| Agent tools accept SMA/EMA type parameters | Done | tool test |

Note: committed v2 reports under `reports/` still read "MA crossover". They are generated
artifacts and will say "SMA crossover" the next time `python -m qtap walkforward` is run.

---

# Build progress - v5.0.0 Monte Carlo Simulation Lab (`feature/monte-carlo-lab`)

Branch created from `origin/main` at `9e88758` (after PR #6). Not merged or deployed.

| Item | Status | Evidence |
|---|---|---|
| Path generator extracted from `monte_carlo_returns` (output unchanged, faster) | Done | exact comparison with v4.0.0 outputs; `test_research_v4.py` |
| Block and random shuffle bootstrap, percentile bands, KPIs, validation | Done | `tests/test_montecarlo.py` |
| Service on real backtest returns (strategies and buy & hold) | Done | service tests on the NSE snapshot |
| Dashboard page: fan chart, three histograms, KPI cards, CSV export | Done | `tests/test_monte_carlo_dashboard.py`; browser check at desktop and 375px widths |
| README, BACKTESTING, TESTING, ARCHITECTURE, release notes | Done | this branch |

## Not verified
* No API endpoint or agent tool for the lab.
* Performance measured on one Windows laptop only.

---

# Build progress - v4 release candidate (`release/qtap-v4`)

Branch created from `origin/main` at `74208ae` (after PR #4). One continuous build; nothing
merged or deployed.

| Phase | Scope | Status |
|---|---|---|
| 1 | Validated `^NSEBANK` daily data; `add-index` CLI; BANKNIFTY simulation | Done |
| 2 | Next-bar-open execution (signal-close default unchanged), deferred fills | Done |
| 3 | Equity rule engine: indicators, conditions, state machine, 9 strategy families + pairs, runner, standard results | Done |
| 4 | Options: 33 strategies, FUTURE/ratio/multi-expiry legs, backtester filters and intraday sessions, research templates | Done |
| 5 | Strategy library with derived statuses; generated `docs/STRATEGIES.md` | Done |
| 6 | Comparison engine, research validation, portfolio analytics | Done |
| 7 | Dashboard restructure (8 primary sections), API endpoints, agent tools | Done |
| 8 | Documentation, release notes, version 4.0.0 | Done |

## Verified
* The full offline test suite and `pip check` (results in the release report and RELEASE_NOTES).
* Dashboard pages rendered in a browser at desktop and 375px widths with no exceptions and no
  horizontal overflow.

## Not verified / requires external data
* Options strategies on genuine NSE option-chain history (none bundled).
* Intraday templates (0DTE, 9:20 AM) and VWAP on real intraday data (tested with synthetic
  fixtures only).
* Backtests of covered call / protective put / collar / wheel (needs futures or ETF data).
* Contract specifications and charge rates (unverified defaults).
* The AI assistant with a real LLM key.
