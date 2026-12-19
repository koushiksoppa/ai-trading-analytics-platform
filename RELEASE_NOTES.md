# Release notes

## v5.1.0 - Groq LLM provider

### New
* `LLM_PROVIDER=groq` runs the AI assistant and report summaries on Groq (`GROQ_API_KEY`; `GROQ_MODEL`,
  default `openai/gpt-oss-120b`; `GROQ_BASE_URL`, default `https://api.groq.com/openai/v1`) through the
  existing OpenAI Python SDK. The selected model is used for chat, tool calling, report narratives, run
  records and execution traces.
* Settings can come from Streamlit secrets (read explicitly through `st.secrets`), after environment
  variables and `.env`. An empty value in `.env` does not hide a secret.
* Missing, malformed or placeholder keys, an unknown provider or a non-https Groq endpoint disable the
  assistant with a clear message. Provider error messages name the provider and never include the key.

### Security
* AI access stays disabled on public deployments: a key in Streamlit secrets is treated as a shared hosted
  key, and `PUBLIC_DEPLOYMENT=true` does the same elsewhere, until usage controls are implemented.
* `.streamlit/secrets.toml` is gitignored.

### Compatibility
* OpenAI stays the default; existing `OPENAI_*` configuration, error messages and behaviour are unchanged.
  Setting only `GROQ_API_KEY` does not switch provider.
* OpenAI embeddings for RAG are used only with the OpenAI provider; with Groq, retrieval uses the local
  TF-IDF embedder.
* `/health` also reports `llm_provider`.
* Not verified against the live Groq API: all tests are offline with a mocked client.

## v5.0.1 - Monte Carlo shuffle memory fix

### Fixed
* `research.montecarlo.shuffle_paths` no longer copies the whole history once per path before shuffling. Rows are
  shuffled in chunks of about 1 million values, so scratch memory no longer scales with the number of paths. For
  histories of up to 1 million observations the chunk buffer is about 8 MB (measured peak about 17-24 MB, because
  NumPy's shuffle makes a temporary copy of the chunk). A longer history needs at least one full history row
  (8 bytes per observation; measured peak about three rows). The output array still scales with paths x horizon
  (8 bytes per cell).
  Example: 10,000 paths x 252 bars on the NIFTY history fell from 471 MB to 101 MB peak; a 100,000-bar history,
  which previously needed several GB, now runs in about 20 MB.
* Results are **identical** for every seed: chunks are processed in the same order, so the random generator is
  consumed exactly as before (tested against the v5.0.0 implementation).
* The shuffle bootstrap is limited to 200 million shuffled values per run (paths x history length per pass), with a
  message giving the largest allowed number of paths. Bundled data is far below the limit (10,000 paths on the
  longest daily history is 29 million).

## v5.0.0 - Monte Carlo Simulation Lab

### New
* **Monte Carlo Simulation Lab** (new primary dashboard section, after Backtesting & Research).
  * Pick an instrument, a library strategy (or buy & hold), timeframe and historical window. The strategy's net
    returns come from the regular backtest engine on the bundled historical data. No returns are synthesised.
  * **Block bootstrap** (stationary, configurable mean block size) and **random shuffle bootstrap** (permutation
    without replacement, which removes time-series dependence and is labelled as not equivalent).
  * 250 to 10,000 paths, 6-month to 10-year horizon, seed for exact reproducibility.
  * Equity fan chart with 5/25/50/75/95th percentile bands, bold median, starting-capital line and 40 real sample
    paths; terminal-wealth, max-drawdown and CAGR histograms with median and 5th/95th markers.
  * KPI cards: paths, probability of loss, median and 5th percentile terminal wealth, median CAGR, median and tail
    (95th percentile) max drawdown. CSV export of per-path results and the percentile summary.
  * Visible disclaimer: simulations are hypothetical scenarios based on historical return behavior, not
    predictions or guaranteed future outcomes.
* `research.montecarlo` (simulation, separate from the UI) and `services.monte_carlo_lab`.

### Changed
* `research.validation.monte_carlo_returns` now builds its paths through the new `block_bootstrap_paths` and
  `path_statistics` helpers. Its output is unchanged for every seed (verified against v4.0.0), and path generation
  is faster.
* The lab measures drawdown from the starting capital. `monte_carlo_returns` and the backtest engine keep their
  existing convention.
* Navigation: nine primary sections. The navigation test was updated for the new section; no test was removed.

### Known limitations
* Resampling reuses one history: both methods inherit its regime mix, survivorship bias and any overfitting of the
  strategy's parameters. Neither method can produce returns that never occurred.
* The block bootstrap runs in a Python loop: about 5 seconds for 5,000 paths of 5 years of daily bars.
* No API endpoint for the lab yet (dashboard and service layer only).

## v4.0.0 - Strategy research platform (release candidate)

### New
* **Equity & Technical Strategy Lab.**
  * Strategy library with categories, search and status filters, plus a 12-question
    description for every strategy.
  * Rule engine: any number of SMA/EMA lines; crossover events and state filters with AND
    confirmations.
  * Strategy families: Bollinger and z-score mean reversion, RSI, MACD, momentum, Donchian and
    ATR-channel breakouts, volatility-targeted trend, pairs trading.
  * Long-only, long/short or short-only; percent or ATR stops and targets; fixed-fraction or
    volatility-target sizing; daily, weekly or monthly bars.
  * Candlestick chart with BUY/SELL markers and indicator panels.
* **BANKNIFTY data.** `^NSEBANK` daily history 2015-2026, validated and added to the snapshot
  without changing existing series. NIFTY vs BANKNIFTY comparison view. BANKNIFTY options can be
  simulated.
* **Execution.** Configurable next-bar-open fills. Signal-close stays the default and is
  unchanged. Missing opens defer fills instead of inventing prices.
* **Options Strategy Lab: 33 strategies.**
  * New: bull put and bear call spreads, ratio backspreads, short straddle and strangle, iron and
    long iron butterflies, jade lizard, short box, call/put calendars, diagonal, call/put
    butterflies and broken-wing butterflies, call/put ratio spreads, double calendar, covered
    call, cash-secured put, protective put, collar, and a two-phase wheel.
  * Ratio and multi-expiry legs. The underlying leg is modelled as an index future/ETF proxy.
  * Risk warnings and margin status per strategy.
* **Options backtester.**
  * Ratio quantities; multi-expiry positions (back legs closed at quote).
  * Target-DTE expiry selection; premium, ATM-IV and IV-rank filters using past data only.
  * Intraday entry/exit times with IST session rules and 15:30 settlement; expiry-day-only entries.
* **Research templates.** 0DTE, 9:20 AM, 45 DTE, expiry day, high/low IV, calendars. Intraday
  templates are marked as requiring intraday chain data.
* **Strategy comparison.** One window and one capital base across equity, pairs and options, with
  explicit disclosures of incompatible assumptions.
* **Research validation.** Train/validation/untouched test, walk-forward, cost and slippage
  sensitivity, parameter stability, regime analysis, trade bootstrap and Monte Carlo
  (real-world). The risk-neutral pricing check is labelled separately.
* **Portfolio analytics.** Fractional Kelly with caps, volatility-target overlay, rebalance
  frequency, concentration, sector exposure, drawdown episodes.
* **Dashboard.** Eight primary sections: Market Overview, Equity Strategy Lab, Options Strategy
  Lab, Strategy Comparison, Backtesting & Research, Risk Analytics, Portfolio Analytics and AI
  Research Assistant. The three existing extra tools (Statistical Research, AI Research Workflow,
  Datasets & Knowledge) are kept.
* **API.** Library, equity backtests, index comparison, comparison, validation, portfolio and
  options endpoints. New agent tools: `describe_strategy` and `backtest_rule_strategy`.
* **CLI.** `add-index SYMBOL` and `strategy-docs`.
* **Docs.** Installation, configuration, data sources, strategy reference (generated from the
  catalog), backtesting assumptions, options modelling, testing.

### Changed
* Dashboard pages renamed to the new structure: "Strategy lab" became "Equity Strategy Lab", and
  "Index options" became "Options Strategy Lab". All previous tabs remain available.
* `services.to_jsonable` handles pandas Index and extension arrays, NumPy scalars and `pd.NA`.
* Simulated option chains also list the next three monthly expiries.
* `services.snapshot_tickers()` includes both indices.

### Compatibility
* No new dependencies. Existing API endpoints, CLI commands and default execution are
  unchanged.
* Tests that referenced renamed pages were updated to the new page names. The test checking the
  missing-BANKNIFTY-index path now uses a registry without that series. No test was removed.

### Known limitations
* No genuine NSE option-chain history is bundled. Options results on bundled data are
  **SIMULATED** (Black-Scholes, flat volatility) and are not evidence of historical profitability.
* Contract specifications and charge rates are unverified defaults.
* Short-option margin is not modelled.
* Intraday templates and VWAP need intraday data.
* Survivorship bias in the equity universe.
* The AI assistant has not been evaluated with a real LLM key.
