# Release notes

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
