# AI Trading Analytics Platform (QTAP)

A quantitative trading **strategy research platform** for NSE markets: NIFTY 50 stocks, the
NIFTY 50 and NIFTY BANK indices, and NIFTY/BANKNIFTY index options. You can:

1. Pick a strategy from a categorised library.
2. Read what it does and what it risks.
3. Configure it and see its signals on the chart.
4. Backtest it with explicit execution and cost assumptions.
5. Compare it with other strategies.
6. Stress-test it (train/validation/test, walk-forward, sensitivity, regimes, Monte Carlo).

Data limitations are shown alongside the results.

The guiding rule is **the application calculates; the model explains**. Every number is computed
by deterministic Python. The optional AI assistant only selects validated tools and explains their
outputs, and a grounding check flags any figure it did not get from a tool.

> Research on historical (or clearly labelled **simulated**) data only. Not investment advice.
> No broker connection and no order execution of any kind.

**Version history.**
* v1.0: indicator scripts.
* v2.0: the tested `qtap` research package.
* v3.0: statistics, the agentic AI layer, the API and the dashboard, plus the index options engine
  and configurable moving averages.
* **v4.0**: the Equity & Technical Strategy Lab and the Options Strategy Lab (33 strategies), a
  strategy library, a unified comparison engine, research validation, portfolio analytics,
  BANKNIFTY data and next-bar-open execution. See [RELEASE_NOTES.md](RELEASE_NOTES.md).

**Documentation:** [install](docs/INSTALL.md) · [configuration](docs/CONFIGURATION.md) ·
[architecture](docs/ARCHITECTURE.md) · [data sources](docs/DATA.md) ·
[strategy reference](docs/STRATEGIES.md) · [backtesting assumptions](docs/BACKTESTING.md) ·
[options modelling](docs/OPTIONS_MODELLING.md) · [testing](docs/TESTING.md) ·
[progress log](docs/PROGRESS.md)

---

## What the platform does

| Area | Capabilities |
|---|---|
| Equity & Technical Strategy Lab | Any number of SMA/EMA lines with add/remove, visibility and legends; crossover *events* and state filters with AND confirmations (e.g. EMA 9 crosses above EMA 21 **and** price above SMA 200); Bollinger Band mean reversion (SMA/EMA basis, any SD, touch / close-outside / re-entry entries, middle / opposite / z-score exits); z-score reversion; RSI; MACD; momentum; Donchian and ATR-channel breakouts; volatility-targeted trend; pairs trading; long-only / long-short / short-only; % or ATR stops and targets; fixed-fraction or vol-target sizing; daily / weekly / monthly; candlestick chart with BUY/SELL markers and indicator panels |
| Indices | NIFTY 50 (`^NSEI`) and NIFTY BANK (`^NSEBANK`, validated, added in v4) with a synchronised comparison view; never substituted for each other |
| Options Strategy Lab | NIFTY/BANKNIFTY, 33 strategies (directional, neutral, volatility, advanced multi-leg, income/portfolio); exact max profit/loss and breakevens for single-expiry structures, model-based profiles for calendars/diagonals, Greeks, theta decay, IV by strike, risk warnings, margin status; research templates (0DTE, 9:20 AM, 45 DTE, expiry day, IV regimes, calendars); historical-CSV or simulated chains, always labelled |
| Execution | Signal-close (default) or next-bar-open fills; costs charged once on turnover; options filled at next-bar quotes with spread/slippage and statutory charges; missing prices never invented |
| Comparison | Equity rules, pairs and options on one window and capital: total return, CAGR, volatility, Sharpe, Sortino, drawdown, win rate, profit factor, trades, equity and drawdown curves, monthly returns, trade distributions, plus disclosures of incompatible assumptions |
| Research validation | Train / validation / untouched test, walk-forward, cost and slippage sensitivity, parameter stability, look-ahead-free regime analysis, trade bootstrap, block-bootstrap Monte Carlo (real-world), risk-neutral MC pricing check |
| Portfolio & risk | 6 allocators incl. risk parity and HRP, volatility targeting, fractional Kelly (capped), rebalance-frequency comparison, risk contributions, concentration (HHI, effective N), sector exposure, drawdown episodes; full risk metrics incl. three VaR methods and CVaR |
| Statistics & factors | ADF/KPSS, OLS with Newey-West errors, cointegration, hypothesis tests, distributions; 8 alpha factors with IC; purged walk-forward ML |
| AI layer | Five agent capabilities under one orchestrator; allowlisted, validated tools (incl. strategy library and rule backtests); human approval for consequential actions; traces; FAISS RAG; grounding check |
| Interfaces | Streamlit (Market Overview, Equity Strategy Lab, Options Strategy Lab, Strategy Comparison, Backtesting & Research, Risk Analytics, Portfolio Analytics, AI Research Assistant, plus Statistical Research, AI Research Workflow, Datasets & Knowledge), FastAPI, CLI |
| Data | Offline NSE daily snapshot 2015-2026 (32 stocks + 2 indices), validated uploads (OHLCV and option chains); SQLite or PostgreSQL |

### Feature status

| Status | Features |
|---|---|
| **Implemented and backtestable on bundled data** | All equity/technical rule strategies, pairs, NIFTY/BANKNIFTY comparison, portfolio analytics, comparison and validation, options strategies on **simulated** chains |
| **Implemented; genuine results need your data** | Options backtests on real NSE prices (upload a historical option-chain CSV); intraday options templates (0DTE, 9:20 AM): engine and IST session rules done, intraday chain data required; VWAP: needs intraday bars |
| **Payoff simulation only** | Covered call, protective put, collar, wheel phase 2 (the underlying leg needs futures/ETF data to backtest) |
| **Approximated / model-dependent** | Calendar, diagonal and double-calendar profiles (Black-Scholes back-leg value); simulated option prices (flat volatility, no skew) |
| **Not modelled** | Short-option margin (SPAN + exposure); point-in-time index membership; intraday equity data |

## Architecture

```
 Streamlit dashboard   FastAPI (/docs)   CLI
          \                 |            /
           +------ qtap.services (JSON-safe, shared) ------+
           |                                               |
   deterministic quant engine                 qtap.ai (agentic layer)
   indicators, analytics, research,           tools.py      allowlisted, validated tools
   backtest, portfolio, ml                    agents.py     5 capability bundles + routing
                                              orchestrator  workflow | LLM tool loop | approvals
                                              rag.py        FAISS over docs/knowledge + reports
                                              grounding.py  number-level answer verification
                                                      |
                                   SQLAlchemy: datasets, agent runs + traces, approvals
```

The dashboard, the API and the agents all call the same service layer, so a figure cannot
differ between them. The API's analysis endpoints execute the same validated tools the
agents use.

## The agentic AI layer

**Two modes, one orchestrator.**

1. **Research workflow** (`python -m qtap research TICKER`, dashboard, `POST /research/workflow`).
   A fixed, deterministic pipeline: the Market Research Agent (overview, unusual moves), then
   the Quantitative Research Agent (stationarity, distribution, mean-return test, market model),
   then the Backtesting Agent (strategy comparison, out-of-sample check), then the Risk Analysis
   Agent (metrics, rule-based risk flags), then the Financial Reporting Agent (structured
   markdown report). It needs **no API key**. With a key, the reporting agent adds an executive
   summary written only from a findings digest, and that summary is grounding-checked.
2. **Research assistant** (dashboard chat, `POST /assistant/ask`, `python -m qtap ask "..."`).
   OpenAI tool calling restricted to the tools of the agents routed for the question.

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
* No hardcoded keys: `OPENAI_API_KEY` is read from the environment or `.env` as a `SecretStr`
  and is never logged, stored or returned.

## Quick start

Tested on **Python 3.11**.

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt      # exact, tested dependency versions
pip install -e . --no-deps
cp .env.example .env                      # optional: add OPENAI_API_KEY
```

```bash
streamlit run src/qtap/dashboard/app.py   # dashboard  -> http://localhost:8501
uvicorn qtap.api.main:app --port 8000     # REST API   -> http://localhost:8000/docs
python -m qtap research RELIANCE.NS       # agentic research report (no key needed)
python -m qtap ask "Is TCS cointegrated with INFY since 2021?"   # needs OPENAI_API_KEY
pytest                                    # full suite, fully offline (see docs/TESTING.md)
```

The v2 research pipelines are unchanged:

```bash
python -m qtap analyze RELIANCE.NS          # technical + risk snapshot from the data snapshot
python -m qtap analyze RELIANCE.NS --live   # same, freshly downloaded -> reports/live/ (not committed)
python -m qtap factors | pairs | portfolio | ml | walkforward ^NSEI | all
python -m qtap download                     # refresh the snapshot (changes every result)
```

### Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | unset | Enables the assistant and AI summaries |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat model used for tool calling |
| `RAG_EMBEDDINGS` | `local` | `local` (TF-IDF, offline) or `openai` |
| `DATABASE_URL` | `sqlite:///data/app/qtap.db` | Any SQLAlchemy URL, e.g. PostgreSQL (`pip install -e .[postgres]`) |
| `API_TOKEN` | unset | If set, the API requires an `X-API-Key` header (except `/health`) |

### API overview

| Endpoint | Purpose |
|---|---|
| `GET /instruments`, `GET /strategies` | Available tickers, uploaded datasets, strategies |
| `GET /market/{instrument}/overview`, `/history` | Snapshot and OHLCV with indicators |
| `GET /risk/{instrument}` | Risk metrics |
| `POST /analysis/{tool}` | Any analysis tool (stationarity, regression, cointegration, backtests, OOS validation, portfolio risk...) with the agents' validation |
| `POST /datasets` | Upload and validate an OHLCV CSV, then analyse it as `dataset:<id>` |
| `POST /research/workflow`, `GET /runs/{id}` | Agentic workflow and persisted traces |
| `POST /assistant/ask` | Research assistant (503 without a key) |
| `GET /approvals`, `POST /approvals/{id}/decision` | Human approval of consequential actions |
| `POST /knowledge/search`, `POST /knowledge/documents` | RAG search and document upload |
| `GET /library`, `GET /library/{key}` | Strategy library (descriptions, categories, statuses) |
| `GET /equity/strategies`, `POST /equity/backtest` | Rule-strategy schemas and backtests (execution model, sizing, timeframe) |
| `GET /indices/compare` | NIFTY vs BANKNIFTY |
| `POST /compare` | Unified comparison of equity, pairs and options strategies |
| `POST /research/validation`, `POST /portfolio/analytics` | Validation suite; portfolio analytics |
| `GET /options/strategies`, `GET /options/templates`, `POST /options/analyze`, `POST /options/backtest` | Options lab (simulated chains, labelled) |

---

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

## Moving-average strategies (Equity Strategy Lab, Moving averages tab)

The original moving-average strategy uses **simple** moving averages for both lines and is
labelled **SMA crossover (state-based)**: it is long whenever the fast SMA is above the slow
SMA. Its calculation and signals are unchanged.

The **Moving averages** tab in the Equity Strategy Lab provides configurable crossover strategies (the **Strategy Lab** tab generalises this to any number of averages and confirmation filters):

* **MA crossover (SMA/EMA, on crosses).** Fast and slow averages each have their own type (SMA
  or EMA) and any positive integer period, for example SMA 14/SMA 26, SMA 13/SMA 26,
  EMA 9/EMA 21, EMA 12/EMA 26, SMA 14/EMA 26 or EMA 13/SMA 26. The fast period must be smaller
  than the slow period, and invalid inputs get an explanatory message.
  * **BUY** when the fast MA crosses above the slow MA, and **SELL** when it crosses below. A
    cross is detected by comparing the current bar with the previous bar only, and the position
    is flat until the first cross.
  * Long-only (SELL exits to cash) or long/short (SELL reverses to short).
* **Single moving average.** SMA or EMA with any period. Long while the price closes above
  the average; out (or short) at or below it.
* **Inputs:** instrument, timeframe (daily, weekly Friday close, monthly month-end close),
  date range, and the price source the averages track (close, open, high, low, HL/2, typical
  HLC/3, OHLC/4). Trades are always valued at the close.
* **Execution:** signals decided at the close of bar *t* execute on bar *t+1*, with the same
  commission and slippage settings as the rest of the Strategy Lab.
* **Results:** total return, CAGR, Sharpe, max drawdown, win rate, number of trades, equity
  against buy & hold, drawdown, and the price chart with both averages and BUY/SELL markers.
* **Comparison:** an editable table of configurations is run on the same instrument, period,
  costs and initial capital. Evaluation starts on the first bar where every average exists, and
  the page shows a metrics table and equity curves. Picking the best of several configurations
  on the same history is in-sample and overstates future results.

```python
from qtap import services

services.run_ma_backtest("RELIANCE.NS", {"kind": "crossover", "fast_type": "ema", "fast_period": 13,
                                         "slow_type": "sma", "slow_period": 26},
                         timeframe="weekly", price_source="hlc3")
services.run_ma_comparison("RELIANCE.NS", [
    {"fast_type": "sma", "fast_period": 14, "slow_type": "sma", "slow_period": 26},
    {"fast_type": "sma", "fast_period": 13, "slow_type": "sma", "slow_period": 26},
])
```

## Index options engine (NIFTY / BANKNIFTY)

`src/qtap/options/` is a research and backtesting engine for NSE index options. It reuses
QTAP's risk metrics, dashboard and test infrastructure. It analyses historical or simulated
prices only and never places orders.

| Module | What it does |
|---|---|
| `pricing.py` | Black-Scholes-Merton call/put prices; delta, gamma, theta (per year and per calendar day), vega, rho; implied volatility by Brent's method; ACT/365 time to the 15:30 IST expiry |
| `contracts.py` + `contract_specs.json` | Date-aware lot sizes, strike steps, weekly/monthly expiry rules and holiday adjustment; ATM/ITM/OTM classification |
| `strategies.py` | Long Call, Long Put, Bull Call Spread, Bear Put Spread, Iron Condor, Long Straddle, Long Strangle: net premium, exact max profit/loss, breakevens, payoff curves at and before expiry |
| `data.py` | Validating option-chain CSV loader; `HistoricalChain` (your data) and `SimulatedChain` (model prices) behind one interface |
| `costs.py` | Configurable brokerage, STT, exchange, SEBI, stamp duty, GST; bid-ask spread and slippage fill model |
| `backtest.py` | Multi-leg backtester: entry signals, contract selection, fixed or risk-based sizing, stop-loss / profit-target / time exits, expiry settlement, trade log, equity and drawdown |
| `service.py` | JSON-safe functions used by the dashboard (every result carries `data_source`) |

### Pricing and Greeks methodology

* Black-Scholes-Merton with continuous dividend yield `q`. Pricing off the futures price with
  `q = r` gives Black-76.
* Expiry is the 15:30 IST close on the expiry date. A daily bar on the expiry date has T = 0
  and is valued at intrinsic value.
* Degenerate cases are exact: T = 0 gives intrinsic value, and zero volatility gives the
  discounted forward intrinsic value. Invalid inputs raise errors instead of returning NaN.
* Implied volatility uses Brent's method between 0.01% and 500%. Prices outside the
  no-arbitrage bounds, and options at expiry, are rejected with a reason.
* Greeks are verified against finite differences. Vega and rho are also reported per 1
  percentage point.
* **Black-Scholes limits for Indian index options:** NIFTY and BANKNIFTY options are European
  and cash-settled, which fits the model. Constant volatility does not: real chains show a
  volatility skew and event premia (budget, elections, RBI policy). Weekly options are
  dominated by gamma and jump risk, and theta here uses calendar days.

### Data: historical versus simulated

| | HISTORICAL | SIMULATED |
|---|---|---|
| Source | Your option-chain CSV | Black-Scholes prices from a historical **index** series |
| Volatility | Observed (or solved from prices) per strike | One flat value: trailing 21-day realised vol x multiplier |
| Skew, event premia, liquidity | As in the data | None |
| What results mean | Backtest on recorded prices (still subject to the fill/cost model) | How a strategy behaves under model prices; **not** what it would have earned on NSE |

**No historical option-chain data ships with the repository.** NIFTY can be simulated from the
bundled `^NSEI` series. BANKNIFTY has no bundled index series: upload BANKNIFTY daily index
closes as a dataset to simulate it, or upload a BANKNIFTY option-chain CSV. The dashboard says
so explicitly and never substitutes NIFTY data.

### Historical CSV format

Required columns: `timestamp, underlying, expiry, strike, option_type, close, underlying_price`.
Optional: `open, high, low, volume, open_interest, implied_volatility, bid, ask`. Common
aliases are accepted (`date`, `symbol`, `strike_price`, `CE`/`PE`, `ltp`, `oi`, `iv`, `spot`),
and IV may be decimal or percent.

```csv
timestamp,underlying,expiry,strike,option_type,open,high,low,close,volume,open_interest,implied_volatility,underlying_price
2024-01-10,NIFTY,2024-01-25,21500,CE,118.0,131.5,110.2,120.5,152340,1843200,14.2,21618.7
2024-01-10,NIFTY,2024-01-25,21500,PE,35.0,41.0,28.4,30.0,98110,2210400,15.1,21618.7
```

(The rows above only illustrate the format. They are not real quotes.)

The loader drops and counts rows that are unusable: unparseable dates, unknown underlyings,
invalid option types, non-positive strikes or prices, expiries before the timestamp, and
duplicates. It reports unsorted input and warns about strikes off the configured grid or
expiries outside the configured calendar.

### Backtest timing and missing data

* Decisions on bar *t* (entry signal, contract selection on the spot at *t*, stop and target
  checks) execute at bar *t+1* prices. A test proves that rewriting future prices does not
  change earlier trades.
* Open positions settle at intrinsic value on the underlying close of the expiry date. A
  missing settlement price is estimated from the prior close and flagged.
* Missing quotes are never invented. Entries are skipped and logged, marks reuse the last
  price and are counted as `stale_marks`, and exits are retried on the next bar.

### Running it

```bash
streamlit run src/qtap/dashboard/app.py          # then open "Options Strategy Lab" in the sidebar
```

The page offers the underlying and data-source selectors, expiry and strike selection with
moneyness, all seven strategies, a payoff diagram with breakevens, Greeks, theta decay, an IV
chart (when data has it), and a backtest form with metrics, equity curve, drawdown and trade
history.

Sample backtest from Python (simulated NIFTY):

```python
from qtap.options import service
from qtap.options.backtest import OptionsBacktestConfig

chain = service.make_chain("NIFTY", "SIMULATED", start="2023-01-01")
result = service.run_backtest(chain, OptionsBacktestConfig(strategy="iron_condor", min_days_to_expiry=3))
print(result["stats"])          # includes data_source = "SIMULATED"
```

Historical data:

```python
from qtap.options.data import load_option_chain_csv

df, report = load_option_chain_csv(open("my_nifty_chain.csv", "rb").read())
chain = service.make_chain("NIFTY", "HISTORICAL", chain_df=df)
```

### Contract specification warning

Lot sizes, expiry weekdays and weekly-expiry availability change by NSE circular. The values
in `src/qtap/options/contract_specs.json` are the maintainer's best understanding and are
marked `"verified": false`. The same applies to the charge rates in `costs.py`. **Verify both
against current NSE circulars and your broker's tariff before relying on results.** With
historical data, the expiries in the file take precedence over the configured calendar.

### Options limitations

* **Margin for short options is not modelled.** Strategies with short legs (spreads, iron
  condor) report margin as unavailable, because NSE SPAN plus exposure margin is not
  implemented. The backtester only checks that premium debits fit within cash.
* Simulated prices have no skew and no event premia, and assume liquidity at every listed strike.
* Daily bars: intraday stops, early-morning gaps and expiry-day pin risk are not captured.
* The fill model is a percentage spread plus slippage ticks unless your data has bid/ask.
* Physical delivery and early exercise do not apply (the contracts are European and
  cash-settled). STT on in-the-money long options settled at expiry is charged.

## Research results from the quant engine

Generated by `python -m qtap all` from the committed snapshot. Full reports are in [`reports/`](reports).

### Key results (out of sample, net of costs)

#### 1. Portfolio construction - monthly rebalance, 252-day window, Ledoit-Wolf covariance

| | Equal weight | Inverse vol | Min variance | Max Sharpe | Risk parity | HRP | NIFTY 50 |
|---|---|---|---|---|---|---|---|
| CAGR | 18.0% | 17.5% | 15.2% | 10.5% | 17.2% | 17.0% | 11.7% |
| Sharpe | 0.74 | 0.73 | 0.65 | 0.30 | 0.73 | 0.73 | 0.36 |
| Max drawdown | -34.4% | -33.3% | **-26.7%** | -34.3% | -31.8% | -30.2% | -38.4% |
| Beta | 0.90 | 0.88 | 0.69 | 0.78 | 0.84 | 0.82 | 1.00 |

* Risk-based allocators (risk parity, HRP, min variance) cut drawdowns 3-8 points versus equal
  weight while keeping most of the return.
* **Max Sharpe is the worst method** even with shrunk expected returns: estimation error in the
  mean vector dominates, and it trades 6x a year. This is the classic argument for risk-based
  allocation.
* All universe portfolios beat the index partly because of **survivorship bias**: the universe is
  *today's* NIFTY 50 members. See [limitations](#limitations).

![Allocation methods](reports/figures/portfolio_equity.png)

#### 2. Statistical arbitrage - pairs trading (2021-2026)

| | Naive data-mined pairs | Sector-constrained, re-formed yearly | NIFTY 50 |
|---|---|---|---|
| CAGR | -7.1% | **+3.2%** | 11.1% |
| Max drawdown | -39.3% | **-8.8%** | -17.2% |
| Beta to NIFTY | -0.16 | **-0.04** | 1.00 |
| Positive years | 1 / 6 | **5 / 6** | 5 / 6 |

Screening all 465 pairs for cointegration surfaces economically unrelated "pairs"
(e.g. a cement company against a power utility). Those relationships are false discoveries and
lose money out of sample. Three changes made the strategy work:

1. Only test same-sector pairs whose daily-return correlation is above 0.4.
2. Re-select pairs every year from the trailing 3 years.
3. Freeze the hedge ratio at the formation-period estimate instead of a noisy rolling one.

The result is a near-zero-beta return stream with a small drawdown. Its excess return over the
6.5% risk-free rate is still negative, so it is a diversifier rather than a stand-alone strategy.

![Pairs](reports/figures/pairs_equity.png)

#### 3. Cross-sectional factors (IC on next 5-day returns, 2015-2026)

| Factor | Mean rank IC | t-stat | Q5-Q1 gross / yr |
|---|---|---|---|
| RSI reversion | 0.029 | 2.9 | 16.0% |
| Short-term reversal (5d) | 0.029 | 3.0 | 16.9% |
| Amihud illiquidity | 0.013 | 1.5 | 7.8% |
| 12-1 momentum | 0.010 | 0.9 | -0.7% |
| Distance to 52-week high | -0.019 | -1.7 | -9.9% |

* Short-horizon **reversal** is the only statistically significant effect in Indian large caps.
  Momentum is weak.
* The gross quintile spread is large, but the long/short portfolio needs about 49x annual
  turnover. After 8 bps of costs per trade, almost nothing is left. Smoothing the composite score
  (5-day EWMA) halves turnover. The factor tilt is more useful inside a long-only book: the
  long-only RSI-reversion portfolio returned 19.2% CAGR with Sharpe 0.78 vs 0.36 for NIFTY in the
  second half of the sample.
* Factors for the composite were selected on 2015-2020 only and evaluated on 2021-2026.

#### 4. Walk-forward ML stock selection

Gradient-boosted trees predict whether each stock beats the cross-sectional median over the
next 5 days. The model is re-fit every year on an expanding window, and the training labels that
overlap each test block are purged, with a 5-day embargo.

* Pooled out-of-sample **AUC 0.506**, IC 0.011 (t = 1.2). The signal is real but very weak, and
  transaction costs consume it in a long/short form.
* This is the expected outcome for daily-bar price features on liquid large caps. The value of
  the module is the leakage-free evaluation framework, which is reusable for richer
  features (fundamentals, order flow, alternative data).

#### 5. Walk-forward timing on NIFTY 50

| | SMA crossover (walk-forward) | SMA crossover (in-sample best) | Buy & hold |
|---|---|---|---|
| CAGR | 11.0% | 11.3% | 10.8% |
| Sharpe | 0.41 | 0.45 | 0.31 |
| Max drawdown | **-12.8%** | -12.8% | -38.4% |

Trend timing roughly matches buy-and-hold returns with a third of the drawdown. The gap between
the in-sample optimum and the walk-forward result is the overfitting premium.

---

## Methodology safeguards

* **No look-ahead.** Target weights decided at close *t* are applied to returns from *t+1*.
  A unit test proves a same-day signal earns nothing once lagged.
* **Realistic portfolio mechanics.** Weights drift with prices between rebalances, and costs are
  charged on actual turnover (3 bps commission + 5 bps slippage).
* **Out-of-sample everything.** Walk-forward parameter selection, yearly pair re-formation,
  factor selection on the first half only, and purged/embargoed ML training.
* **Robustness checks.** Parameter-sensitivity heatmaps, IC decay across horizons, rolling IC
  and calendar-year breakdowns.
* **AI cannot invent metrics.** Tools compute, the model explains, and the grounding check
  flags unsupported figures. Tests run the assistant loop against a scripted fake LLM to
  verify routing, rejection of invalid tools and arguments, approval gating and grounding.
* **Train/test separation is tested.** Scrambling the test period does not change which
  parameters are selected.

## Project structure

```
src/qtap/
├── data/                    # NSE snapshot loader, Yahoo download, uploaded-CSV validation
├── indicators/technical.py  # SMA, EMA, RSI, MACD, Bollinger, ATR
├── analytics/               # risk metrics, market analytics, trend classification
├── backtest/                # engine, strategies, walk-forward, research (sizing, trades, OOS)
├── research/                # statistics, factors, factor evaluation, pairs trading
├── portfolio/optimizers.py  # covariance estimators + 6 allocators
├── ml/                      # features, purged walk-forward model
├── reporting/               # matplotlib charts + markdown reports (v2 pipelines)
├── options/                 # index options: pricing, contracts, 33 strategies, data, costs, backtest, templates
├── signals/                 # equity rule engine: indicators, conditions, state machine, strategies, runner
├── strategy_library/        # descriptions, categories and statuses for every strategy
├── compare.py               # unified strategy comparison with disclosures
├── ai/                      # tools, agents, orchestrator, rag, grounding, trace, llm
├── api/main.py              # FastAPI backend
├── dashboard/               # Streamlit app + Plotly charts
├── services.py              # shared JSON-safe service layer
├── settings.py, db.py       # env configuration, SQLAlchemy models
├── pipelines.py             # v2 end-to-end studies
└── __main__.py              # CLI
docs/knowledge/              # RAG corpus: metrics, methodology, statistical tests, limitations
tests/                       # unit, integration, API and dashboard tests (docs/TESTING.md)
reports/                     # generated v2 research reports and figures
```

## Limitations

* **Survivorship bias.** The universe is the current NIFTY 50 membership, so stocks that were
  dropped from the index are missing. This inflates long-only and equal-weight results versus
  the index. A point-in-time constituent list would fix it.
* Daily bars only. Costs are a linear bps model with no market-impact or borrow costs for the
  short leg (Indian single-stock shorting is in practice done via futures).
* Yahoo Finance data is not institutional-grade (corporate-action adjustments, occasional gaps).
* The trend label is a descriptive indicator rule. It has not been validated as a signal.
* The grounding check verifies that numbers *exist* in tool outputs. It cannot prove an
  explanation is correct, and a low-precision number can match an unrelated value by
  coincidence.
* The live assistant has been tested against a scripted fake client. Answer quality with a
  real model depends on the model and has not been benchmarked here.
* The API has optional shared-token auth, not user accounts. It is intended for local or
  private deployment.

## Roadmap

* Point-in-time index membership and sector-neutral factor portfolios
* Intraday data and an event-driven execution simulator
  (see [futures-derivatives-strategy-backtesting](https://github.com/koushiksoppa/futures-derivatives-strategy-backtesting))
* Fundamental and sentiment features for the ML pipeline
* An evaluation set of research questions to benchmark assistant answers with real models
* Paper-trading simulation fed by the research workflow (still no live execution)

---

## Author

**Koushik Soppa**
Aspiring Quantitative Researcher | Data Analyst | Trading Systems
GitHub: https://github.com/koushiksoppa

## License

MIT - see [LICENSE](LICENSE).
