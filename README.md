<div align="center">

# QTAP · Quantitative Trading Analytics Platform

**A quantitative strategy research platform for Indian markets: NIFTY 50 stocks, the NIFTY and BANKNIFTY indices, and NIFTY/BANKNIFTY index options.**

Configure a strategy, see its signals on the chart, backtest it with explicit execution and cost assumptions,
compare it with alternatives, and stress-test it before trusting it.

[![Live demo](https://img.shields.io/badge/Live%20demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://koushiksoppa-ai-trading-analytics-pl-srcqtapdashboardapp-dolkeh.streamlit.app/)
[![Tests](https://github.com/koushiksoppa/ai-trading-analytics-platform/actions/workflows/tests.yml/badge.svg)](https://github.com/koushiksoppa/ai-trading-analytics-platform/actions/workflows/tests.yml)
![Version](https://img.shields.io/badge/version-5.1.0-1f6feb)
![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**[▶ Open the live demo](https://koushiksoppa-ai-trading-analytics-pl-srcqtapdashboardapp-dolkeh.streamlit.app/)**

</div>

> [!NOTE]
> The live demo is deployed from `main`. The **Monte Carlo Simulation Lab** (v5.0.0) appears there once its pull
> request is merged and the app is redeployed. To try it now, run the dashboard locally ([Quick start](#quick-start)).

> [!IMPORTANT]
> Research software on historical or clearly labelled **simulated** data. It is not investment advice, has no
> broker connection and cannot place orders. Options results on bundled data use Black-Scholes model prices, not
> NSE quotes.

---

## Contents

[Highlights](#highlights) · [Equity Strategy Lab](#equity--technical-strategy-lab) ·
[Options Strategy Lab](#indian-options-strategy-lab) · [Backtesting](#backtesting-engine) ·
[Comparison & research](#strategy-comparison--research-validation) · [Monte Carlo lab](#monte-carlo-simulation-lab) ·
[Portfolio analytics](#portfolio--risk-analytics) ·
[Research outputs](#research-outputs) · [Architecture](#architecture) · [Tech stack](#tech-stack) ·
[Quick start](#quick-start) · [Testing](#testing) · [Data & model limitations](#data--model-limitations) ·
[Documentation](#documentation)

## Highlights

| | |
|---|---|
| 🧭 **45-strategy library** | Categories, search and a status for every strategy. Each one is described in plain language: outlook, construction, entry/exit, risks, max profit/loss, breakevens, Greeks and data needs |
| 📈 **Equity & technical lab** | Any number of SMA/EMA lines, crossover *events* with confirmation filters, Bollinger and z-score mean reversion, RSI, MACD, momentum, breakouts, volatility strategies, pairs trading |
| 🧮 **Options lab** | 33 NIFTY/BANKNIFTY strategies, from spreads to calendars, butterflies and collars. Exact payoff analytics, Greeks, IV, risk warnings and research templates (0DTE, 9:20 AM, 45 DTE, volatility regimes) |
| ⚖️ **Honest backtesting** | Signal timing kept separate from fill timing; signal-close or next-bar-open execution; costs charged once; missing prices never invented |
| 🔬 **Research validation** | Train / validation / untouched test, walk-forward, cost and slippage sensitivity, parameter stability, market regimes, Monte Carlo |
| 🎲 **Monte Carlo Simulation Lab** | Resample a strategy's real backtest returns into thousands of equity paths (block or shuffle bootstrap): fan chart, terminal-wealth, drawdown and CAGR distributions, probability of loss, CSV export |
| 🤖 **AI research assistant** | Optional. An LLM that can only call validated, deterministic tools; a grounding check flags any number it did not get from a tool |
| ✅ **Engineering** | Modular Python package, FastAPI + Streamlit on one shared service layer, 572 offline automated tests, CI on every push and PR |

## Equity & Technical Strategy Lab

Pick a strategy from the library, read what it does, configure it, and see every signal on a candlestick chart before
backtesting it.

| Family | What you can configure |
|---|---|
| **Moving averages** | Add/remove any number of SMA/EMA lines (visibility toggles, legends). Entry = crossover *event* AND filters, e.g. *EMA 9 crosses above EMA 21 and price is above SMA 200*. State rules only when explicitly enabled |
| **Mean reversion** | Bollinger Bands (SMA/EMA basis; 1, 1.5, 2, 2.5, 3 or any SD; touch, close-outside or re-entry entries; middle, opposite-band or z-score exits) and z-score entry/exit/stop thresholds |
| **Momentum & trend** | RSI (reversion or momentum style), MACD with zero-line filter, rate-of-change momentum, volatility-targeted trend |
| **Breakout & volatility** | Donchian channels (prior bars only), ATR/Keltner volatility breakout |
| **Statistical arbitrage** | Cointegrated pairs with rolling hedge ratio and z-score spread rules |
| **Common controls** | Long-only / long-short / short-only · % or ATR stop-loss and take-profit · fixed-fraction or volatility-target sizing · daily, weekly or monthly bars · seven price sources |

Instruments: 32 NIFTY 50 stocks, **NIFTY 50** and **NIFTY BANK** (validated daily history 2015-2026), plus uploaded
OHLCV files. A side-by-side NIFTY vs BANKNIFTY view shows rebased prices, correlation and beta. One index is never
substituted for another.

## Indian Options Strategy Lab

| Category | Strategies |
|---|---|
| **Directional** | Long Call/Put · Bull Call / Bear Put / Bull Put / Bear Call spreads · Call & Put Ratio Backspreads |
| **Neutral & range-bound** | Short Straddle/Strangle · Iron Condor · Iron Butterfly · Long Iron Butterfly · Jade Lizard · Short Box |
| **Volatility** | Long Straddle/Strangle · Call & Put Calendars · Diagonal · Double Calendar |
| **Advanced multi-leg** | Call/Put Butterflies · Broken-Wing Butterflies · Call/Put Ratio Spreads |
| **Income & portfolio** | Covered Call · Cash-Secured Put · Protective Put · Collar · Wheel (cash-settled analogue) |

* **Exact analytics.** Max profit, max loss and breakevens are computed analytically for single-expiry structures.
  Calendars and diagonals get labelled model estimates, because their payoff depends on back-month volatility.
* **Black-Scholes** prices, Greeks (Δ Γ Θ V ρ) and a robust implied-volatility solver; theta-decay and IV-by-strike charts.
* **Date-aware contract specs** (lot sizes, expiry weekdays, holidays) in an editable file, marked *unverified*.
* **Research templates.** 0DTE iron condor and credit spreads, 9:20 AM short straddle/strangle, 45 DTE, expiry
  day, high/low-IV regimes and calendars. These are configurable starting points, not recommendations.
* **Data honesty.** Every result is labelled `HISTORICAL` (your option-chain CSV) or `SIMULATED` (model prices).
  Short-option margin is reported as unavailable, not guessed.

## Backtesting engine

| Guarantee | How |
|---|---|
| No look-ahead | Signals use data up to each close; tests rewrite future prices and assert past trades are unchanged |
| Explicit fills | `signal_close` (default) or `next_open`; options fill at the next bar's quotes with spread, slippage and statutory charges |
| No invented prices | Missing opens defer fills; missing option quotes skip entries, mark positions stale or retry exits, and are all counted |
| Realistic portfolio mechanics | Weights drift between trades; costs charged on actual turnover, once per fill |
| Options lifecycle | Expiry settlement at intrinsic value, multi-expiry legs, IV / premium filters using past data only, IST session rules for intraday data |

## Strategy comparison & research validation

* **Comparison.** Equity rules, pairs and options strategies on one window and one capital base: total return, CAGR,
  volatility, Sharpe, Sortino, max drawdown, win rate, profit factor, trades, equity and drawdown curves, monthly
  returns and trade distributions. Incompatible assumptions (simulated vs historical data, execution models,
  costs, margin) are listed, not hidden.
* **Validation.** Parameters chosen on training data only, confirmed on a validation period, and reported once on an
  untouched test period. Also: walk-forward, cost and slippage sensitivity, parameter-stability surfaces, look-ahead-free
  regime analysis, a trade bootstrap and Monte Carlo resampling. The risk-neutral pricing check is labelled separately.

## Monte Carlo Simulation Lab

A dedicated page that asks: *what range of outcomes could this strategy's own return history have produced?*

1. Pick an instrument (NIFTY 50 stocks, `^NSEI`, `^NSEBANK`), a strategy from the library (or buy & hold), a
   timeframe and a historical window. The lab runs the regular backtest engine on the bundled **historical** data and
   takes the strategy's net periodic returns. Nothing is synthesised: every simulated return is a real historical one.
2. Choose the resampling method, number of paths (250 to 10,000), horizon (6 months to 10 years), block size and seed.
3. Press **Run simulation**.

| Method | What it does | What it keeps |
|---|---|---|
| **Block bootstrap** (primary) | Stitches paths from blocks of consecutive returns with a random length averaging the block size (stationary bootstrap, the same generator the Backtesting & Research page uses) | Short-run dependence: volatility clustering, losing streaks |
| **Random shuffle bootstrap** | Randomly reorders the individual returns (without replacement) | Only the return distribution. Time-series dependence is removed, so drawdowns usually look milder. Over a horizon equal to the history, every path ends at the same wealth |

Results: an interactive **equity fan chart** (5/25/50/75/95th percentile bands, bold median, starting-capital line,
40 real sample paths at evenly spaced terminal-wealth ranks), histograms of **terminal wealth** (with the share
ending below the starting capital), **maximum drawdown** and **CAGR**, KPI cards (paths, probability of loss, median
and 5th percentile terminal wealth, median CAGR, median and 95th percentile tail max drawdown), and CSV downloads of
per-path results and the percentile summary. The same seed and settings always give the same paths.

> Simulations are hypothetical scenarios based on historical return behavior, not predictions or guaranteed future
> outcomes. Both methods inherit every bias of the history they resample.

## Portfolio & risk analytics

Six allocators (equal weight, inverse vol, min variance, max Sharpe, risk parity, HRP) with shrunk covariance;
volatility targeting; capped fractional Kelly; rebalance-frequency comparison; risk contributions; concentration
(HHI, effective N); sector exposure; drawdown episodes. Risk metrics: CAGR, Sharpe, Sortino, Calmar, drawdown,
historical / Gaussian / Cornish-Fisher VaR and CVaR. These are estimates, not exchange or broker margin requirements.

## Research outputs

Charts generated by QTAP's research pipelines from the bundled market-data snapshot (`reports/figures`). They are
not dashboard screenshots; those will be added after v4.0.0 is deployed.

| Walk-forward vs buy & hold (NIFTY 50) | Portfolio allocation methods |
|---|---|
| ![Walk-forward](reports/figures/walkforward_equity.png) | ![Allocation methods](reports/figures/portfolio_equity.png) |
| **Sector-constrained pairs trading** | **Risk contributions by allocator** |
| ![Pairs](reports/figures/pairs_equity.png) | ![Risk contributions](reports/figures/risk_contributions.png) |

Selected out-of-sample, net-of-cost findings ([full results](docs/RESEARCH_RESULTS.md)):
- **Walk-forward SMA timing on NIFTY 50:** -12.8% max drawdown vs -38.4% for buy & hold, at a similar CAGR (11.0% vs 10.8%).
- **Minimum-variance allocation:** the shallowest drawdown (-26.7%).
- **Max-Sharpe optimisation:** the weakest allocator (Sharpe 0.30), a reminder of estimation error.
- **Walk-forward ML stock selection:** out-of-sample AUC 0.506, a weak signal that the platform reports as weak.
- **Equity-universe caveat:** universe results carry survivorship bias (today's NIFTY 50 members).

## Architecture

```mermaid
flowchart LR
    streamlit["Streamlit dashboard"]
    fastapi["FastAPI REST API"]
    assistant["AI research assistant - allowlisted tools only"]
    services["Service layer - shared and JSON-safe"]
    equity["Equity rule engine - indicators, conditions, state machine"]
    options["Options engine - pricing, 33 templates, backtester"]
    backtest["Backtest engine - signal-close or next-open fills, costs"]
    research["Research - comparison, validation, Monte Carlo, portfolio analytics"]
    library["Strategy library - descriptions and statuses"]
    data["Data layer - NSE daily snapshot, uploads, simulated option chains"]
    streamlit --> services
    fastapi --> services
    assistant --> services
    services --> equity
    services --> options
    services --> research
    services --> library
    equity --> backtest
    options --> backtest
    backtest --> research
    equity --> data
    options --> data
```

Design principles: **the application calculates, the model explains** · signal timing ≠ fill timing ·
statuses are derived from the code, not declared · no silent data substitution · data-source labels travel with
every result. Details: [ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tech stack

| Layer | Tools |
|---|---|
| Quant & data | Python 3.11, pandas, NumPy, SciPy, statsmodels, scikit-learn, yfinance |
| Interfaces | Streamlit, Plotly, FastAPI, Uvicorn, Pydantic |
| Persistence | SQLAlchemy (SQLite by default, PostgreSQL via `DATABASE_URL`) |
| AI (optional) | OpenAI or Groq tool calling (OpenAI SDK), FAISS retrieval |
| Quality | pytest (unit, integration, API, Streamlit AppTest), GitHub Actions CI |

## Quick start

```bash
git clone https://github.com/koushiksoppa/ai-trading-analytics-platform.git
cd ai-trading-analytics-platform
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt && pip install -e . --no-deps
cp .env.example .env                                 # optional: LLM provider key, DATABASE_URL, API_TOKEN
```

```bash
streamlit run src/qtap/dashboard/app.py    # dashboard  → http://localhost:8501
uvicorn qtap.api.main:app --port 8000      # REST API   → http://localhost:8000/docs
python -m qtap research ^NSEBANK           # deterministic research report (no API key needed)
```

No paid data subscription is needed: a validated daily snapshot ships with the repository. Configuration options
(environment variables, contract specifications, cost model) are in [CONFIGURATION.md](docs/CONFIGURATION.md).

## Testing

```bash
pytest          # 572 tests, fully offline: no network, no API key
pip check
```

The suite covers pricing and Greeks against finite differences, exact payoffs vs brute force, no-look-ahead
tampering tests for every strategy family, execution timing, data validation, API endpoints, and every
dashboard page via Streamlit AppTest. It runs in CI on every push and pull request. See [TESTING.md](docs/TESTING.md).

## Data & model limitations

| Limitation | Impact |
|---|---|
| **No historical NSE option-chain data bundled** | Options backtests on bundled data are **SIMULATED** (Black-Scholes, flat volatility, no skew). They are not evidence of historical profitability. Upload real chain data for genuine results |
| **Intraday data not bundled** | 0DTE / 9:20 AM templates and VWAP need timestamped intraday data; they are refused on daily data, not approximated |
| **Underlying-leg strategies** | Covered call, protective put, collar and wheel are payoff-only; backtests need futures/ETF history |
| **Short-option margin** | Not modelled (needs NSE SPAN + exposure); reported as unavailable |
| **Unverified specifications** | Lot sizes, expiry rules and charge rates are editable defaults to check against NSE circulars |
| **Survivorship bias** | The equity universe is today's NIFTY 50 membership |
| **Daily bars** | Stops are evaluated on closes; gaps can exceed stop distances |

## Documentation

| Topic | Document |
|---|---|
| Installation · configuration | [INSTALL.md](docs/INSTALL.md) · [CONFIGURATION.md](docs/CONFIGURATION.md) |
| Architecture · AI layer | [ARCHITECTURE.md](docs/ARCHITECTURE.md) · [AI_LAYER.md](docs/AI_LAYER.md) |
| Strategy reference (all 45) | [STRATEGIES.md](docs/STRATEGIES.md) |
| Backtesting assumptions · options modelling | [BACKTESTING.md](docs/BACKTESTING.md) · [OPTIONS_MODELLING.md](docs/OPTIONS_MODELLING.md) |
| Data sources · research results | [DATA.md](docs/DATA.md) · [RESEARCH_RESULTS.md](docs/RESEARCH_RESULTS.md) |
| Testing · release notes · build log | [TESTING.md](docs/TESTING.md) · [RELEASE_NOTES.md](RELEASE_NOTES.md) · [PROGRESS.md](docs/PROGRESS.md) |

---

<div align="center">

Built by **[Koushik Soppa](https://github.com/koushiksoppa)** · Quantitative research · Data analytics · Trading systems

MIT licensed · Research and education only, not investment advice

</div>
