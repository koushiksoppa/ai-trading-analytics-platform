# Quant Trading & Market Analytics Platform

A Python research platform for systematic equity strategies on the NSE (NIFTY 50 universe).
It covers single-stock technical and risk analytics, **cross-sectional factor research**,
**statistical arbitrage (cointegrated pairs)**, **portfolio construction and risk allocation**,
**walk-forward machine-learning stock selection**, and a **cost-aware backtester** that all
strategies share.

The emphasis is on *research hygiene*: every result is out of sample, net of transaction costs,
and free of look-ahead bias by construction. Negative findings are reported as clearly as
positive ones.

> **v2.0** rebuilds the v1 indicator scripts into a tested research package. The original v1
> charts are kept in [`docs/v1-screenshots`](docs/v1-screenshots).

---

## Contents

| Module | What it does | Report |
|---|---|---|
| `indicators` | SMA, EMA, Wilder RSI, MACD, Bollinger Bands, ATR - vectorised over a single series or a whole universe | - |
| `analytics.risk` | CAGR, volatility, Sharpe, Sortino, Calmar, max drawdown, historical / Gaussian / Cornish-Fisher VaR, CVaR, beta, information ratio | - |
| `backtest` | Vectorised portfolio backtester (execution lag, weight drift, turnover-based costs, cash yield) and walk-forward optimiser | [walk_forward.md](reports/walk_forward.md) |
| `research.factors` | 8 price/volume alpha factors + IC, rank-IC, IC decay, quintile spreads, turnover | [factor_research.md](reports/factor_research.md) |
| `research.pairs` | Engle-Granger cointegration screen, OU half-life, rolling / static hedge ratios, z-score spread trading | [pairs_trading.md](reports/pairs_trading.md) |
| `portfolio` | Sample / Ledoit-Wolf / EWMA covariance; equal weight, inverse vol, min variance, max Sharpe, risk parity (ERC), Hierarchical Risk Parity | [portfolio_construction.md](reports/portfolio_construction.md) |
| `ml` | 22 features, gradient-boosted classifier, expanding-window walk-forward with purging and embargo, permutation importance | [ml_signals.md](reports/ml_signals.md) |

## Data

`data/raw/nse_{open,high,low,close,volume}.csv` hold a daily snapshot (Jan 2015 - Dec 2026) of
32 NIFTY 50 constituents plus the NIFTY 50 index from Yahoo Finance (split/dividend adjusted),
so every result can be reproduced offline. Refresh with `python -m qtap download`.

## Quick start

Tested on **Python 3.11** (CI runs on every push).

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt      # exact, tested dependency versions
pip install -e . --no-deps                # makes `python -m qtap` importable
```

`requirements.txt` / `pyproject.toml` hold the minimum versions if you prefer to resolve
dependencies yourself (`pip install -e .`). The `pip install -e .` step is required either way:
without it, run commands with `PYTHONPATH=src`.

```bash
python -m qtap analyze RELIANCE.NS          # technical + risk snapshot from the data snapshot
python -m qtap analyze RELIANCE.NS --live   # same, freshly downloaded -> reports/live/ (not committed)
python -m qtap factors                      # factor research
python -m qtap pairs                        # statistical arbitrage
python -m qtap portfolio                    # allocation methods
python -m qtap ml                           # walk-forward ML
python -m qtap walkforward ^NSEI            # timing strategies, walk-forward
python -m qtap all                          # everything -> reports/*.md
pytest                                      # 21 unit tests
```

All committed reports regenerate identically from the committed data snapshot.
`python -m qtap download` refreshes the snapshot from Yahoo Finance, which changes every result.

---

## Key results (out of sample, net of costs)

### 1. Portfolio construction - monthly rebalance, 252-day window, Ledoit-Wolf covariance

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

### 2. Statistical arbitrage - pairs trading (2021-2026)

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

### 3. Cross-sectional factors (IC on next 5-day returns, 2015-2026)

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

### 4. Walk-forward ML stock selection

Gradient-boosted trees predict whether each stock beats the cross-sectional median over the
next 5 days. The model is re-fit every year on an expanding window, and the training labels that
overlap each test block are purged, with a 5-day embargo.

* Pooled out-of-sample **AUC 0.506**, IC 0.011 (t = 1.2). The signal is real but very weak, and
  transaction costs consume it in a long/short form.
* This is the expected outcome for daily-bar price features on liquid large caps. The value of
  the module is the leakage-free evaluation framework, which is reusable for richer
  features (fundamentals, order flow, alternative data).

### 5. Walk-forward timing on NIFTY 50

| | MA crossover (walk-forward) | MA crossover (in-sample best) | Buy & hold |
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

## Project structure

```
src/qtap/
├── data/loader.py           # CSV panel snapshot + Yahoo Finance download
├── indicators/technical.py  # SMA, EMA, RSI, MACD, Bollinger, ATR
├── analytics/               # risk metrics, trend classification
├── backtest/                # engine, single-asset strategies, walk-forward
├── research/                # factors, factor evaluation, pairs trading
├── portfolio/optimizers.py  # covariance estimators + 6 allocators
├── ml/                      # features, purged walk-forward model
├── reporting/               # charts + markdown reports
├── pipelines.py             # end-to-end studies
└── __main__.py              # CLI
tests/test_core.py           # indicators, risk, engine, optimisers, pairs, factors
reports/                     # generated markdown reports and figures
```

## Limitations

* **Survivorship bias.** The universe is the current NIFTY 50 membership, so stocks that were
  dropped from the index are missing. This inflates long-only and equal-weight results versus
  the index. A point-in-time constituent list would fix it.
* Daily bars only. Costs are a linear bps model with no market-impact or borrow costs for the
  short leg (Indian single-stock shorting is in practice done via futures).
* Yahoo Finance data is not institutional-grade (corporate-action adjustments, occasional gaps).

## Roadmap

* Point-in-time index membership and sector-neutral factor portfolios
* Intraday data and an event-driven execution simulator
  (see [futures-derivatives-strategy-backtesting](https://github.com/koushiksoppa/futures-derivatives-strategy-backtesting))
* Fundamental and sentiment features for the ML pipeline

---

## Author

**Koushik Soppa**
Aspiring Quantitative Researcher | Data Analyst | Trading Systems
GitHub: https://github.com/koushiksoppa

## License

MIT - see [LICENSE](LICENSE).
