# Backtesting assumptions

## Equity and technical strategies

**Signal vs fill.** Every rule is evaluated at the **close of bar t** using data up to and
including bar t. The execution model then decides the fill:

| Model | Fill | Returns earned |
|---|---|---|
| `signal_close` (default, unchanged since v2) | Close of the signal bar (market-on-close assumption) | From bar t+1 onward |
| `next_open` | Open of bar t+1 | The old position keeps the overnight move (close t to open t+1); the new position earns open to close |

With `next_open`, a missing open defers the fill to the next bar with a real open, and the
deferral is counted. A price is never invented.

**Crossovers are events.** A cross compares bar t with bar t-1 and needs both series on both
bars. State conditions (above/below) are filters. Entries need at least one event unless
state-based entry is explicitly enabled.

**Stops and targets** (percent or ATR multiple) are checked on the bar's **close**, relative to
the signal bar's close. Intrabar touches are not assumed, so a gap can lose more than the stop
distance.

**Costs.** Commission + slippage in bps of traded notional, charged once per fill, on actual
turnover (weights drift between trades).

**Sizing.** Fixed % of capital, or a volatility target (target / realised vol up to bar t, capped).

**Timeframes.** Weekly and monthly bars use only the days inside each period and are labelled at
period end. Metrics are annualised with 52 or 12 bars per year. One-bar VaR is labelled (1w)/(1m).

## Options

* Decisions at bar t (signal, filters, contract selection on spot and listed strikes at t,
  stop/target/time checks on marks at t) are filled at bar t+1 quotes.
* Fills: buys at the ask and sells at the bid when the data has them. Otherwise an assumed
  spread plus slippage ticks, rounded to the 0.05 tick against the trader.
* Charges: brokerage, STT (sell side and in-the-money settlement), exchange charges, SEBI fee,
  stamp duty and GST. These are configurable and unverified.
* Settlement: intrinsic value on the underlying at expiry (the expiry-date close for daily data,
  the 15:30 IST price for intraday data). A missing price is estimated from the last earlier
  one and flagged.
* Multi-expiry: front legs settle; back legs are closed at their quote. A missing quote uses the
  last mark, flagged `back_leg_estimated`.
* Missing data: entries are skipped (logged), marks go stale (counted), exits are retried.
  Nothing is filled at a price that was not observed.
* Filters: minimum premium, ATM IV range, and IV rank against **past** decisions only.
* Intraday templates: entry/exit times within 09:15-15:30 IST, at most one entry per session.
  These are refused on daily data.
* Margin for short options is **not modelled**; the capital check covers premium debits only.

## Comparison and validation

* Comparisons run on a common window with one capital base, and list every difference in data
  source, timeframe, execution model, costs, instrument, window and margin treatment.
* Validation: parameters are ranked on the training period, the validation period chooses among
  the top candidates, and the test period is reported once and never used for choices.
  Walk-forward re-selects on rolling windows.
* Monte Carlo and the trade bootstrap resample **historical** outcomes (real-world measure). The
  risk-neutral simulation prices options and is not a forecast.

## Monte Carlo Simulation Lab

### Fixed-endpoint shuffle analysis

A separate mode of the lab (`research.montecarlo.fixed_endpoint_analysis`, `services.monte_carlo_fixed_endpoint`)
that runs the existing `shuffle` generator with the horizon fixed to the complete history: every path is a
permutation of the historical returns, uses each return exactly once, starts at the initial capital and ends at
the same wealth (the product of 1 + r does not depend on order). Only the route differs, so the mode reports path
risk, never a terminal probability of loss.

* Max drawdown = min over t of W_t / max(W_0..W_t) - 1, with W_0 = 1 (the start is the first peak).
* "Max drawdown deeper than h" = max drawdown < -h (strict); default thresholds 5, 10, 15 and 20%.
* "Falls below initial capital" = W_t < 1 for some t >= 1. Under water = W_t strictly below the running peak;
  the longest run (bars) and the share of bars under water are reported.
* Probabilities are permutation-ordering probabilities, labelled as such on the page: the share of simulated orderings with the event: each uniformly random permutation is equally
  likely, so these estimate the share of all orderings, not the likelihood of any single path. Each comes with a
  binomial standard error sqrt(p(1-p)/n) and a 95% Wilson interval for the Monte Carlo sampling error.
* The historical order is evaluated the same way; the share of orderings at least as deep as history's drawdown
  is shown. Representative paths are picked at evenly spaced max-drawdown ranks.
* Same path, cell and shuffle-work limits as `shuffle`; the same seed gives the same orderings.

### Forward simulation

* **Input returns.** Net periodic returns of one backtest (strategy rules, sizing, costs and execution model as in
  the Equity Strategy Lab), or the instrument's close-to-close returns for buy & hold. Leading flat bars before the
  first non-zero return (indicator warm-up) are dropped; later flat periods are kept, since they are part of the
  strategy. At least 30 returns are required.
* **Block bootstrap.** `research.validation.block_bootstrap_paths`: stationary bootstrap, block start uniform over
  the history, block length geometric with the chosen mean, wrapping at the end. `monte_carlo_returns` (Backtesting
  & Research) uses the same generator, so both pages agree for the same seed. Needs at least 2 x block returns.
* **Random shuffle.** `research.montecarlo.shuffle_paths`: each path is a random permutation of the history
  (no replacement), truncated to the horizon; longer horizons concatenate independent permutations. It removes
  serial dependence, so it is not equivalent to the block bootstrap.
* **Conventions.** Wealth = product of (1 + r); CAGR = wealth^(periods/horizon) - 1; probability of loss = share of
  paths ending below the start; drawdown = equity / running peak - 1, with the **starting capital as the first
  peak**, so a loss from the first bar counts. (`monte_carlo_returns` and the engine's `max_drawdown` start the
  running peak after bar 1 and are unchanged; the lab can therefore report slightly deeper drawdowns for paths that
  begin with losses.) The "tail" max drawdown is the 5th percentile of the (negative) drawdowns, i.e. the 95th
  percentile of their size.
* **Limits.** Up to 10,000 paths and 10 million path-steps per run (about 80 MB per array; peak memory for the
  largest run is about 400 MB, measured). The shuffle works through the history in chunks of about 1 million
  values, so its scratch memory does not scale with the number of paths. For histories of up to 1 million
  observations the chunk buffer is about 8 MB (measured peak about 17-24 MB including NumPy's temporary copy); longer
  histories need at least one full history row of 8 bytes per observation (measured peak about three rows). The
  output array still scales with paths x horizon. Because each path shuffles the whole history, the shuffle is also limited to 200
  million shuffled values per run (for example 2,000 paths on a 100,000-bar history). Every input is part of the cache key, so a different configuration never reuses a result.

## Biases that remain

* Survivorship bias in the equity universe (today's NIFTY 50).
* Daily bars cannot represent intrabar paths.
* Selecting the best of many configurations on one history overstates future performance.
