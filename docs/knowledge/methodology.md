# Backtesting methodology and assumptions

## Execution timing (look-ahead bias)

Signals are computed with data up to and including the close of day t. Positions are held
from day t+1. A strategy therefore never earns the return of the bar that generated its
signal. A unit test proves that a same-day signal earns large fake profits without the lag
and nothing with it.

## Transaction costs and slippage

Costs are charged on turnover: each unit of traded notional costs 3 bps commission plus
5 bps slippage (8 bps in total) by default. Both can be changed per backtest. The model is
linear. It has no market impact, no borrow cost for shorts and no bid-ask dynamics.

## Position sizing

* **full**: the strategy signal (between -1 and 1) is the portfolio weight.
* **fixed_fraction**: signal multiplied by a fixed fraction. The rest stays in cash.
* **vol_target**: signal multiplied by target volatility / realised 21-day volatility,
  capped at a maximum leverage. Realised volatility uses returns up to the signal bar.

## Strategies

* **ma_crossover**, the **SMA crossover** (trend following, state-based): long while the fast
  *simple* moving average is above the slow one, including from the first bar where both exist.
* **ma_cross**, the configurable **MA crossover**: fast and slow averages are each SMA or EMA with
  any positive integer periods (fast < slow). BUY when the fast MA crosses above the slow MA,
  SELL when it crosses below. A cross compares the current bar with the previous bar, and the
  position is flat until the first cross. With long-only, SELL exits to cash; otherwise it
  reverses to short.
* **price_ma**, the single **price vs moving average** rule: long while the price closes above its
  SMA or EMA, out (or short) at or below it.
* **tsmom** (time-series momentum): sign of the past `lookback` return, sized to a 15%
  volatility target.
* **rsi_reversion** (mean reversion): buy when RSI falls below 30, exit when RSI reverts
  to 50.
* **bollinger_reversion** (mean reversion): buy below the lower Bollinger Band, exit at the
  middle band.

Entry and exit rules are stateful and evaluated bar by bar on information available at each
close.

## Out-of-sample validation

In-sample optimisation overstates performance. The platform offers two remedies:

* **Train/test split** (`validate_strategy_oos`): every parameter combination is scored on
  the training window only. The chosen combination is then reported on the untouched test
  window. `test_rank` shows how the chosen parameters ranked among all candidates on the
  test window. A large gap between the training score and the test score signals overfitting.
* **Walk-forward** (`python -m qtap walkforward`): parameters are re-selected every 6 months
  on the trailing 3 years, and only the next 6 months are recorded.

## Survivorship bias

The bundled universe is the *current* NIFTY 50 membership. Companies that were removed from
the index or delisted are missing. This inflates long-only and equal-weight results compared
with what an investor could have achieved at the time. Single-stock backtests describe one
surviving company and should not be generalised.

## Data

The bundled data is a daily snapshot from Yahoo Finance (January 2015 to December 2026),
adjusted for splits and dividends. It is not institutional-grade data. Uploaded datasets are
validated (dates, positive prices, High >= Low, duplicates) and large one-day jumps over 40%
are flagged as possible unadjusted splits.

## Comparing strategies

Strategies are compared over a common window that starts when the slowest strategy goes
live. Buy & hold of the same instrument is always included as the baseline. A strategy that
does not beat buy & hold on a risk-adjusted basis after costs adds no value over holding the
asset.
