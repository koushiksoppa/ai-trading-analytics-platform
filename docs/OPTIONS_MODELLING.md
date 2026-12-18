# Options modelling and limitations

## Pricing

* Black-Scholes-Merton, European, with dividend yield `q`. With `q = r` and S = futures price
  it becomes Black-76.
* Time: ACT/365 to the 15:30 IST expiry. A daily bar dated on the expiry day has T = 0.
* Greeks: delta, gamma, theta (per year and per calendar day), vega and rho (also per 1%).
  They are verified against finite differences.
* Implied volatility: Brent's method between 0.01% and 500%. Prices outside the no-arbitrage
  bounds are rejected with a reason.
* **Why only an approximation for NIFTY/BANKNIFTY:** one volatility cannot price the skew, event
  premia (budget, RBI policy, elections) or the jump risk of weekly expiries.

## Strategy analysis

* **Single-expiry option structures** (26 templates): payoffs are piecewise linear, so max profit,
  max loss and breakevens are computed **exactly** from the kinks and the slope beyond the
  highest strike. This is checked against a brute-force grid in tests.
* **Calendars, diagonal, double calendar:** the back leg is still alive at the front expiry, so
  its value is a Black-Scholes model value. Max profit/loss and breakevens are **model
  estimates** over spot +/-25% and are labelled as such. Back-month implied volatility changes
  move the real outcome.
* **Covered call, protective put, collar, wheel phase 2:** NIFTY and BANKNIFTY options are
  cash-settled, and the index cannot be held or delivered. The underlying leg is modelled at the
  index level, as a proxy for an index future (margin, rollover, basis) or an index ETF (cash,
  tracking error). Payoff and Greeks are available; backtesting needs futures/ETF data.
* **Cash-secured put and wheel phase 1:** a short put backed by cash of strike x lot size. There
  is no share assignment; in-the-money puts settle in cash.
* **Short box:** a fixed payoff, so it is effectively borrowing at the box's implied rate after
  four legs of costs.

## Margin

Only long-only option structures have a known capital need (the premium paid). Any short option
leg needs NSE SPAN + exposure margin, which is **not modelled**. Every analysis reports margin
as unavailable and says why.

## Contract specifications and charges

Lot sizes, expiry weekdays, weekly availability, holidays and charge rates are configurable and
date-aware, but **unverified**. Check them against NSE circulars and your broker before relying
on rupee figures. With historical CSV data, the expiries in the file take precedence over the
configured calendar.

## Data labels

Results carry `data_source`:
* `HISTORICAL`: from your uploaded option-chain file.
* `SIMULATED`: Black-Scholes prices from the historical index. These are not NSE quotes and are
  never evidence of historical profitability.
