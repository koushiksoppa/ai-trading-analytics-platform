# Financial metrics glossary

Definitions used by the platform. All returns are simple daily returns unless stated,
annualised with 252 trading days. The risk-free rate is 6.5% a year (approximate Indian
1-year T-bill yield).

## CAGR (compound annual growth rate)

The constant annual return that compounds the starting value into the ending value:
`(product of (1 + r_t)) ^ (252 / n) - 1`. CAGR ignores the path. Two strategies with the
same CAGR can have very different drawdowns.

## Volatility

The annualised standard deviation of daily returns: `std(r) * sqrt(252)`. Rolling volatility
uses a trailing window (21 days by default) to show how risk changes over time. A 21-day
volatility well above the 1-year volatility signals an elevated-volatility regime.

## Log returns

`ln(P_t / P_{t-1})`. They add up over time, which makes them convenient for statistical
tests and for aggregating across horizons. Over short horizons they are approximately equal
to simple returns.

## Sharpe ratio

Annualised mean excess return divided by its standard deviation:
`sqrt(252) * mean(r - rf/252) / std(r - rf/252)`. It measures return per unit of total
risk. With a 6.5% risk-free rate, an asset that returns less than 6.5% a year has a negative
Sharpe ratio even if its return is positive. A Sharpe estimated on a few years of daily data
carries a large standard error, roughly `sqrt((1 + SR^2/2) / years)`.

## Sortino ratio

Like the Sharpe ratio, but the denominator is downside deviation (only negative excess
returns count). It does not penalise upside volatility.

## Maximum drawdown

The largest peak-to-trough fall of the equity curve, as a negative fraction. It represents
the worst loss an investor would have sat through. Max drawdown depends on the path and the
sample. A longer history usually shows a deeper drawdown.

## Calmar ratio

CAGR divided by the absolute maximum drawdown.

## Value at Risk (VaR)

The one-day loss that is exceeded only with probability `1 - level`. The platform reports
VaR as a positive loss fraction. Three methods are available:

* **Historical**: empirical quantile of past returns. Makes no distributional assumption.
* **Gaussian**: assumes normal returns. With fat-tailed returns it tends to understate losses at
  extreme levels (for example 99%). At 95% it can be higher than historical VaR, because fat-tailed
  distributions also have more very small moves.
* **Cornish-Fisher**: adjusts the normal quantile for skew and excess kurtosis.

VaR says nothing about how large losses are *beyond* the threshold.

## CVaR (expected shortfall)

The average loss on days worse than the historical VaR. It captures tail severity, which
VaR ignores.

## Beta and alpha

Beta is the sensitivity of asset returns to benchmark (NIFTY 50) returns, estimated from
`r_i = alpha + beta * r_m + e`. Beta 1.2 means the asset moves about 1.2% for a 1% market
move, on average. Alpha is the intercept, the average return not explained by market
exposure. An alpha that is not statistically significant should not be read as skill.

## Information ratio

Annualised mean active return (asset minus benchmark) divided by tracking error.

## Turnover and cost drag

Turnover is the sum of absolute weight changes. Annualised turnover of 10 means the
portfolio trades ten times its capital per year. Cost drag is turnover multiplied by the
per-unit cost (3 bps commission + 5 bps slippage by default). High-turnover strategies can
look profitable gross and lose money net.

## Trade statistics

Win rate is the share of trades with a positive return. Profit factor is gross profits
divided by gross losses. A high win rate with a low profit factor means many small wins and
a few large losses.

## Risk contribution and diversification ratio

The risk contribution of an asset is the fraction of portfolio variance it is responsible
for: `w_i * (Cov w)_i / (w' Cov w)`. The diversification ratio is the weighted average
asset volatility divided by portfolio volatility. Values well above 1 mean correlations are
reducing risk.
