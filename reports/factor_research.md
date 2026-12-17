# Cross-Sectional Factor Research - NIFTY 50 universe

Universe: 32 large-cap NSE stocks, 2015-01-02 to 2026-12-15. IC = daily Spearman rank correlation between the factor and the next 5-day return. Quantile spread uses next-day returns, gross of costs.


## Factor scorecard

|  | Mean IC | IC Std | ICIR (ann.) | t-stat | % IC > 0 | Obs | Q5-Q1 ann. (gross) | Top-quintile turnover/day |
|---|---|---|---|---|---|---|---|---|
| rsi_reversion | 0.029 | 0.244 | 0.855 | 2.913 | 53.68% | 2923.000 | 0.160 | 0.213 |
| short_term_reversal | 0.029 | 0.236 | 0.866 | 2.952 | 54.71% | 2932.000 | 0.169 | 0.363 |
| amihud_illiquidity | 0.013 | 0.208 | 0.453 | 1.536 | 52.50% | 2895.000 | 0.078 | 0.050 |
| momentum_12_1 | 0.010 | 0.255 | 0.268 | 0.874 | 51.96% | 2685.000 | -0.007 | 0.057 |
| volume_shock | 0.003 | 0.198 | 0.113 | 0.383 | 51.55% | 2875.000 | 0.014 | 0.396 |
| momentum_6_1 | -0.005 | 0.248 | -0.136 | -0.453 | 49.13% | 2811.000 | -0.042 | 0.087 |
| low_volatility | -0.007 | 0.235 | -0.202 | -0.683 | 49.58% | 2874.000 | -0.091 | 0.056 |
| distance_to_52w_high | -0.019 | 0.256 | -0.534 | -1.744 | 47.65% | 2686.000 | -0.099 | 0.168 |

![factor IC](figures/factor_ic.png)


## Composite factor

Factors selected on the first half of the sample (up to 2020-12-31): `momentum_12_1, momentum_6_1, short_term_reversal, rsi_reversion, amihud_illiquidity`. All performance below is for the second half only, weekly rebalance, 8 bps per unit turnover. The smoothed variant applies a 5-day half-life EWMA to the composite score to cut turnover.

| Horizon (days) | Mean IC | IC Std | ICIR (ann.) | t-stat | % IC > 0 | Obs |
|---|---|---|---|---|---|---|
| 1 | 0.022 | 0.233 | 1.514 | 5.169 | 53.24% | 2936.000 |
| 5 | 0.025 | 0.239 | 0.758 | 2.585 | 53.96% | 2932.000 |
| 10 | 0.025 | 0.247 | 0.503 | 1.715 | 53.95% | 2927.000 |
| 21 | 0.034 | 0.240 | 0.496 | 1.686 | 55.66% | 2916.000 |
| 63 | 0.060 | 0.235 | 0.512 | 1.729 | 62.18% | 2874.000 |

![](figures/composite_rolling_ic.png)

![](figures/composite_quantiles.png)


## Out-of-sample strategy performance (net of costs)

|  | L/S rsi_reversion | Long-only rsi_reversion | L/S composite | Long-only composite | L/S composite (smoothed) | Long-only composite (smoothed) | NIFTY 50 |
|---|---|---|---|---|---|---|---|
| CAGR | 3.22% | 19.20% | 1.01% | 16.02% | 3.60% | 14.94% | 11.14% |
| Volatility | 8.24% | 15.81% | 8.04% | 16.64% | 7.66% | 16.42% | 14.17% |
| Sharpe | -0.364 | 0.779 | -0.644 | 0.586 | -0.348 | 0.534 | 0.358 |
| Sortino | -0.506 | 1.121 | -0.859 | 0.824 | -0.472 | 0.747 | 0.503 |
| Max Drawdown | -9.98% | -16.83% | -17.15% | -23.95% | -14.48% | -26.11% | -17.23% |
| Calmar | 0.322 | 1.141 | 0.059 | 0.669 | 0.249 | 0.572 | 0.647 |
| VaR 95% (1d) | 0.79% | 1.45% | 0.84% | 1.55% | 0.76% | 1.68% | 1.40% |
| CVaR 95% (1d) | 1.16% | 2.26% | 1.18% | 2.41% | 1.11% | 2.42% | 2.02% |
| Skew | 0.132 | -0.214 | -0.277 | -0.430 | -0.254 | -0.457 | -0.273 |
| Excess Kurtosis | 5.600 | 2.492 | 1.447 | 3.025 | 1.544 | 3.192 | 3.539 |
| Hit Rate | 51.67% | 53.43% | 50.78% | 53.23% | 51.87% | 54.52% | 53.16% |
| Beta | 0.020 | 0.881 | 0.020 | 0.917 | 0.008 | 0.906 | 1.000 |
| Info Ratio | -0.500 | 0.737 | -0.638 | 0.447 | -0.483 | 0.359 | - |
| Ann. Turnover | 4874.91% | 4683.16% | 4932.27% | 4555.37% | 2353.52% | 2095.33% | - |

![](figures/factor_equity.png)
