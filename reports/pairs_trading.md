# Statistical Arbitrage - Cointegrated Pairs

Pair trade mechanics: rolling 120d hedge ratio on log prices, 60d spread z-score, enter at |z| > 2, exit at |z| < 0.5, stop-loss at |z| > 4, 1x gross per pair, 8 bps per unit turnover. Everything shown is out of sample (2021-01-01 onwards).


## Experiment 1 - naive data-mined pairs

All 465 pairs from 2015-01-02 to 2020-12-31 screened on level correlation > 0.8, Engle-Granger p < 0.05, half-life < 60 days; top 5 by p-value traded from 2021.

|  | p_value | hedge_ratio | half_life | return_corr |
|---|---|---|---|---|
| ('ULTRACEMCO.NS', 'POWERGRID.NS') | 0.000 | 0.827 | 20.184 | 0.266 |
| ('ITC.NS', 'NTPC.NS') | 0.001 | 0.967 | 23.520 | 0.256 |
| ('ULTRACEMCO.NS', 'BAJAJ-AUTO.NS') | 0.001 | 0.993 | 21.053 | 0.394 |
| ('KOTAKBANK.NS', 'TITAN.NS') | 0.005 | 0.617 | 25.756 | 0.291 |
| ('ULTRACEMCO.NS', 'JSWSTEEL.NS') | 0.012 | 0.306 | 34.301 | 0.475 |

The selected pairs have low *return* correlation and no economic link: with hundreds of tests at 5% significance, many 'cointegrated' pairs are false discoveries.


## Experiment 2 - sector-constrained, re-formed every year

Only same-sector pairs with daily-return correlation > 0.4 are tested; pairs are re-selected each January on the trailing 3 years and traded for that year only. The hedge ratio is frozen at the formation-period estimate (the relationship the cointegration test actually validated) instead of a noisy rolling estimate, and positions are closed when the spread fully reverts (z = 0).

|  | p_value | hedge_ratio | half_life | return_corr |
|---|---|---|---|---|
| (2021, 'TCS.NS', 'INFY.NS') | 0.003 | 0.766 | 18.979 | 0.583 |
| (2021, 'HINDUNILVR.NS', 'NESTLEIND.NS') | 0.003 | 0.599 | 10.991 | 0.578 |
| (2021, 'HDFCBANK.NS', 'KOTAKBANK.NS') | 0.007 | 0.723 | 16.571 | 0.661 |
| (2021, 'TATASTEEL.NS', 'JSWSTEEL.NS') | 0.021 | 0.968 | 32.358 | 0.721 |
| (2021, 'INFY.NS', 'HCLTECH.NS') | 0.025 | 1.050 | 22.206 | 0.587 |
| (2022, 'TCS.NS', 'INFY.NS') | 0.000 | 0.660 | 15.446 | 0.600 |
| (2022, 'TCS.NS', 'HCLTECH.NS') | 0.005 | 0.718 | 11.674 | 0.603 |
| (2022, 'HDFCBANK.NS', 'KOTAKBANK.NS') | 0.011 | 0.980 | 19.940 | 0.691 |
| (2022, 'HINDUNILVR.NS', 'NESTLEIND.NS') | 0.012 | 0.643 | 18.921 | 0.616 |
| (2022, 'MARUTI.NS', 'M&M.NS') | 0.014 | 0.398 | 18.229 | 0.551 |
| (2023, 'ICICIBANK.NS', 'SBIN.NS') | 0.001 | 0.774 | 12.006 | 0.722 |
| (2023, 'MARUTI.NS', 'M&M.NS') | 0.001 | 0.422 | 13.566 | 0.544 |
| (2023, 'TCS.NS', 'HCLTECH.NS') | 0.001 | 0.757 | 10.324 | 0.651 |
| (2023, 'TCS.NS', 'INFY.NS') | 0.001 | 0.661 | 13.692 | 0.720 |
| (2023, 'INFY.NS', 'HCLTECH.NS') | 0.015 | 1.128 | 16.826 | 0.703 |
| (2024, 'ICICIBANK.NS', 'SBIN.NS') | 0.003 | 0.877 | 15.937 | 0.625 |
| (2024, 'MARUTI.NS', 'M&M.NS') | 0.008 | 0.471 | 17.881 | 0.480 |
| (2024, 'TCS.NS', 'TECHM.NS') | 0.009 | 0.367 | 19.157 | 0.595 |
| (2024, 'POWERGRID.NS', 'NTPC.NS') | 0.020 | 0.702 | 21.146 | 0.537 |
| (2024, 'TCS.NS', 'HCLTECH.NS') | 0.023 | 0.461 | 18.199 | 0.655 |
| (2025, 'TCS.NS', 'TECHM.NS') | 0.037 | 0.593 | 27.626 | 0.627 |
| (2026, 'DRREDDY.NS', 'CIPLA.NS') | 0.006 | 0.659 | 20.283 | 0.434 |


## Out-of-sample comparison

|  | Naive static pairs | Sector-constrained rolling pairs | NIFTY 50 |
|---|---|---|---|
| CAGR | -7.18% | 3.16% | 11.15% |
| Volatility | 6.97% | 6.23% | 14.17% |
| Sharpe | -1.966 | -0.514 | 0.358 |
| Sortino | -2.477 | -0.721 | 0.503 |
| Max Drawdown | -39.38% | -8.81% | -17.23% |
| Calmar | -0.182 | 0.358 | 0.647 |
| VaR 95% (1d) | 0.72% | 0.59% | 1.40% |
| CVaR 95% (1d) | 1.08% | 0.93% | 2.02% |
| Skew | -0.392 | -0.037 | -0.273 |
| Excess Kurtosis | 6.231 | 10.403 | 3.535 |
| Hit Rate | 46.53% | 44.22% | 53.20% |
| Beta | -0.158 | -0.035 | 1.000 |
| Info Ratio | -1.062 | -0.520 | - |

| Year | Naive static pairs | Sector-constrained rolling pairs | NIFTY 50 |
|---|---|---|---|
| 2021 | -0.121 | 0.054 | 0.241 |
| 2022 | 0.076 | 0.062 | 0.043 |
| 2023 | -0.099 | 0.018 | 0.200 |
| 2024 | -0.155 | 0.030 | 0.088 |
| 2025 | -0.007 | 0.026 | 0.105 |
| 2026 | -0.094 | -0.005 | -0.009 |

![](figures/pairs_equity.png)

Example spread from the latest formation: DRREDDY.NS / CIPLA.NS

![](figures/pair_example.png)
