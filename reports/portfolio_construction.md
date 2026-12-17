# Portfolio Construction & Risk Allocation

Long-only allocation across 32 NIFTY 50 stocks, monthly rebalance, trailing 252-day window, Ledoit-Wolf shrunk covariance, 20% single-name cap for optimiser-based methods, 8 bps per unit turnover.


## Performance comparison

|  | equal_weight | inverse_vol | min_variance | max_sharpe | risk_parity | hrp | NIFTY 50 |
|---|---|---|---|---|---|---|---|
| CAGR | 17.98% | 17.48% | 15.21% | 10.52% | 17.24% | 17.03% | 11.67% |
| Volatility | 15.14% | 14.69% | 13.21% | 15.90% | 14.28% | 13.97% | 16.15% |
| Sharpe | 0.739 | 0.728 | 0.646 | 0.300 | 0.731 | 0.731 | 0.362 |
| Sortino | 1.027 | 1.014 | 0.923 | 0.419 | 1.019 | 1.026 | 0.496 |
| Max Drawdown | -34.39% | -33.34% | -26.71% | -34.26% | -31.80% | -30.20% | -38.44% |
| Calmar | 0.523 | 0.524 | 0.569 | 0.307 | 0.542 | 0.564 | 0.304 |
| VaR 95% (1d) | 1.32% | 1.29% | 1.18% | 1.44% | 1.27% | 1.23% | 1.45% |
| CVaR 95% (1d) | 2.16% | 2.09% | 1.80% | 2.27% | 2.02% | 1.98% | 2.34% |
| Skew | -0.827 | -0.793 | -0.223 | -0.235 | -0.714 | -0.593 | -0.983 |
| Excess Kurtosis | 16.660 | 17.253 | 15.263 | 19.711 | 16.701 | 16.304 | 17.951 |
| Hit Rate | 55.56% | 55.08% | 55.04% | 53.56% | 55.15% | 54.60% | 53.93% |
| Beta | 0.904 | 0.877 | 0.693 | 0.783 | 0.843 | 0.816 | 1.000 |
| Info Ratio | 1.244 | 1.103 | 0.313 | -0.105 | 0.916 | 0.791 | - |
| Ann. Turnover | 69.58% | 76.77% | 281.89% | 613.20% | 87.27% | 193.27% | - |

![](figures/portfolio_equity.png)


## Risk contributions (latest rebalance)

Equal weight concentrates risk in the most volatile names; risk parity equalises contributions; HRP allocates across correlation clusters.

|  | equal_weight | min_variance | risk_parity | hrp |
|---|---|---|---|---|
| ONGC.NS | 0.003 | 0.190 | 0.031 | 0.021 |
| CIPLA.NS | 0.019 | 0.088 | 0.031 | 0.049 |
| SUNPHARMA.NS | 0.020 | 0.083 | 0.031 | 0.057 |
| NESTLEIND.NS | 0.022 | 0.079 | 0.031 | 0.022 |
| DRREDDY.NS | 0.018 | 0.071 | 0.031 | 0.038 |
| KOTAKBANK.NS | 0.031 | 0.062 | 0.031 | 0.031 |
| POWERGRID.NS | 0.021 | 0.058 | 0.031 | 0.041 |
| ASIANPAINT.NS | 0.033 | 0.058 | 0.031 | 0.051 |
| ICICIBANK.NS | 0.032 | 0.055 | 0.031 | 0.026 |
| BHARTIARTL.NS | 0.025 | 0.026 | 0.031 | 0.049 |
| BAJFINANCE.NS | 0.049 | 0.000 | 0.031 | 0.020 |
| TITAN.NS | 0.034 | 0.003 | 0.031 | 0.049 |

![](figures/risk_contributions.png)

![](figures/hrp_weights.png)

![](figures/correlation_heatmap.png)
