# Machine-Learning Stock Selection (walk-forward)

Gradient-boosted trees predict whether each stock beats the cross-sectional median over the next 5 days, using 22 price/volume features. Expanding window, yearly re-fit, training labels purged with a 5-day embargo before every test block. 91,262 stock-day observations.


## Out-of-sample classification quality

Pooled OOS AUC: **0.506**. Cross-sectional IC of the predicted probability vs realised 5-day return: **0.0113** (t = 1.17).

| test_start | train_end | test_end | n_train | n_test | auc | accuracy |
|---|---|---|---|---|---|---|
| 2018-04-09 | 2018-04-02 | 2018-12-28 | 22718 | 5760 | 0.506 | 0.495 |
| 2018-12-31 | 2018-12-21 | 2019-12-30 | 28478 | 7712 | 0.511 | 0.512 |
| 2019-12-31 | 2019-12-23 | 2020-12-30 | 36190 | 8000 | 0.505 | 0.508 |
| 2020-12-31 | 2020-12-23 | 2021-12-30 | 44190 | 7936 | 0.507 | 0.505 |
| 2021-12-31 | 2021-12-24 | 2022-12-30 | 52126 | 7968 | 0.496 | 0.499 |
| 2023-01-02 | 2022-12-26 | 2023-12-29 | 60094 | 7840 | 0.514 | 0.504 |
| 2024-01-01 | 2023-12-22 | 2024-12-30 | 67934 | 7840 | 0.506 | 0.507 |
| 2024-12-31 | 2024-12-23 | 2025-12-30 | 75774 | 7968 | 0.503 | 0.502 |
| 2025-12-31 | 2025-12-23 | 2026-12-08 | 83742 | 7360 | 0.503 | 0.504 |


## Trading the signal (weekly rebalance, net of costs)

|  | ML long/short | ML long-only top quintile | Equal-weight universe | NIFTY 50 |
|---|---|---|---|---|
| CAGR | -0.50% | 16.15% | 17.78% | 11.42% |
| Volatility | 7.98% | 19.57% | 15.89% | 16.96% |
| Sharpe | -0.838 | 0.531 | 0.701 | 0.340 |
| Sortino | -1.155 | 0.744 | 0.967 | 0.463 |
| Max Drawdown | -25.40% | -38.65% | -34.73% | -38.44% |
| Calmar | -0.020 | 0.418 | 0.512 | 0.297 |
| VaR 95% (1d) | 0.76% | 1.77% | 1.37% | 1.50% |
| CVaR 95% (1d) | 1.11% | 2.77% | 2.29% | 2.47% |
| Skew | 0.241 | -0.618 | -0.963 | -1.057 |
| Excess Kurtosis | 7.351 | 20.109 | 18.536 | 18.340 |
| Hit Rate | 49.32% | 54.89% | 55.60% | 53.97% |
| Beta | 0.079 | 0.979 | 0.906 | 1.000 |
| Info Ratio | -0.703 | 0.462 | 1.228 | - |

![](figures/ml_equity.png)


## Permutation feature importance (latest model)

![](figures/ml_feature_importance.png)
