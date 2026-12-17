# Statistical tests: how to read them

A p-value is the probability of seeing a result at least this extreme if the null hypothesis
were true. Below the significance level (alpha, 0.05 by default), the null is rejected.
Failing to reject a null is **not** proof that it is true. The sample may simply be too
small or too noisy.

## Augmented Dickey-Fuller (ADF)

Null hypothesis: the series has a unit root (non-stationary, like a random walk).
Rejecting it suggests the series is stationary (mean-reverting around a fixed level).
Price levels almost never reject. Returns almost always do.

## KPSS

The null hypothesis is the reverse: the series is stationary. Used with ADF:

* ADF rejects and KPSS does not: both point to stationarity.
* ADF does not reject and KPSS rejects: both point to non-stationarity.
* Both reject: conflicting evidence, often caused by structural breaks.
* Neither rejects: inconclusive, often because the sample is too short.

KPSS p-values come from a lookup table bounded at 0.01 and 0.10. Values at those bounds
mean the true p-value is more extreme.

## Engle-Granger cointegration

Null hypothesis: no cointegration. Two non-stationary price series are cointegrated if a
linear combination of them (the spread, log y minus hedge ratio times log x) is stationary.
This is the statistical basis for pairs trading. The spread half-life estimates how quickly
deviations decay. Screening many pairs produces false positives: at a 5% level, about 1 in
20 unrelated pairs will look cointegrated by chance.

## Linear regression (market model)

`r_asset = alpha + beta * r_market + error`, estimated by OLS with Newey-West (HAC)
standard errors, which are robust to autocorrelation and heteroskedasticity. R-squared is
the share of return variance explained by the market. Significance of alpha is rarely
achieved with daily data. Correlation in a regression does not imply causation.

## One-sample t-test on mean return

Null hypothesis: the mean daily return is zero. Daily returns are noisy, so even assets
with a healthy long-run return often fail to reject. A non-significant result means the
data cannot distinguish the drift from zero. It does not mean the drift is zero.

## Paired t-test (strategy vs benchmark)

Null hypothesis: the mean of the daily return differences is zero. Used to ask whether a
strategy's outperformance is statistically distinguishable from noise.

## Jarque-Bera normality test

Null hypothesis: returns are normally distributed (skew 0, excess kurtosis 0). Equity
returns almost always reject it because of fat tails. In that case, a normal model understates
how often extreme losses occur, especially at high confidence levels such as 99%. Compare
historical or Cornish-Fisher VaR with Gaussian VaR before relying on the Gaussian figure.

## Correlation and covariance

Pearson correlation measures linear co-movement. Spearman measures rank (monotonic)
co-movement and is less sensitive to outliers. Correlations rise in market sell-offs, so
diversification measured in calm periods can disappear when it is needed most.
