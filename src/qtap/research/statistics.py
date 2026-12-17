"""Statistical research toolkit.

Every test returns a plain dict with the raw statistics *and* a
deterministic one-line ``interpretation``. The AI layer passes these
interpretations to the user instead of producing its own readings of p-values.

Conventions: ``alpha`` is the significance level; p-values below it reject
the null hypothesis. Rejecting a null is evidence against it. Failing to
reject is not proof that the null is true.
"""

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, coint, kpss

from qtap.config import TRADING_DAYS
from qtap.research.pairs import half_life, hedge_ratio


def _clean(series, name="series", min_obs=30):
    s = pd.Series(series).replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) < min_obs:
        raise ValueError(f"{name} needs at least {min_obs} observations, got {len(s)}")
    return s


# ------------------------------------------------------------------ stationarity
def adf_test(series, regression="c", alpha=0.05) -> dict:
    """Augmented Dickey-Fuller test. H0: the series has a unit root (non-stationary)."""
    s = _clean(series, "ADF input")
    with warnings.catch_warnings():
        # statsmodels 0.15 announces a future return-type change; the tuple API is still valid
        warnings.simplefilter("ignore", FutureWarning)
        stat, p, lags, nobs, crit, _ = adfuller(s, regression=regression, autolag="AIC")
    stationary = p < alpha
    return {
        "test": "Augmented Dickey-Fuller",
        "null_hypothesis": "unit root (non-stationary)",
        "statistic": float(stat), "p_value": float(p), "lags_used": int(lags), "n_obs": int(nobs),
        "critical_values": {k: float(v) for k, v in crit.items()},
        "alpha": alpha, "reject_null": bool(stationary),
        "interpretation": (
            f"p = {p:.4f} < {alpha}: reject the unit root; the series looks stationary."
            if stationary else
            f"p = {p:.4f} >= {alpha}: cannot reject a unit root; treat the series as non-stationary."
        ),
    }


def kpss_test(series, regression="c", alpha=0.05) -> dict:
    """KPSS test. H0: the series is (level-)stationary. Complements ADF."""
    s = _clean(series, "KPSS input")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InterpolationWarning)
        stat, p, lags, crit = kpss(s, regression=regression, nlags="auto")
    bounded = any(issubclass(w.category, InterpolationWarning) for w in caught)
    non_stationary = p < alpha
    note = " (p-value is at the edge of the lookup table, true value is more extreme)" if bounded else ""
    return {
        "test": "KPSS",
        "null_hypothesis": "stationary",
        "statistic": float(stat), "p_value": float(p), "lags_used": int(lags),
        "critical_values": {k: float(v) for k, v in crit.items()},
        "p_value_bounded": bounded,
        "alpha": alpha, "reject_null": bool(non_stationary),
        "interpretation": (
            f"p = {p:.4f} < {alpha}: reject stationarity{note}."
            if non_stationary else
            f"p = {p:.4f} >= {alpha}: cannot reject stationarity{note}."
        ),
    }


def stationarity_report(series, alpha=0.05) -> dict:
    """Run ADF and KPSS together and reconcile their verdicts."""
    adf, kp = adf_test(series, alpha=alpha), kpss_test(series, alpha=alpha)
    adf_stat, kpss_stat = adf["reject_null"], not kp["reject_null"]
    if adf_stat and kpss_stat:
        verdict = "STATIONARY"
        text = "Both tests agree the series is stationary."
    elif not adf_stat and not kpss_stat:
        verdict = "NON-STATIONARY"
        text = "Both tests agree the series is non-stationary (consistent with a random walk)."
    elif adf_stat:
        verdict = "INCONCLUSIVE (difference-stationary?)"
        text = "ADF rejects a unit root but KPSS rejects stationarity: possible structural breaks or long memory."
    else:
        verdict = "INCONCLUSIVE (trend-stationary?)"
        text = "Neither test rejects its null: the sample may be too short to tell."
    return {"adf": adf, "kpss": kp, "verdict": verdict, "interpretation": text}


# ------------------------------------------------------------------ dependence
def correlation_analysis(returns: pd.DataFrame, method="pearson", top_n=5) -> dict:
    """Correlation and annualised covariance of a returns panel."""
    r = returns.dropna(how="all", axis=1).dropna()
    if r.shape[1] < 2 or len(r) < 30:
        raise ValueError("need at least 2 assets and 30 common observations")
    corr = r.corr(method=method)
    cov = r.cov() * TRADING_DAYS
    # pandas >= 3 keeps NaN in stack(), so drop the masked lower triangle explicitly
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().dropna()
    upper = upper.sort_values()
    to_pairs = lambda s: [{"a": a, "b": b, "correlation": float(v)} for (a, b), v in s.items()]  # noqa: E731
    avg = float(upper.mean())
    return {
        "method": method, "n_obs": int(len(r)), "assets": list(r.columns),
        "correlation": corr, "covariance_annualised": cov,
        "average_pairwise_correlation": avg,
        "most_correlated": to_pairs(upper.iloc[::-1].head(top_n)),
        "least_correlated": to_pairs(upper.head(top_n)),
        "interpretation": (
            f"Average pairwise {method} correlation is {avg:.2f}; "
            + ("assets move largely together, so diversification benefits are limited."
               if avg > 0.6 else
               "moderate co-movement, so diversification is meaningful."
               if avg > 0.3 else "low co-movement, so diversification potential is high.")
        ),
    }


def linear_regression(y, X, robust=True, alpha=0.05) -> dict:
    """OLS of ``y`` on one or more regressors (intercept added).

    ``robust`` uses Newey-West (HAC) standard errors, which matter for
    autocorrelated financial series. With y = asset returns and X = market
    returns this is the CAPM/market-model regression (alpha, beta).
    """
    X = X.to_frame() if isinstance(X, pd.Series) else pd.DataFrame(X)
    df = pd.concat([pd.Series(y, name="y"), X], axis=1, sort=True).replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) < 30:
        raise ValueError(f"regression needs at least 30 aligned observations, got {len(df)}")
    exog = sm.add_constant(df.drop(columns="y"))
    model = sm.OLS(df["y"], exog)
    fit = model.fit(cov_type="HAC", cov_kwds={"maxlags": 5}) if robust else model.fit()

    coefs = {
        name: {"coef": float(fit.params[name]), "std_err": float(fit.bse[name]),
               "t_stat": float(fit.tvalues[name]), "p_value": float(fit.pvalues[name]),
               "significant": bool(fit.pvalues[name] < alpha)}
        for name in fit.params.index
    }
    sig = [n for n, c in coefs.items() if c["significant"] and n != "const"]
    return {
        "n_obs": int(fit.nobs), "r_squared": float(fit.rsquared), "adj_r_squared": float(fit.rsquared_adj),
        "standard_errors": "Newey-West HAC (5 lags)" if robust else "OLS",
        "coefficients": coefs, "residuals": fit.resid, "fitted": fit.fittedvalues,
        "interpretation": (
            f"R-squared {fit.rsquared:.3f}: the regressors explain {fit.rsquared:.1%} of the variance. "
            + (f"Significant at {alpha}: {', '.join(sig)}." if sig else
               f"No slope coefficient is significant at {alpha}.")
        ),
    }


def cointegration_test(y, x, alpha=0.05, log_prices=True) -> dict:
    """Engle-Granger cointegration test between two price series."""
    df = pd.concat([pd.Series(y), pd.Series(x)], axis=1, sort=True).dropna()
    if len(df) < 60:
        raise ValueError(f"cointegration needs at least 60 aligned observations, got {len(df)}")
    a, b = df.iloc[:, 0], df.iloc[:, 1]
    if log_prices:
        if (a <= 0).any() or (b <= 0).any():
            raise ValueError("log_prices requires strictly positive prices")
        a, b = np.log(a), np.log(b)
    stat, p, crit = coint(a, b)
    beta = hedge_ratio(a, b)
    hl = half_life(a - beta * b)
    return {
        "test": "Engle-Granger cointegration",
        "null_hypothesis": "no cointegration",
        "statistic": float(stat), "p_value": float(p),
        "critical_values": dict(zip(["1%", "5%", "10%"], map(float, crit))),
        "hedge_ratio": float(beta), "half_life_days": float(hl), "n_obs": int(len(df)),
        "alpha": alpha, "reject_null": bool(p < alpha),
        "interpretation": (
            f"p = {p:.4f} < {alpha}: evidence of cointegration; spread half-life about {hl:.1f} days. "
            "A single in-sample test does not guarantee the relationship persists out of sample."
            if p < alpha else
            f"p = {p:.4f} >= {alpha}: no evidence of cointegration; a spread trade is not supported."
        ),
    }


# ------------------------------------------------------------------ hypothesis tests
def mean_return_test(returns, alpha=0.05, periods=TRADING_DAYS) -> dict:
    """One-sample t-test, H0: the mean periodic return is zero."""
    r = _clean(returns, "returns")
    t, p = stats.ttest_1samp(r, 0.0)
    return {
        "test": "one-sample t-test", "null_hypothesis": "mean return = 0",
        "mean_periodic": float(r.mean()), "mean_annualised": float(r.mean() * periods),
        "t_stat": float(t), "p_value": float(p), "n_obs": int(len(r)),
        "alpha": alpha, "reject_null": bool(p < alpha),
        "interpretation": (
            f"p = {p:.4f} < {alpha}: the mean return is statistically different from zero."
            if p < alpha else
            f"p = {p:.4f} >= {alpha}: the mean return is not statistically distinguishable from zero "
            "(daily returns are noisy; this is common even for profitable assets)."
        ),
    }


def compare_returns(a, b, alpha=0.05, periods=TRADING_DAYS) -> dict:
    """Paired t-test on aligned return streams, H0: mean(a - b) = 0."""
    df = pd.concat([pd.Series(a), pd.Series(b)], axis=1, sort=True).dropna()
    if len(df) < 30:
        raise ValueError(f"need at least 30 aligned observations, got {len(df)}")
    diff = df.iloc[:, 0] - df.iloc[:, 1]
    t, p = stats.ttest_1samp(diff, 0.0)
    return {
        "test": "paired t-test", "null_hypothesis": "no difference in mean return",
        "mean_difference_annualised": float(diff.mean() * periods),
        "t_stat": float(t), "p_value": float(p), "n_obs": int(len(df)),
        "alpha": alpha, "reject_null": bool(p < alpha),
        "interpretation": (
            f"p = {p:.4f} < {alpha}: the difference in mean returns is statistically significant."
            if p < alpha else
            f"p = {p:.4f} >= {alpha}: the difference in mean returns is not statistically significant."
        ),
    }


def return_distribution(returns, alpha=0.05) -> dict:
    """Moments, tail behaviour and a Jarque-Bera normality test."""
    r = _clean(returns, "returns")
    mu, sd = r.mean(), r.std()
    skew, kurt = stats.skew(r), stats.kurtosis(r)
    jb, jb_p = stats.jarque_bera(r)
    beyond_3sd = float((np.abs(r - mu) > 3 * sd).mean())
    normal_3sd = float(2 * stats.norm.sf(3))
    q = r.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])

    text = ("Returns are not normally distributed" if jb_p < alpha
            else "Normality cannot be rejected") + f" (Jarque-Bera p = {jb_p:.4f}). "
    if kurt > 1:
        text += (f"Excess kurtosis {kurt:.2f} indicates fat tails: {beyond_3sd:.2%} of days moved "
                 f"more than 3 standard deviations vs {normal_3sd:.2%} under a normal distribution, "
                 "so a normal model understates how often extreme moves occur.")
    else:
        text += f"Tails are close to normal (excess kurtosis {kurt:.2f})."
    return {
        "n_obs": int(len(r)), "mean": float(mu), "std": float(sd),
        "skew": float(skew), "excess_kurtosis": float(kurt),
        "min": float(r.min()), "max": float(r.max()),
        "quantiles": {f"{k:.0%}": float(v) for k, v in q.items()},
        "share_beyond_3sd": beyond_3sd, "normal_share_beyond_3sd": normal_3sd,
        "jarque_bera": {"statistic": float(jb), "p_value": float(jb_p), "reject_normality": bool(jb_p < alpha)},
        "interpretation": text,
    }
