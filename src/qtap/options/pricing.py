"""Black-Scholes-Merton pricing, Greeks and implied volatility for European options.

Model assumptions (and why they only approximate NSE index options)
-------------------------------------------------------------------
* European exercise. NIFTY and BANKNIFTY options are European and
  cash-settled, so this part fits.
* Lognormal underlying with constant volatility. Real index options show a
  volatility skew/smile and jumps (budget days, elections, RBI policy), so one
  sigma cannot price every strike. Use implied vol per strike where market
  prices exist.
* Constant risk-free rate ``r`` and continuous dividend yield ``q``. Pricing
  off the index spot needs a dividend-yield assumption. Pricing off the futures
  price (Black-76, ``q = r``) avoids it. ``price(..., q=r)`` with S = futures
  price gives Black-76.
* Frictionless, continuous trading. Real fills pay the bid-ask spread and
  statutory charges, which are modelled in ``costs.py``.
* Time is measured in calendar years (ACT/365) to the 15:30 IST expiry. Theta
  is reported per year and per calendar day. Market convention can differ
  (trading-day time), which changes theta on weekends.

Units: S, K and prices in index points; sigma, r and q annualised decimals; T in years.
"""

import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from qtap.options.contracts import expiry_datetime, normalise_option_type

SECONDS_PER_YEAR = 365.0 * 24 * 3600
MIN_VOL, MAX_VOL = 1e-4, 5.0


def time_to_expiry(as_of, expiry) -> float:
    """Years (ACT/365) from ``as_of`` to the 15:30 expiry instant on the expiry date.

    A date with no time component (midnight) is treated as that day's close, so a
    daily bar on the expiry date has T = 0. Never negative.
    """
    ts = pd.Timestamp(as_of)
    if ts == ts.normalize():
        ts = ts + pd.Timedelta(hours=15, minutes=30)
    seconds = (pd.Timestamp(expiry_datetime(expiry)) - ts).total_seconds()
    return max(seconds, 0.0) / SECONDS_PER_YEAR


def _validate(S, K, T, sigma):
    for name, v in (("S", S), ("K", K)):
        if not (isinstance(v, (int, float, np.floating, np.integer)) and math.isfinite(v) and v > 0):
            raise ValueError(f"{name} must be a positive finite number, got {v!r}")
    if not math.isfinite(T) or T < 0:
        raise ValueError(f"T must be >= 0, got {T!r}")
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma!r}")


def _d1d2(S, K, T, sigma, r, q):
    vt = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vt
    return d1, d1 - vt


def price(option_type, S, K, T, sigma, r=0.065, q=0.0) -> float:
    """Black-Scholes-Merton premium in index points.

    Degenerate cases are handled exactly: T == 0 gives intrinsic value; sigma == 0
    gives the discounted intrinsic value of the forward.
    """
    cp = 1 if normalise_option_type(option_type) == "CALL" else -1
    _validate(S, K, T, sigma)
    if T == 0:
        return max(cp * (S - K), 0.0)
    df_r, df_q = math.exp(-r * T), math.exp(-q * T)
    if sigma * math.sqrt(T) < 1e-12:
        return max(cp * (S * df_q - K * df_r), 0.0)
    d1, d2 = _d1d2(S, K, T, sigma, r, q)
    return cp * (S * df_q * norm.cdf(cp * d1) - K * df_r * norm.cdf(cp * d2))


def greeks(option_type, S, K, T, sigma, r=0.065, q=0.0) -> dict:
    """Delta, gamma, theta (per year and per calendar day), vega and rho (per 1.00 change).

    ``vega_1pct`` and ``rho_1pct`` give the per-percentage-point versions that
    traders usually quote. At expiry or zero vol, the limits are returned: delta
    is 0 or ±1 (0.5 exactly at the money), and gamma, vega and theta are 0.
    """
    otype = normalise_option_type(option_type)
    cp = 1 if otype == "CALL" else -1
    _validate(S, K, T, sigma)
    if T == 0 or sigma * math.sqrt(T) < 1e-12:
        # deterministic payoff: V = cp * (S e^{-qT} - K e^{-rT}) when in the money (forward), else 0
        df_r, df_q = math.exp(-r * T), math.exp(-q * T)
        fwd_itm = cp * (S * df_q - K * df_r)
        itm = fwd_itm > 0
        out = {
            "delta": cp * df_q * (1.0 if itm else 0.5 if fwd_itm == 0 else 0.0),
            "gamma": 0.0,
            # theta = -dV/dT
            "theta": cp * (q * S * df_q - r * K * df_r) if itm and T > 0 else 0.0,
            "vega": 0.0,
            "rho": cp * K * T * df_r if itm else 0.0,
        }
    else:
        d1, d2 = _d1d2(S, K, T, sigma, r, q)
        df_r, df_q, pdf = math.exp(-r * T), math.exp(-q * T), norm.pdf(d1)
        out = {
            "delta": cp * df_q * norm.cdf(cp * d1),
            "gamma": df_q * pdf / (S * sigma * math.sqrt(T)),
            "theta": (-S * df_q * pdf * sigma / (2 * math.sqrt(T))
                      - cp * r * K * df_r * norm.cdf(cp * d2) + cp * q * S * df_q * norm.cdf(cp * d1)),
            "vega": S * df_q * pdf * math.sqrt(T),
            "rho": cp * K * T * df_r * norm.cdf(cp * d2),
        }
    out["theta_per_day"] = out["theta"] / 365.0
    out["vega_1pct"] = out["vega"] / 100.0
    out["rho_1pct"] = out["rho"] / 100.0
    return out


class ImpliedVolError(ValueError):
    pass


def implied_volatility(option_type, market_price, S, K, T, r=0.065, q=0.0, tol=1e-8) -> float:
    """Volatility that reproduces ``market_price``, found with Brent's method.

    Brent's method is bracketed, so it always converges when a solution exists,
    unlike Newton-Raphson, which fails for deep ITM/OTM options with tiny vega.
    Raises ``ImpliedVolError`` when the price breaks no-arbitrage bounds, the
    option has expired, or the implied vol falls outside [0.01%, 500%].
    """
    otype = normalise_option_type(option_type)
    _validate(S, K, T, 0.0)
    if not (math.isfinite(market_price) and market_price > 0):
        raise ImpliedVolError("market price must be positive")
    if T == 0:
        raise ImpliedVolError("implied volatility is undefined at expiry")
    lower = price(otype, S, K, T, 0.0, r, q)                    # zero-vol value
    upper = S * math.exp(-q * T) if otype == "CALL" else K * math.exp(-r * T)
    if market_price < lower - 1e-10:
        raise ImpliedVolError(f"price {market_price:.4f} is below the no-arbitrage lower bound {lower:.4f}")
    if market_price >= upper:
        raise ImpliedVolError(f"price {market_price:.4f} is at or above the upper bound {upper:.4f}")
    f = lambda v: price(otype, S, K, T, v, r, q) - market_price  # noqa: E731
    lo_val, hi_val = f(MIN_VOL), f(MAX_VOL)
    if lo_val > 0:
        raise ImpliedVolError("price implies volatility below 0.01% (pure time value ~ 0)")
    if hi_val < 0:
        raise ImpliedVolError("price implies volatility above 500%")
    return brentq(f, MIN_VOL, MAX_VOL, xtol=tol, maxiter=200)


def price_grid(option_type, spots: np.ndarray, K, T, sigma, r=0.065, q=0.0) -> np.ndarray:
    """Vectorised premium over an array of spot prices (for payoff-before-expiry curves)."""
    spots = np.asarray(spots, dtype=float)
    if T == 0 or sigma == 0:
        return np.array([price(option_type, s, K, T, sigma, r, q) for s in spots])
    cp = 1 if normalise_option_type(option_type) == "CALL" else -1
    vt = sigma * np.sqrt(T)
    d1 = (np.log(spots / K) + (r - q + 0.5 * sigma ** 2) * T) / vt
    d2 = d1 - vt
    return cp * (spots * np.exp(-q * T) * norm.cdf(cp * d1) - K * np.exp(-r * T) * norm.cdf(cp * d2))
