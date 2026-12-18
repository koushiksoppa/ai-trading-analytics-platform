"""Option-chain data: CSV ingestion/validation and chain providers.

Two providers share one interface, so the backtester cannot tell them apart.
Every result is labelled with the provider's ``data_source``.

* ``HistoricalChain``: quotes from a user-supplied CSV of real market data.
  It only returns what is in the file; a missing observation stays missing.
* ``SimulatedChain``: Black-Scholes model prices computed from a *historical
  underlying index series* and trailing realised volatility. These are
  **not** NSE quotes. There is no skew, no event premium and no real
  liquidity, so results show how a strategy behaves under model prices, not
  what it would have earned on the exchange.

No historical option-chain data ships with this repository.
"""

import io
import math
from datetime import date

import numpy as np
import pandas as pd

from qtap.options.contracts import ContractRegistry, default_registry, normalise_option_type
from qtap.options.pricing import price as bs_price
from qtap.options.pricing import time_to_expiry

HISTORICAL, SIMULATED = "HISTORICAL", "SIMULATED"

REQUIRED = ["timestamp", "underlying", "expiry", "strike", "option_type", "close", "underlying_price"]
OPTIONAL = ["open", "high", "low", "volume", "open_interest", "implied_volatility", "bid", "ask"]
ALIASES = {
    "date": "timestamp", "datetime": "timestamp", "time": "timestamp",
    "symbol": "underlying", "instrument": "underlying",
    "expiry_date": "expiry", "expiration": "expiry",
    "strike_price": "strike",
    "type": "option_type", "opt_type": "option_type", "right": "option_type", "call_put": "option_type",
    "ltp": "close", "last": "close", "settle_price": "close",
    "oi": "open_interest", "iv": "implied_volatility",
    "spot": "underlying_price", "underlying_close": "underlying_price", "underlying_value": "underlying_price",
}
KEY = ["timestamp", "underlying", "expiry", "strike", "option_type"]


class OptionDataError(ValueError):
    """The file cannot be used. The message is safe to show."""


def load_option_chain_csv(content, registry: ContractRegistry | None = None) -> tuple[pd.DataFrame, dict]:
    """Parse and validate historical option-chain data.

    Rows that cannot be used are dropped and counted, never repaired by guessing.
    Non-fatal oddities (off-grid strikes, expiries not on the configured calendar)
    are counted as warnings.
    """
    registry = registry or default_registry()
    if isinstance(content, bytes):
        content = content.decode("utf-8-sig", errors="replace")
    try:
        raw = pd.read_csv(io.StringIO(content)) if isinstance(content, str) else pd.DataFrame(content)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise OptionDataError(f"could not parse CSV: {exc}") from exc

    df = raw.rename(columns=lambda c: ALIASES.get(str(c).strip().lower(), str(c).strip().lower()))
    missing_cols = [c for c in REQUIRED if c not in df]
    if missing_cols:
        raise OptionDataError(f"missing required columns: {missing_cols}")
    df = df[[c for c in REQUIRED + OPTIONAL if c in df]].copy()
    rep = {"input_rows": int(len(df)), "data_source": HISTORICAL, "dropped": {}, "warnings": {}}

    def drop(mask, reason):
        n = int(mask.sum())
        if n:
            rep["dropped"][reason] = rep["dropped"].get(reason, 0) + n
        return df[~mask]

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["expiry"] = pd.to_datetime(df["expiry"], errors="coerce").dt.normalize()
    df = drop(df["timestamp"].isna() | df["expiry"].isna(), "unparseable_timestamp_or_expiry")

    df["underlying"] = df["underlying"].astype(str).str.strip().str.upper()
    df = drop(~df["underlying"].isin(registry.underlyings), "unknown_underlying")

    def norm_type(v):
        try:
            return normalise_option_type(v)
        except ValueError:
            return None
    df["option_type"] = df["option_type"].map(norm_type)
    df = drop(df["option_type"].isna(), "invalid_option_type")

    for c in ["strike", "close", "underlying_price"] + [c for c in OPTIONAL if c in df]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = drop(~(df["strike"] > 0), "invalid_strike")
    df = drop(~(df["close"] > 0), "missing_or_nonpositive_close")
    df = drop(df["expiry"] < df["timestamp"].dt.normalize(), "expiry_before_timestamp")

    missing_spot = int(df["underlying_price"].isna().sum())
    if missing_spot:
        rep["warnings"]["missing_underlying_price"] = missing_spot
    bad_spot = df["underlying_price"].notna() & ~(df["underlying_price"] > 0)
    df = drop(bad_spot, "nonpositive_underlying_price")

    rep["input_sorted"] = bool(df["timestamp"].is_monotonic_increasing)
    dupes = df.duplicated(subset=KEY, keep="last")
    df = drop(dupes, "duplicate_rows")
    df = df.sort_values(KEY).reset_index(drop=True)

    if "implied_volatility" in df and df["implied_volatility"].dropna().gt(3).any():
        df["implied_volatility"] = df["implied_volatility"] / 100   # quoted in percent
        rep["warnings"]["implied_volatility_converted_from_percent"] = True

    off_grid, off_calendar = 0, 0
    for (u, ts), g in df.groupby(["underlying", df["timestamp"].dt.normalize()]):
        rule = registry.rule(u, ts)
        off_grid += int((np.abs(g["strike"] / rule.strike_step - np.round(g["strike"] / rule.strike_step)) > 1e-9).sum())
    for (u, e), _ in df.groupby(["underlying", "expiry"]):
        try:
            cal = registry.expiries(u, e - pd.Timedelta(days=7), e + pd.Timedelta(days=7))
        except ValueError:
            cal = []
        if e.date() not in cal:
            off_calendar += 1
    if off_grid:
        rep["warnings"]["strikes_off_configured_grid"] = off_grid
    if off_calendar:
        rep["warnings"]["expiries_not_on_configured_calendar"] = off_calendar
    if df.empty:
        raise OptionDataError(f"no valid rows remain after validation: {rep['dropped']}")

    df["data_source"] = HISTORICAL
    rep.update({"rows": int(len(df)), "underlyings": sorted(df["underlying"].unique()),
                "start": df["timestamp"].min().isoformat(), "end": df["timestamp"].max().isoformat(),
                "expiries": int(df["expiry"].nunique()), "timestamps": int(df["timestamp"].nunique())})
    return df, rep


# ====================================================================== providers
class ChainProvider:
    data_source: str
    underlying: str

    def timestamps(self) -> pd.DatetimeIndex: ...
    def underlying_price(self, ts) -> float | None: ...
    def expiries(self, ts) -> list[date]: ...
    def strikes(self, ts, expiry) -> list[float]: ...
    def quote(self, ts, expiry, strike, option_type) -> dict | None: ...

    def underlying_series(self) -> pd.Series:
        ts = self.timestamps()
        return pd.Series([self.underlying_price(t) for t in ts], ts, dtype=float).dropna()


class HistoricalChain(ChainProvider):
    data_source = HISTORICAL

    def __init__(self, chain: pd.DataFrame, underlying: str):
        self.underlying = underlying.upper()
        df = chain[chain["underlying"] == self.underlying]
        if df.empty:
            raise OptionDataError(f"no rows for {self.underlying} in the option-chain data")
        self._ts = pd.DatetimeIndex(sorted(df["timestamp"].unique()))
        spot = df.dropna(subset=["underlying_price"]).groupby("timestamp")["underlying_price"].median()
        self._spot = spot.to_dict()
        cols = [c for c in ("close", "bid", "ask", "implied_volatility", "volume", "open_interest") if c in df]
        self._quotes = {}
        self._strikes: dict = {}
        for row in df[["timestamp", "expiry", "strike", "option_type", *cols]].itertuples(index=False):
            key = (row.timestamp, row.expiry.date(), float(row.strike), row.option_type)
            self._quotes[key] = {c: getattr(row, c) for c in cols}
            self._strikes.setdefault((row.timestamp, row.expiry.date()), set()).add(float(row.strike))

    def timestamps(self):
        return self._ts

    def underlying_price(self, ts):
        v = self._spot.get(pd.Timestamp(ts))
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)

    def expiries(self, ts):
        ts = pd.Timestamp(ts)
        return sorted({e for (t, e) in self._strikes if t == ts and e >= ts.date()})

    def strikes(self, ts, expiry):
        return sorted(self._strikes.get((pd.Timestamp(ts), pd.Timestamp(expiry).date()), ()))

    def quote(self, ts, expiry, strike, option_type):
        q = self._quotes.get((pd.Timestamp(ts), pd.Timestamp(expiry).date(), float(strike), option_type))
        if q is None:
            return None
        return {"price": float(q["close"]), "bid": q.get("bid"), "ask": q.get("ask"),
                "iv": q.get("implied_volatility"), "data_source": HISTORICAL}


class SimulatedChain(ChainProvider):
    """Model prices from a historical underlying close series.

    sigma_t = trailing ``vol_window``-day realised volatility of the underlying
    (closes up to and including t, so it is known at t) x ``vol_multiplier``,
    floored at ``vol_floor``. One flat sigma is used for every strike (no skew).
    """

    data_source = SIMULATED

    def __init__(self, underlying_close: pd.Series, underlying: str, registry: ContractRegistry | None = None,
                 r=0.065, q=0.0, vol_window=21, vol_multiplier=1.0, vol_floor=0.08, strike_range_pct=15.0,
                 n_expiries=3):
        if len(underlying_close.dropna()) < vol_window + 5:
            raise OptionDataError("underlying series too short for the volatility window")
        self.underlying = underlying.upper()
        self.registry = registry or default_registry()
        self.close = underlying_close.dropna().astype(float).sort_index()
        rv = np.log(self.close).diff().rolling(vol_window, min_periods=vol_window).std() * np.sqrt(252)
        self.sigma = (rv * vol_multiplier).clip(lower=vol_floor)
        self.r, self.q = r, q
        self.strike_range_pct, self.n_expiries = strike_range_pct, n_expiries
        self.params = {"vol_window": vol_window, "vol_multiplier": vol_multiplier, "vol_floor": vol_floor,
                       "r": r, "q": q, "pricing": "Black-Scholes-Merton, flat implied vol = scaled realised vol"}
        self._ts = pd.DatetimeIndex(self.sigma.dropna().index)
        self._exp_cache: dict = {}

    def timestamps(self):
        return self._ts

    def underlying_price(self, ts):
        v = self.close.get(pd.Timestamp(ts))
        return None if v is None else float(v)

    def expiries(self, ts):
        """The ``n_expiries`` nearest expiries plus the monthly expiries of the next three
        months (as NSE lists three monthly contracts), all from the configured calendar."""
        ts = pd.Timestamp(ts)
        if ts not in self._exp_cache:
            exps = self.registry.expiries(self.underlying, ts, ts + pd.Timedelta(days=100))
            monthly = {e for e in exps if e == self.registry.monthly_expiry(self.underlying, e.year, e.month)}
            self._exp_cache[ts] = sorted(set(exps[: self.n_expiries]) | set(sorted(monthly)[:3]))
        return self._exp_cache[ts]

    def strikes(self, ts, expiry):
        spot = self.underlying_price(ts)
        if spot is None:
            return []
        step = self.registry.rule(self.underlying, ts).strike_step
        lo, hi = spot * (1 - self.strike_range_pct / 100), spot * (1 + self.strike_range_pct / 100)
        return [float(k) for k in np.arange(math.ceil(lo / step) * step, hi + step / 2, step)]

    def quote(self, ts, expiry, strike, option_type):
        ts = pd.Timestamp(ts)
        spot, sigma = self.underlying_price(ts), self.sigma.get(ts)
        if spot is None or sigma is None or np.isnan(sigma) or pd.Timestamp(expiry).date() < ts.date():
            return None
        T = time_to_expiry(ts, expiry)
        p = bs_price(option_type, spot, float(strike), T, float(sigma), self.r, self.q)
        p = max(round(round(p / 0.05) * 0.05, 2), 0.05 if T > 0 else 0.0)
        return {"price": p, "bid": None, "ask": None, "iv": float(sigma), "data_source": SIMULATED}
