"""JSON-safe service functions for the options module (used by the dashboard and tests).

Every result carries ``data_source`` (HISTORICAL or SIMULATED) so a front end
can never show model prices without saying so.
"""

import math

import numpy as np
import pandas as pd

from qtap import services
from qtap.options import pricing
from qtap.options.backtest import OptionsBacktestConfig, OptionsBacktester
from qtap.options.contracts import default_registry, moneyness
from qtap.options.costs import CostModel
from qtap.options.data import HISTORICAL, SIMULATED, HistoricalChain, OptionDataError, SimulatedChain
from qtap.options.strategies import STRATEGY_LABELS, build_strategy, strategy_strikes

DEFAULT_R = 0.065


def underlyings() -> dict:
    """Configured underlyings, today's rule and whether an index series exists for simulation."""
    reg = default_registry()
    out = {}
    for u in reg.underlyings:
        rule = reg.rule(u, pd.Timestamp.today())
        sym = rule.index_symbol
        out[u] = {"lot_size_today": rule.lot_size, "strike_step": rule.strike_step,
                  "weekly_expiry_today": rule.weekly_expiry, "rule_verified": rule.verified,
                  "index_symbol": sym,
                  "simulation_available": bool(sym) and sym in services.snapshot_tickers()}
    return out


def make_chain(underlying: str, source: str = SIMULATED, chain_df: pd.DataFrame | None = None,
               index_instrument: str | None = None, start=None, end=None, vol_multiplier=1.0,
               vol_window=21, r=DEFAULT_R):
    """Build a chain provider.

    SIMULATED needs a historical index series: the snapshot symbol from the contract
    file (``^NSEI`` for NIFTY) or ``index_instrument`` (e.g. an uploaded
    ``dataset:<id>`` holding BANKNIFTY index closes).
    """
    underlying = underlying.upper()
    if source == HISTORICAL:
        if chain_df is None:
            raise OptionDataError("historical mode needs an uploaded option-chain CSV")
        df = chain_df
        if start is not None:
            df = df[df["timestamp"] >= pd.Timestamp(start)]
        if end is not None:
            df = df[df["timestamp"] <= pd.Timestamp(end)]
        return HistoricalChain(df, underlying)
    sym = index_instrument or default_registry().rule(underlying, pd.Timestamp.today()).index_symbol
    if not sym:
        raise OptionDataError(f"no index price series configured for {underlying}; upload its daily index "
                              "closes as a dataset and pass it as the index instrument")
    close = services.load_instrument(sym, start, end, min_rows=60)["Close"]
    return SimulatedChain(close, underlying, vol_multiplier=vol_multiplier, vol_window=vol_window, r=r)


def _float_list(values) -> list[float]:
    """Plain Python floats for chart data, whatever array type the numerics produced."""
    return np.asarray(values, dtype=float).ravel().tolist()


def strategy_analysis(underlying: str, strategy: str, spot: float, expiry, as_of, sigma: float,
                      offset=None, width=None, lots: int = 1, r=DEFAULT_R, premiums: dict | None = None) -> dict:
    """Price a template strategy with Black-Scholes (or given premiums) and analyse it.

    ``premiums`` maps (option_type, strike) -> observed premium; legs without an
    observed premium are model-priced and labelled as such.
    """
    reg = default_registry()
    rule = reg.rule(underlying, as_of)
    atm = round(spot / rule.strike_step) * rule.strike_step
    T = pricing.time_to_expiry(as_of, expiry)
    legs, sources, leg_greeks = [], [], []
    for t, s, k in strategy_strikes(strategy, atm, rule.strike_step, offset, width):
        observed = (premiums or {}).get((t, float(k)))
        p = observed if observed is not None else pricing.price(t, spot, k, T, sigma, r)
        sources.append("market" if observed is not None else "model")
        legs.append((t, s, k, round(p, 2)))
        g = pricing.greeks(t, spot, k, T, sigma, r)
        leg_greeks.append({"type": t, "strike": k, "side": "LONG" if s > 0 else "SHORT",
                           "moneyness": moneyness(t, k, spot, rule.strike_step / 2), "premium": round(p, 2),
                           **{n: s * lots * g[n] for n in ("delta", "gamma", "theta_per_day", "vega_1pct", "rho_1pct")}})
    strat = build_strategy(strategy, legs, rule.lot_size, lots, expiry)
    analysis = strat.analyze()
    net = {n: sum(g[n] for g in leg_greeks) for n in ("delta", "gamma", "theta_per_day", "vega_1pct", "rho_1pct")}

    span = max(spot * 0.12, 6 * rule.strike_step)
    grid = np.linspace(max(spot - span, rule.strike_step), spot + span, 241)
    curves = {"expiry": _float_list(strat.payoff_rupees(grid))}
    if T > 0:
        for frac, label in ((1.0, "today"), (0.5, "halfway")):
            curves[label] = _float_list(strat.value_before_expiry(grid, T * frac, sigma, r) * rule.lot_size)

    # theta decay: model value of the position with spot and sigma held constant
    days_left = max(int(math.ceil(T * 365)), 0)
    decay_days = list(range(days_left, -1, -1))
    decay = [float(strat.value_before_expiry([spot], d / 365, sigma, r)[0] * rule.lot_size) for d in decay_days]

    return services.to_jsonable({
        "underlying": underlying, "strategy": STRATEGY_LABELS[strategy], "spot": spot, "atm_strike": atm,
        "expiry": pd.Timestamp(expiry).date(), "as_of": pd.Timestamp(as_of), "time_to_expiry_years": T,
        "days_to_expiry": days_left, "sigma": sigma, "r": r, "lot_size": rule.lot_size, "lots": lots,
        "lot_size_rule_verified": rule.verified,
        "premium_source": "market" if all(s == "market" for s in sources) else
                          "model" if all(s == "model" for s in sources) else "mixed",
        "analysis": analysis, "leg_greeks": leg_greeks,
        "net_greeks_points": net,
        "net_greeks_rupees": {n: v * rule.lot_size for n, v in net.items()},
        "payoff": {"spot": _float_list(grid), "curves": curves},
        "theta_decay": {"days_to_expiry": decay_days, "position_value_rupees": decay},
        "note": "Greeks and pre-expiry curves use Black-Scholes with one flat volatility.",
    })


def strategy_from_chain(chain, ts, expiry, strategy: str, offset=None, width=None, lots: int = 1,
                        sigma: float | None = None, r=DEFAULT_R) -> dict:
    """Analyse a template strategy at a chain observation.

    Spot and leg premiums come from the chain at ``ts``. Greeks and pre-expiry
    curves need one volatility: ``sigma`` if given, else the ATM implied vol at
    ``ts`` (from the data, or solved from the ATM price). The result is labelled
    with the chain's ``data_source``.
    """
    ts = pd.Timestamp(ts)
    spot = chain.underlying_price(ts)
    if spot is None:
        raise OptionDataError(f"no {chain.underlying} underlying price at {ts.date()}")
    sigma_source = "user"
    if sigma is None and pricing.time_to_expiry(ts, expiry) == 0:
        # expiry day: every value is intrinsic, volatility plays no role
        sigma, sigma_source = 0.0, "not_needed_at_expiry"
    elif sigma is None:
        sigma, sigma_source = atm_implied_vol(chain, ts, expiry, r), "atm_implied_vol"
    if sigma is None:
        raise OptionDataError("no ATM implied volatility available at this date; enter a volatility manually")
    step = default_registry().rule(chain.underlying, ts).strike_step
    atm = round(spot / step) * step
    listed = set(chain.strikes(ts, expiry))
    premiums = {}
    for t, _, k in strategy_strikes(strategy, atm, step, offset, width):
        if float(k) not in listed:
            raise OptionDataError(f"strike {k:g} is not listed for {pd.Timestamp(expiry).date()} on {ts.date()}")
        q = chain.quote(ts, expiry, k, t)
        if q is None:
            raise OptionDataError(f"no {t} {k:g} quote on {ts.date()} for this expiry")
        premiums[(t, float(k))] = q["price"]
    out = strategy_analysis(chain.underlying, strategy, spot, expiry, ts, float(sigma), offset, width, lots, r,
                            premiums)
    out.update({"data_source": chain.data_source, "sigma_source": sigma_source})
    return out


def atm_implied_vol(chain, ts, expiry, r=DEFAULT_R) -> float | None:
    """Mean of call and put implied vol at the strike nearest spot (None if unavailable)."""
    ts = pd.Timestamp(ts)
    spot, strikes = chain.underlying_price(ts), chain.strikes(ts, expiry)
    T = pricing.time_to_expiry(ts, expiry)
    if spot is None or not strikes or T <= 0:
        return None
    k = min(strikes, key=lambda s: abs(s - spot))
    vols = []
    for t in ("CALL", "PUT"):
        q = chain.quote(ts, expiry, k, t)
        if q is None:
            continue
        iv = q.get("iv")
        if iv is None or (isinstance(iv, float) and math.isnan(iv)):
            try:
                iv = pricing.implied_volatility(t, q["price"], spot, k, T, r)
            except pricing.ImpliedVolError:
                continue
        vols.append(float(iv))
    return float(np.mean(vols)) if vols else None


def chain_snapshot(chain, ts, expiry, r=DEFAULT_R) -> dict:
    """Strike table at ``ts``: prices, implied vol (observed or solved from price), delta, moneyness."""
    ts = pd.Timestamp(ts)
    spot = chain.underlying_price(ts)
    if spot is None:
        raise OptionDataError(f"no underlying price at {ts}")
    step = default_registry().rule(chain.underlying, ts).strike_step
    T = pricing.time_to_expiry(ts, expiry)
    rows = []
    for k in chain.strikes(ts, expiry):
        row = {"strike": k}
        for t in ("CALL", "PUT"):
            q = chain.quote(ts, expiry, k, t)
            key = t.lower()
            if q is None:
                row.update({f"{key}_price": None, f"{key}_iv": None, f"{key}_delta": None})
                continue
            iv = q.get("iv")
            iv_source = "data" if iv is not None and not (isinstance(iv, float) and math.isnan(iv)) else None
            if iv_source is None and T > 0:
                try:
                    iv, iv_source = pricing.implied_volatility(t, q["price"], spot, k, T, r), "solved"
                except pricing.ImpliedVolError:
                    iv = None
            delta = pricing.greeks(t, spot, k, T, iv, r)["delta"] if iv else None
            row.update({f"{key}_price": q["price"], f"{key}_iv": iv, f"{key}_delta": delta,
                        f"{key}_moneyness": moneyness(t, k, spot, step / 2)})
        rows.append(row)
    return services.to_jsonable({"data_source": chain.data_source, "underlying": chain.underlying, "as_of": ts,
                                 "expiry": pd.Timestamp(expiry).date(), "spot": spot, "time_to_expiry_years": T,
                                 "rows": rows,
                                 "iv_note": ("Flat by construction: simulated prices use a single volatility."
                                             if chain.data_source == SIMULATED else
                                             "Observed or solved from historical prices.")})


def run_backtest(chain, config: OptionsBacktestConfig, include_series=True) -> dict:
    res = OptionsBacktester(chain, config).run()
    out = {"stats": res["stats"], "performance": res["performance"], "config": res["config"],
           "costs": res["costs"], "assumptions": res["assumptions"],
           "trades": res["trades"].to_dict(orient="records"),
           "skipped": res["skipped"].to_dict(orient="records")}
    if chain.data_source == SIMULATED:
        out["simulation"] = getattr(chain, "params", {})
    if include_series:
        out["series"] = {"equity": services.series_points(res["equity"]),
                         "drawdown": services.series_points(res["drawdown"])}
    return services.to_jsonable(out)


__all__ = ["underlyings", "make_chain", "strategy_analysis", "strategy_from_chain", "atm_implied_vol",
           "chain_snapshot", "run_backtest",
           "OptionsBacktestConfig", "CostModel", "HISTORICAL", "SIMULATED"]
