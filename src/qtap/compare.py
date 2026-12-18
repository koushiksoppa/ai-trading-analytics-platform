"""Unified strategy comparison.

Takes ``StandardResult`` objects from any engine (equity rules, pairs, options)
and compares them on one window with one capital base. Every difference in
assumptions that a reader could miss is listed in ``disclosures`` instead of
being silently normalised away.
"""

import numpy as np
import pandas as pd

from qtap.analytics.risk import drawdown_series
from qtap.backtest.results import StandardResult, compute_metrics, monthly_returns


def options_to_standard(res: dict, name: str, capital: float) -> StandardResult:
    """Adapter: OptionsBacktester.run() output -> StandardResult."""
    eq = res["equity"]
    trades = res["trades"].copy() if len(res["trades"]) else pd.DataFrame(
        columns=["entry_time", "exit_time", "net_pnl"])
    t = pd.DataFrame({
        "entry_date": pd.to_datetime(trades.get("entry_time")),
        "exit_date": pd.to_datetime(trades.get("exit_time")),
        "side": "MULTI-LEG",
        "return": trades.get("net_pnl", pd.Series(dtype=float)) / capital,
        "pnl": trades.get("net_pnl"),
        "exit_reason": trades.get("exit_reason"),
    })
    intraday = bool(res["stats"].get("intraday"))
    return StandardResult(
        name=name, returns=eq.pct_change().dropna(), trades=t.dropna(subset=["return"]),
        instrument=res["stats"]["underlying"], data_source=res["stats"]["data_source"],
        timeframe="intraday" if intraday else "daily", periods=252, capital=capital,
        execution="next_bar_quote", costs="CostModel (statutory charges + spread/slippage)",
        notes=list(res.get("assumptions", [])))


def _disclosures(results: list[StandardResult], window: tuple) -> list[str]:
    out = []

    def differs(attr):
        return len({getattr(r, attr) for r in results}) > 1

    if differs("data_source"):
        out.append("Different data sources: " + ", ".join(f"{r.name}: {r.data_source}" for r in results)
                   + ". Simulated option prices are model values, not exchange quotes.")
    if any("SIMULATED" in str(r.data_source) for r in results):
        out.append("At least one result uses SIMULATED (Black-Scholes) option prices; its performance is not "
                   "evidence of historical profitability.")
    if differs("timeframe"):
        out.append("Different bar frequencies; returns are compared on calendar dates and annualised per series.")
    if differs("execution"):
        out.append("Different execution models: " + ", ".join(f"{r.name}: {r.execution}" for r in results) + ".")
    if differs("capital"):
        out.append("Different initial capital; equity curves are rebased to the first strategy's capital.")
    if differs("costs"):
        out.append("Different cost models: " + "; ".join(f"{r.name}: {r.costs}" for r in results) + ".")
    if differs("instrument"):
        out.append("Different instruments: " + ", ".join(sorted({r.instrument for r in results})) + ".")
    trimmed = [r.name for r in results
               if len(r.returns) and (r.returns.index[0] < window[0] or r.returns.index[-1] > window[1])]
    if trimmed:
        out.append(f"Results were trimmed to the common window {window[0].date()} - {window[1].date()}: "
                   + ", ".join(trimmed) + ".")
    is_options = [r.execution == "next_bar_quote" for r in results]
    if any(is_options) and not all(is_options):
        out.append("Options results measure P&L against initial capital; short-option margin is not modelled, so "
                   "capital requirements are not comparable with fully funded equity positions.")
    return out


def compare(results: list[StandardResult], common_window: bool = True, bins: int = 20) -> dict:
    if not results:
        raise ValueError("nothing to compare")
    names = [r.name for r in results]
    if len(set(names)) != len(names):
        raise ValueError("results need distinct names")
    starts = [r.returns.index[0] for r in results if len(r.returns)]
    ends = [r.returns.index[-1] for r in results if len(r.returns)]
    if len(starts) != len(results):
        raise ValueError("a result has no returns")
    window = (max(starts), min(ends)) if common_window else (min(starts), max(ends))
    if window[0] >= window[1]:
        raise ValueError("the results do not overlap in time")
    capital = results[0].capital
    table, curves, drawdowns, monthly, dists = {}, {}, {}, {}, {}
    for r in results:
        rets = r.returns.loc[window[0]:window[1]]
        trades = r.trades
        if "entry_date" in trades and len(trades):
            trades = trades[(trades["entry_date"] >= window[0]) & (trades["entry_date"] <= window[1])]
        table[r.name] = compute_metrics(rets, trades, r.periods)
        curves[r.name] = capital * (1 + rets.fillna(0)).cumprod()
        drawdowns[r.name] = drawdown_series(rets)
        monthly[r.name] = monthly_returns(rets)
        tr = trades["return"].dropna().astype(float) if len(trades) and "return" in trades else pd.Series(dtype=float)
        if len(tr):
            counts, edges = np.histogram(tr, bins=min(bins, max(5, len(tr) // 2)))
            dists[r.name] = {"counts": counts.tolist(), "edges": edges.tolist(), "n": int(len(tr)),
                             "mean": float(tr.mean()), "median": float(tr.median())}
        else:
            dists[r.name] = {"counts": [], "edges": [], "n": 0, "mean": None, "median": None}
    return {"window": window, "metrics": table, "equity": curves, "drawdown": drawdowns, "monthly": monthly,
            "trade_distribution": dists, "disclosures": _disclosures(results, window), "capital": capital,
            "assumptions": {r.name: {"data_source": r.data_source, "timeframe": r.timeframe, "execution": r.execution,
                                     "costs": r.costs, "capital": r.capital, "instrument": r.instrument}
                            for r in results}}
