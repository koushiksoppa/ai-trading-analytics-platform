"""Backtest a rule strategy through the standard engine.

decided position (signals at each close)
  -> sizing (fixed fraction of capital, or volatility target)
  -> run_backtest (execution model: signal-close default, or next-bar open)
  -> StandardResult with trades labelled by exit reason
"""

import numpy as np
import pandas as pd

from qtap.backtest.engine import run_backtest
from qtap.backtest.research import extract_trades, size_positions
from qtap.backtest.results import StandardResult
from qtap.signals.strategies import EQUITY_STRATEGIES, generate

SIZING = ("fixed_fraction", "vol_target")


def apply_sizing(position: pd.Series, close: pd.Series, sizing="fixed_fraction", position_pct=100.0,
                 target_vol=15.0, vol_window=21, max_leverage=1.0) -> pd.Series:
    if sizing == "fixed_fraction":
        if not 0 < position_pct <= 100:
            raise ValueError("position size must be between 0 and 100% of capital")
        return position * position_pct / 100
    if sizing == "vol_target":
        if not 0 < target_vol <= 100 or not 0 < max_leverage <= 3:
            raise ValueError("target volatility must be in (0, 100]% and leverage in (0, 3]")
        return size_positions(position, close, "vol_target", target_vol=target_vol / 100,
                              vol_window=vol_window, max_leverage=max_leverage)
    raise ValueError(f"sizing must be one of {SIZING}")


def run_rule_backtest(bars: pd.DataFrame, key: str, params: dict | None = None, *, instrument="asset",
                      sizing: str | None = None, sizing_kw: dict | None = None, capital=1_000_000.0,
                      commission_bps=3.0, slippage_bps=5.0, execution="signal_close", periods=252,
                      timeframe="daily", name=None, data_source="HISTORICAL") -> tuple[StandardResult, object]:
    sig = generate(key, bars, params or {})
    close = bars["Close"].rename(instrument)
    sizing = sizing or EQUITY_STRATEGIES[key].sizing_default
    weights = apply_sizing(sig.position, close, sizing, **(sizing_kw or {})).to_frame(instrument)
    res = run_backtest(weights, close.to_frame(instrument), commission_bps=commission_bps,
                       slippage_bps=slippage_bps, name=name or EQUITY_STRATEGIES[key].name, execution=execution,
                       open_prices=bars[["Open"]].rename(columns={"Open": instrument}) if "Open" in bars else None)
    trades = extract_trades(res)
    exits = [e for e in sig.events if e["reason"] != "entry_signal"]
    trades["exit_reason"] = [exits[i]["reason"] if i < len(exits) else "open" for i in range(len(trades))]
    if len(trades) and trades["exit_date"].iloc[-1] == res.returns.index[-1]:
        trades.loc[trades.index[-1], "exit_reason"] = "open"      # still held when the data ends
    trades["pnl"] = trades["return"] * capital
    trades.loc[trades["exit_reason"] == "open", "exit_date"] = pd.NaT
    bench = close.pct_change().reindex(res.returns.index)
    out = StandardResult(
        name=name or EQUITY_STRATEGIES[key].name, returns=res.returns, trades=trades, instrument=instrument,
        data_source=data_source, timeframe=timeframe, periods=periods, capital=capital, execution=execution,
        costs=f"{commission_bps + slippage_bps:g} bps per unit turnover", benchmark_returns=bench,
        benchmark_name=f"Buy & hold {instrument}", notes=list(sig.notes),
        extra={"deferred_fills": res.meta.get("deferred_fills", 0), "sizing": sizing,
               "turnover_per_year": float(res.turnover.mean() * periods) if len(res.turnover) else np.nan})
    return out, sig
