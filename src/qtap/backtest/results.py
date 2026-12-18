"""Standard backtest result shared by equity, pairs and options backtests.

Every strategy, whatever engine produced it, is reduced to the same object so
the comparison engine can line results up and disclose incompatibilities
(data source, timeframe, period, execution model, capital, costs).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from qtap.analytics.risk import drawdown_series, performance_summary


@dataclass
class StandardResult:
    name: str
    returns: pd.Series                 # net periodic returns
    trades: pd.DataFrame               # entry_date, exit_date, side, return, pnl, exit_reason (where known)
    instrument: str
    data_source: str                   # e.g. "HISTORICAL (Yahoo daily)" or "SIMULATED (Black-Scholes)"
    timeframe: str = "daily"
    periods: int = 252
    capital: float = 1_000_000.0
    execution: str = "signal_close"
    costs: str = ""
    benchmark_returns: pd.Series | None = None
    benchmark_name: str | None = None
    notes: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    @property
    def equity(self) -> pd.Series:
        return self.capital * (1 + self.returns.fillna(0)).cumprod()

    @property
    def drawdown(self) -> pd.Series:
        return drawdown_series(self.returns)

    def metrics(self) -> dict:
        return compute_metrics(self.returns, self.trades, self.periods)


def compute_metrics(returns: pd.Series, trades: pd.DataFrame | None, periods: int = 252) -> dict:
    r = returns.dropna()
    perf = performance_summary(r, periods=periods) if len(r) > 2 else pd.Series(dtype=float)
    tr = trades if trades is not None and not trades.empty else pd.DataFrame(columns=["return"])
    closed = tr[tr["exit_date"].notna()] if "exit_date" in tr else tr
    rets = closed["return"].astype(float) if len(closed) else pd.Series(dtype=float)
    wins, losses = rets[rets > 0], rets[rets <= 0]
    gross_loss = -losses.sum()
    return {
        "Total Return": float((1 + r).prod() - 1) if len(r) else np.nan,
        "CAGR": perf.get("CAGR", np.nan), "Volatility": perf.get("Volatility", np.nan),
        "Sharpe": perf.get("Sharpe", np.nan), "Sortino": perf.get("Sortino", np.nan),
        "Max Drawdown": perf.get("Max Drawdown", np.nan), "Calmar": perf.get("Calmar", np.nan),
        "Win Rate": float(len(wins) / len(rets)) if len(rets) else np.nan,
        "Profit Factor": float(wins.sum() / gross_loss) if gross_loss > 0 else np.nan,
        "Trades": int(len(rets)),
        "Avg Trade": float(rets.mean()) if len(rets) else np.nan,
        "Exposure": float((r != 0).mean()) if len(r) else np.nan,
    }


def monthly_returns(returns: pd.Series) -> pd.DataFrame:
    """Calendar-month compounded returns as a Year x Month table."""
    r = returns.dropna()
    if r.empty:
        return pd.DataFrame()
    m = (1 + r).groupby([r.index.year, r.index.month]).prod() - 1
    table = m.unstack(level=1)
    table.index.name, table.columns.name = "Year", "Month"
    table["Year"] = (1 + table.fillna(0)).prod(axis=1) - 1
    return table
