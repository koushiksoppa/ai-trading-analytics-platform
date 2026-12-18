"""Vectorised, cost-aware portfolio backtester.

Conventions
-----------
* ``weights`` are *target* portfolio weights decided with information up
  to and including the close of day t.
* They are executed with a configurable lag (default 1 bar), i.e. the
  position held over day t+1 is the decision made at close t. This removes
  look-ahead bias by construction.
* Transaction costs are charged on traded notional:
  ``turnover_t * (commission + slippage) / 1e4``.
* Between rebalances weights drift with prices (buy-and-hold), so turnover
  reflects what a real portfolio would actually trade.
* Optionally, uninvested capital (1 - net exposure) earns ``cash_rate``,
  which matters when comparing market-timing strategies to buy & hold.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from qtap.analytics.risk import performance_summary, equity_curve
from qtap.config import COMMISSION_BPS, SLIPPAGE_BPS


@dataclass
class BacktestResult:
    returns: pd.Series
    gross_returns: pd.Series
    weights: pd.DataFrame
    turnover: pd.Series
    costs: pd.Series
    name: str = "strategy"
    meta: dict = field(default_factory=dict)

    @property
    def equity(self):
        return equity_curve(self.returns)

    def summary(self, benchmark_returns=None, periods=252):
        stats = performance_summary(self.returns, benchmark_returns, name=self.name, periods=periods)
        stats["Ann. Turnover"] = self.turnover.mean() * periods
        stats["Ann. Cost Drag"] = self.costs.mean() * periods
        return stats


def run_backtest(weights, prices, commission_bps=COMMISSION_BPS,
                 slippage_bps=SLIPPAGE_BPS, lag=1, rebalance_mask=None,
                 cash_rate=0.0, name="strategy") -> BacktestResult:
    """Simulate a portfolio given target weights and close prices.

    Parameters
    ----------
    weights : DataFrame (date x asset) of target weights. NaN = no view (0).
    prices : DataFrame of close prices aligned to ``weights``.
    rebalance_mask : optional boolean Series; on False days the portfolio
        is left to drift instead of being reset to target.
    """
    prices = prices.loc[:, weights.columns]
    asset_rets = prices.pct_change().fillna(0.0)
    targets = weights.reindex(asset_rets.index).ffill().fillna(0.0).shift(lag).fillna(0.0)

    if rebalance_mask is None:
        rebalance_days = targets.diff().fillna(targets).abs().sum(axis=1) > 1e-12
    else:
        rebalance_days = rebalance_mask.reindex(asset_rets.index).fillna(False).shift(lag).fillna(False)
        rebalance_days = rebalance_days.astype(bool)

    tgt = targets.to_numpy()
    r = asset_rets.to_numpy()
    n_days, n_assets = tgt.shape

    held = np.zeros(n_assets)
    held_hist = np.zeros_like(tgt)
    turnover = np.zeros(n_days)
    gross = np.zeros(n_days)
    reb = rebalance_days.to_numpy()

    for t in range(n_days):
        if reb[t]:
            turnover[t] = np.abs(tgt[t] - held).sum()
            held = tgt[t].copy()
        held_hist[t] = held
        gross[t] = held @ r[t] + max(0.0, 1.0 - held.sum()) * cash_rate / 252
        # drift weights with realised returns (keeps gross leverage honest)
        denom = 1.0 + gross[t]
        if denom > 0:
            held = held * (1.0 + r[t]) / denom

    idx = asset_rets.index
    turnover_s = pd.Series(turnover, idx)
    costs = turnover_s * (commission_bps + slippage_bps) / 1e4
    gross_s = pd.Series(gross, idx)
    net = gross_s - costs

    first = np.argmax(np.abs(held_hist).sum(axis=1) > 0) if held_hist.any() else 0
    sl = slice(idx[first], None)

    return BacktestResult(
        returns=net.loc[sl].rename(name),
        gross_returns=gross_s.loc[sl],
        weights=pd.DataFrame(held_hist, idx, weights.columns).loc[sl],
        turnover=turnover_s.loc[sl],
        costs=costs.loc[sl],
        name=name,
    )


def rebalance_dates(index, freq="W-FRI"):
    """Last available trading day of each period, as a boolean mask."""
    s = pd.Series(index, index=index)
    last = s.groupby(pd.Grouper(freq=freq)).last().dropna()
    return pd.Series(index.isin(last.values), index=index)


def signal_to_weights(signal, rebalance_mask=None):
    """Hold the target weights fixed between rebalance dates."""
    if rebalance_mask is None:
        return signal
    return signal.where(rebalance_mask, np.nan).ffill()
