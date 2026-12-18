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

Execution models (signal timing vs fill timing)
-----------------------------------------------
* ``signal_close`` (default, unchanged): a target decided at the close of bar
  t is filled at that close. It earns returns from bar t+1 onwards. This
  assumes a market-on-close order placed just before the close.
* ``next_open``: the same decision is filled at the **open** of bar t+1. The
  previous position carries the overnight move (close t -> open t+1); the new
  position earns open t+1 -> close t+1. Costs are charged on the turnover at the
  open. If an open price is missing on a fill bar, the fill is deferred to the
  next bar with an open (counted in ``meta['deferred_fills']``), never invented.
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


EXECUTION_MODELS = ("signal_close", "next_open")


def run_backtest(weights, prices, commission_bps=COMMISSION_BPS,
                 slippage_bps=SLIPPAGE_BPS, lag=1, rebalance_mask=None,
                 cash_rate=0.0, name="strategy", execution="signal_close",
                 open_prices=None) -> BacktestResult:
    """Simulate a portfolio given target weights and close prices.

    Parameters
    ----------
    weights : DataFrame (date x asset) of target weights. NaN = no view (0).
    prices : DataFrame of close prices aligned to ``weights``.
    rebalance_mask : optional boolean Series; on False days the portfolio
        is left to drift instead of being reset to target.
    execution : 'signal_close' (default) or 'next_open' (needs ``open_prices``).
    """
    if execution not in EXECUTION_MODELS:
        raise ValueError(f"execution must be one of {EXECUTION_MODELS}")
    if execution == "next_open":
        if open_prices is None:
            raise ValueError("next_open execution needs open prices")
        return _run_next_open(weights, prices, open_prices, commission_bps, slippage_bps, lag,
                              rebalance_mask, cash_rate, name)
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
        meta={"execution": "signal_close", "deferred_fills": 0},
    )


def _targets_and_rebalance(weights, index, lag, rebalance_mask):
    targets = weights.reindex(index).ffill().fillna(0.0).shift(lag).fillna(0.0)
    if rebalance_mask is None:
        reb = targets.diff().fillna(targets).abs().sum(axis=1) > 1e-12
    else:
        reb = rebalance_mask.reindex(index).fillna(False).shift(lag).fillna(False).astype(bool)
    return targets, reb


def _run_next_open(weights, prices, open_prices, commission_bps, slippage_bps, lag, rebalance_mask,
                   cash_rate, name) -> BacktestResult:
    """Fill each decision at the next bar's open (see module docstring)."""
    cols = list(weights.columns)
    close = prices.loc[:, cols]
    opn = open_prices.reindex(index=close.index, columns=cols)
    prev_close = close.shift(1)
    r_on = (opn / prev_close - 1)        # overnight: previous close -> open
    r_id = (close / opn - 1)             # intraday: open -> close
    r_full = close.pct_change()
    targets, reb = _targets_and_rebalance(weights, close.index, lag, rebalance_mask)

    tgt = targets.to_numpy()
    n_days, n_assets = tgt.shape
    ron, rid, rfull = r_on.to_numpy(), r_id.to_numpy(), r_full.fillna(0.0).to_numpy()
    open_ok = ~np.isnan(opn.to_numpy())
    reb_arr = reb.to_numpy()

    held = np.zeros(n_assets)
    held_hist = np.zeros_like(tgt)
    turnover = np.zeros(n_days)
    gross = np.zeros(n_days)
    pending = False
    deferred = 0
    daily_cash = cash_rate / 252

    for t in range(n_days):
        wants_trade = reb_arr[t] or pending
        can_fill = wants_trade and open_ok[t][np.abs(tgt[t] - held) > 1e-12].all() and t > 0
        if wants_trade and not can_fill:
            if t > 0:
                deferred += 1
            pending = True
            # no fill: the held position earns the full close-to-close return
            g = held @ rfull[t] + max(0.0, 1.0 - held.sum()) * daily_cash
            held_hist[t] = held
        elif can_fill:
            pending = False
            on = np.nan_to_num(ron[t])
            g_on = held @ on
            drifted = held * (1 + on) / (1 + g_on) if 1 + g_on > 0 else held
            turnover[t] = np.abs(tgt[t] - drifted).sum() * (1 + g_on)
            held = tgt[t].copy()
            g_id = held @ np.nan_to_num(rid[t]) + max(0.0, 1.0 - held.sum()) * daily_cash
            g = (1 + g_on) * (1 + g_id) - 1
            held_hist[t] = held
            r_today = np.nan_to_num(rid[t])
            denom = 1 + g_id
            held = held * (1 + r_today) / denom if denom > 0 else held
            gross[t] = g
            continue
        else:
            g = held @ rfull[t] + max(0.0, 1.0 - held.sum()) * daily_cash
            held_hist[t] = held
        gross[t] = g
        denom = 1.0 + g
        if denom > 0:
            held = held * (1.0 + rfull[t]) / denom

    idx = close.index
    turnover_s = pd.Series(turnover, idx)
    costs = turnover_s * (commission_bps + slippage_bps) / 1e4
    gross_s = pd.Series(gross, idx)
    net = gross_s - costs
    first = np.argmax(np.abs(held_hist).sum(axis=1) > 0) if held_hist.any() else 0
    sl = slice(idx[first], None)
    return BacktestResult(
        returns=net.loc[sl].rename(name), gross_returns=gross_s.loc[sl],
        weights=pd.DataFrame(held_hist, idx, cols).loc[sl], turnover=turnover_s.loc[sl],
        costs=costs.loc[sl], name=name, meta={"execution": "next_open", "deferred_fills": deferred},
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
