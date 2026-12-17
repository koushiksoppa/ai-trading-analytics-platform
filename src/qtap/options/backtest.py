"""Multi-leg index option backtester.

Timing (no look-ahead)
----------------------
* Decisions are made on bar t using only data available at t: the entry signal,
  contract selection (spot at t, expiries and strikes listed at t), and
  stop-loss / profit-target / time-exit checks (marks at t).
* Orders are executed at bar t+1 prices (the next observation in the chain), with
  the bid-ask/slippage fill model and statutory charges from ``CostModel``.
* Positions still open on the expiry date are cash-settled at intrinsic value on
  the underlying's closing price that day. If that observation is missing, the
  last earlier close is used and the trade is flagged ``settlement_estimated``.

Missing data
------------
* Entry: any leg without a quote at the execution bar -> the entry is skipped and logged.
* Mark-to-market: a missing quote keeps the last known price; ``stale_marks`` counts these.
* Exit: any leg without a quote -> the exit is retried on later bars and logged as
  delayed. If it is still not executed by expiry, the position is settled.
"""

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from qtap.analytics.risk import drawdown_series, performance_summary
from qtap.options.contracts import ContractRegistry, default_registry, round_to_strike
from qtap.options.costs import CostModel
from qtap.options.data import ChainProvider
from qtap.options.strategies import STRATEGY_LABELS, build_strategy, strategy_strikes


@dataclass
class OptionsBacktestConfig:
    strategy: str = "long_straddle"
    offset: int | None = None           # strike steps from ATM (template default if None)
    width: int | None = None            # spread width in strike steps
    expiry_kind: str = "nearest"        # nearest | monthly
    min_days_to_expiry: int = 2         # calendar days between entry decision and expiry
    exit_days_before_expiry: int = 0    # 0 = hold to expiry settlement
    stop_loss_pct: float | None = None  # exit if loss >= pct of entry premium (|net premium|)
    profit_target_pct: float | None = None
    sizing: str = "fixed"               # fixed | risk_pct
    lots: int = 1
    risk_pct: float = 2.0               # % of equity risked per trade (max-loss based) for risk_pct sizing
    initial_capital: float = 1_000_000.0
    entry_weekday: int | None = None    # 0=Mon..4=Fri; decision only on this weekday
    costs: CostModel = field(default_factory=CostModel)


@dataclass
class _Position:
    legs: list            # dicts: option_type, strike, side, qty, entry_fill
    expiry: object
    entry_ts: pd.Timestamp
    lots: int
    lot_size: int
    entry_premium_rupees: float   # + received / - paid (fills, before charges)
    max_loss_rupees: float
    charges: float = 0.0
    marks: dict = field(default_factory=dict)
    stale_marks: int = 0
    pending_exit: str | None = None
    exit_decided_ts: pd.Timestamp | None = None
    delayed_exit_bars: int = 0


class OptionsBacktester:
    def __init__(self, chain: ChainProvider, config: OptionsBacktestConfig,
                 registry: ContractRegistry | None = None, entry_signal: pd.Series | None = None):
        self.chain, self.cfg = chain, config
        self.registry = registry or default_registry()
        self.entry_signal = entry_signal
        if config.strategy not in STRATEGY_LABELS:
            raise ValueError(f"unknown strategy {config.strategy!r}")
        if config.sizing not in ("fixed", "risk_pct"):
            raise ValueError("sizing must be 'fixed' or 'risk_pct'")
        if config.lots < 1 or config.initial_capital <= 0:
            raise ValueError("lots must be >= 1 and initial_capital > 0")

    # ------------------------------------------------------------------ helpers
    def _signal(self, ts) -> bool:
        if self.cfg.entry_weekday is not None and ts.weekday() != self.cfg.entry_weekday:
            return False
        if self.entry_signal is None:
            return True
        v = self.entry_signal.get(ts, False)
        return bool(v) and not (isinstance(v, float) and math.isnan(v))

    def _select(self, ts):
        """Contracts for a new position, chosen with information at ts only."""
        spot = self.chain.underlying_price(ts)
        if spot is None:
            return None, "no underlying price at decision bar"
        listed = [e for e in self.chain.expiries(ts)
                  if (pd.Timestamp(e) - ts.normalize()).days >= self.cfg.min_days_to_expiry]
        if self.cfg.expiry_kind == "monthly":
            listed = [e for e in listed if e == self.registry.monthly_expiry(self.chain.underlying, e.year, e.month)]
        if not listed:
            return None, "no eligible expiry listed"
        expiry = listed[0]
        rule = self.registry.rule(self.chain.underlying, ts)
        strikes = self.chain.strikes(ts, expiry)
        if not strikes:
            return None, "no strikes listed"
        atm = min(strikes, key=lambda k: (abs(k - spot), k)) if strikes else round_to_strike(spot, rule.strike_step)
        legs = strategy_strikes(self.cfg.strategy, atm, rule.strike_step, self.cfg.offset, self.cfg.width)
        missing = [k for _, _, k in legs if k not in strikes]
        if missing:
            return None, f"strikes not listed: {missing}"
        return {"expiry": expiry, "legs": legs, "spot": spot, "atm": atm, "rule": rule}, None

    def _quotes(self, ts, expiry, legs):
        qs = [self.chain.quote(ts, expiry, k, t) for t, _, k in legs]
        return None if any(q is None for q in qs) else qs

    # ------------------------------------------------------------------ main loop
    def run(self) -> dict:
        cfg, costs = self.cfg, self.cfg.costs
        ts_index = self.chain.timestamps()
        if len(ts_index) < 3:
            raise ValueError("not enough observations to backtest")
        cash = cfg.initial_capital
        pos: _Position | None = None
        pending_entry = None          # selection decided at t, executed at t+1
        equity, trades, skipped = {}, [], []

        def settle(p: _Position, ts, reason):
            nonlocal cash
            expiry_ts = pd.Timestamp(p.expiry)
            spot = self.chain.underlying_price(expiry_ts)
            estimated = spot is None
            if estimated:
                prior = self.chain.underlying_series().loc[:expiry_ts]
                spot = float(prior.iloc[-1]) if len(prior) else None
            if spot is None:
                raise ValueError("cannot settle: no underlying price at or before expiry")
            proceeds, charges = 0.0, 0.0
            for leg in p.legs:
                intrinsic = max(spot - leg["strike"], 0) if leg["option_type"] == "CALL" else max(leg["strike"] - spot, 0)
                proceeds += leg["side"] * intrinsic * leg["qty"]
                charges += costs.settlement_charges(leg["side"], intrinsic, leg["qty"])
                leg["exit_fill"] = intrinsic
            cash += proceeds - charges
            close_trade(p, ts, reason, proceeds, charges, {"settlement_price": spot, "settlement_estimated": estimated})

        def close_trade(p, ts, reason, proceeds, exit_charges, extra=None):
            gross = p.entry_premium_rupees + proceeds
            total_charges = p.charges + exit_charges
            trades.append({
                "entry_time": p.entry_ts, "exit_time": ts, "exit_reason": reason, "expiry": pd.Timestamp(p.expiry),
                "strategy": STRATEGY_LABELS[cfg.strategy], "lots": p.lots, "lot_size": p.lot_size,
                "legs": "; ".join(f"{'+' if l['side'] > 0 else '-'}{l['option_type'][0]} {l['strike']:g} "
                                  f"@{l['entry_fill']:.2f}->{l['exit_fill']:.2f}" for l in p.legs),
                "entry_premium_rupees": p.entry_premium_rupees, "gross_pnl": gross, "charges": total_charges,
                "net_pnl": gross - total_charges, "max_loss_rupees": p.max_loss_rupees,
                "stale_marks": p.stale_marks, "delayed_exit_bars": p.delayed_exit_bars,
                "data_source": self.chain.data_source, **(extra or {})})

        for i, ts in enumerate(ts_index):
            # ---- 1. execute orders decided on the previous bar (t-1 -> t)
            if pos is not None and pos.pending_exit and ts.date() <= pd.Timestamp(pos.expiry).date():
                qs = self._quotes(ts, pos.expiry, [(l["option_type"], l["side"], l["strike"]) for l in pos.legs])
                if qs is None:
                    pos.delayed_exit_bars += 1
                else:
                    proceeds, charges = 0.0, 0.0
                    for leg, q in zip(pos.legs, qs):
                        fill = costs.fill_price(-leg["side"], q["price"], q.get("bid"), q.get("ask"))
                        leg["exit_fill"] = fill
                        proceeds += leg["side"] * fill * leg["qty"]
                        charges += costs.order_charges(-leg["side"], fill, leg["qty"])["total"]
                    cash += proceeds - charges
                    close_trade(pos, ts, pos.pending_exit, proceeds, charges)
                    pos = None

            if pending_entry is not None and pos is None:
                sel, decided = pending_entry
                pending_entry = None
                qs = self._quotes(ts, sel["expiry"], sel["legs"])
                if ts.date() > pd.Timestamp(sel["expiry"]).date():
                    skipped.append({"decision_time": decided, "reason": "expiry passed before execution"})
                elif qs is None:
                    skipped.append({"decision_time": decided, "reason": "missing quote for a leg at execution bar"})
                else:
                    fills = [costs.fill_price(s, q["price"], q.get("bid"), q.get("ask"))
                             for (_, s, _), q in zip(sel["legs"], qs)]
                    lot_size = sel["rule"].lot_size
                    strat = build_strategy(cfg.strategy, [(t, s, k, f) for (t, s, k), f in zip(sel["legs"], fills)],
                                           lot_size, 1, sel["expiry"])
                    a = strat.analyze()
                    lots = cfg.lots
                    if cfg.sizing == "risk_pct":
                        if a["max_loss_unlimited"]:
                            skipped.append({"decision_time": decided, "reason": "risk sizing needs a defined max loss"})
                            lots = 0
                        else:
                            lots = int((cash * cfg.risk_pct / 100) // max(-a["max_loss_rupees"], 1e-9))
                            if lots < 1:
                                skipped.append({"decision_time": decided, "reason": "risk budget below one lot"})
                    debit = -a["net_premium_rupees"] * lots
                    if lots >= 1 and debit > cash:
                        skipped.append({"decision_time": decided, "reason": "insufficient cash for premium"})
                        lots = 0
                    if lots >= 1:
                        legs, charges, premium = [], 0.0, 0.0
                        for (t, s, k), f in zip(sel["legs"], fills):
                            qty = lots * lot_size
                            legs.append({"option_type": t, "side": s, "strike": k, "qty": qty, "entry_fill": f,
                                         "exit_fill": None})
                            premium += -s * f * qty
                            charges += costs.order_charges(s, f, qty)["total"]
                        cash += premium - charges
                        pos = _Position(legs, sel["expiry"], ts, lots, lot_size, premium,
                                        a["max_loss_rupees"] * lots, charges,
                                        marks={(l["strike"], l["option_type"]): l["entry_fill"] for l in legs})

            # ---- 2. expiry settlement
            if pos is not None and ts.date() >= pd.Timestamp(pos.expiry).date():
                settle(pos, ts, "expiry_settlement" if not pos.pending_exit else f"{pos.pending_exit} (settled)")
                pos = None

            # ---- 3. mark to market at t
            mtm = 0.0
            if pos is not None:
                for leg in pos.legs:
                    q = self.chain.quote(ts, pos.expiry, leg["strike"], leg["option_type"])
                    key = (leg["strike"], leg["option_type"])
                    if q is None:
                        pos.stale_marks += 1
                    else:
                        pos.marks[key] = q["price"]
                    mtm += leg["side"] * pos.marks[key] * leg["qty"]
            equity[ts] = cash + mtm

            # ---- 4. decisions at t (executed at t+1)
            if i == len(ts_index) - 1:
                break
            if pos is not None and not pos.pending_exit:
                unreal = pos.entry_premium_rupees + mtm
                basis = abs(pos.entry_premium_rupees)
                dte = (pd.Timestamp(pos.expiry) - ts.normalize()).days
                if cfg.stop_loss_pct is not None and basis > 0 and unreal <= -basis * cfg.stop_loss_pct / 100:
                    pos.pending_exit = "stop_loss"
                elif cfg.profit_target_pct is not None and basis > 0 and unreal >= basis * cfg.profit_target_pct / 100:
                    pos.pending_exit = "profit_target"
                elif cfg.exit_days_before_expiry > 0 and dte <= cfg.exit_days_before_expiry:
                    pos.pending_exit = "time_exit"
                if pos.pending_exit:
                    pos.exit_decided_ts = ts
            if pos is None and pending_entry is None and self._signal(ts):
                sel, why = self._select(ts)
                if sel is None:
                    skipped.append({"decision_time": ts, "reason": why})
                else:
                    pending_entry = (sel, ts)

        if pos is not None:   # still open at the end of the data: mark, do not invent an exit
            trades.append({"entry_time": pos.entry_ts, "exit_time": None, "exit_reason": "open_at_end_of_data",
                           "expiry": pd.Timestamp(pos.expiry), "strategy": STRATEGY_LABELS[cfg.strategy],
                           "lots": pos.lots, "lot_size": pos.lot_size, "legs": "", "entry_premium_rupees":
                           pos.entry_premium_rupees, "gross_pnl": np.nan, "charges": pos.charges, "net_pnl": np.nan,
                           "max_loss_rupees": pos.max_loss_rupees, "stale_marks": pos.stale_marks,
                           "delayed_exit_bars": 0, "data_source": self.chain.data_source})
        return self._results(pd.Series(equity, dtype=float), pd.DataFrame(trades), pd.DataFrame(skipped))

    def _results(self, equity: pd.Series, trades: pd.DataFrame, skipped: pd.DataFrame) -> dict:
        rets = equity.pct_change().dropna()
        closed = trades[trades["exit_reason"] != "open_at_end_of_data"] if not trades.empty else trades
        net = closed["net_pnl"] if not closed.empty else pd.Series(dtype=float)
        wins, losses = net[net > 0], net[net <= 0]
        stats = {
            "data_source": self.chain.data_source,
            "underlying": self.chain.underlying,
            "strategy": STRATEGY_LABELS[self.cfg.strategy],
            "start": equity.index[0].isoformat(), "end": equity.index[-1].isoformat(),
            "initial_capital": self.cfg.initial_capital, "final_equity": float(equity.iloc[-1]),
            "total_return": float(equity.iloc[-1] / self.cfg.initial_capital - 1),
            "n_trades": int(len(closed)), "n_skipped_entries": int(len(skipped)),
            "win_rate": float(len(wins) / len(net)) if len(net) else None,
            "avg_net_pnl": float(net.mean()) if len(net) else None,
            "avg_win": float(wins.mean()) if len(wins) else None,
            "avg_loss": float(losses.mean()) if len(losses) else None,
            "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else None,
            "total_charges": float(closed["charges"].sum()) if not closed.empty else 0.0,
            "total_gross_pnl": float(closed["gross_pnl"].sum()) if not closed.empty else 0.0,
            "trades_with_stale_marks": int((closed["stale_marks"] > 0).sum()) if not closed.empty else 0,
            "settlements_estimated": int(closed.get("settlement_estimated", pd.Series(dtype=bool)).fillna(False).sum())
            if not closed.empty else 0,
        }
        perf = performance_summary(rets) if len(rets) > 2 else pd.Series(dtype=float)
        return {"stats": stats, "performance": perf, "equity": equity, "drawdown": drawdown_series(rets),
                "trades": trades, "skipped": skipped,
                "config": {k: v for k, v in asdict(self.cfg).items() if k != "costs"},
                "costs": self.cfg.costs.describe(),
                "assumptions": [
                    "Decisions on bar t, execution at bar t+1 quotes (no look-ahead).",
                    "Expiring positions settle at intrinsic value on the underlying close of the expiry date.",
                    "Charges and spread/slippage per CostModel (illustrative, unverified rates).",
                    "Margin for short legs is not modelled; capital checks cover premium debits only.",
                    f"Data source: {self.chain.data_source}"
                    + (" - model prices, not NSE quotes." if self.chain.data_source == "SIMULATED" else "."),
                ]}
