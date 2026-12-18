"""Multi-leg index option backtester.

Timing (no look-ahead)
----------------------
* Decisions are made on bar t using only data available at t: the entry signal,
  entry filters (premium, ATM implied volatility and its rank over *past* bars),
  contract selection (spot at t, expiries and strikes listed at t), and
  stop-loss / profit-target / time-exit checks (marks at t).
* Orders are executed at bar t+1 prices (the next observation in the chain), with
  the bid-ask/slippage fill model and statutory charges from ``CostModel``.
* Daily data: positions still open on the expiry date are cash-settled at
  intrinsic value on the underlying's close that day. Intraday data: settlement
  happens at the 15:30 IST expiry, using the last underlying price at or before it.
  If that observation is missing, the last earlier price is used and the trade is
  flagged ``settlement_estimated``.
* Multi-expiry strategies (calendars, diagonals): at the front expiry the front
  legs settle at intrinsic value and the back legs are sold/bought back at their
  quote (fill model). If a back-leg quote is missing, its last mark is used and
  flagged ``back_leg_estimated``.
* Intraday research templates (``entry_time`` / ``exit_time``, 0DTE) require
  timestamped intraday chain data. Bars outside the 09:15-15:30 IST session are
  ignored.

Missing data
------------
* Entry: any leg without a quote at the execution bar -> the entry is skipped and logged.
* Mark-to-market: a missing quote keeps the last known price; ``stale_marks`` counts these.
* Exit: any leg without a quote -> the exit is retried on later bars and logged as
  delayed. If it is still not executed by expiry, the position is settled.
"""

import math
from dataclasses import asdict, dataclass, field
from datetime import time

import numpy as np
import pandas as pd

from qtap.analytics.risk import drawdown_series, performance_summary
from qtap.options import pricing
from qtap.options.contracts import ContractRegistry, default_registry
from qtap.options.costs import CostModel
from qtap.options.data import ChainProvider
from qtap.options.strategies import STRATEGY_LABELS, build_strategy, requirements, strategy_legs

SESSION_OPEN, SESSION_CLOSE = time(9, 15), time(15, 30)


def _parse_time(v) -> time | None:
    if v in (None, ""):
        return None
    if isinstance(v, time):
        return v
    h, m = str(v).split(":")[:2]
    t = time(int(h), int(m))
    if not SESSION_OPEN <= t <= SESSION_CLOSE:
        raise ValueError(f"{v} is outside the NSE session 09:15-15:30 IST")
    return t


@dataclass
class OptionsBacktestConfig:
    strategy: str = "long_straddle"
    offset: int | None = None           # strike steps from ATM (template default if None)
    width: int | None = None            # spread width in strike steps
    expiry_kind: str = "nearest"        # nearest | monthly | target_dte
    target_dte: int = 45                # for expiry_kind = target_dte: expiry closest to this many days
    min_days_to_expiry: int = 2         # calendar days between entry decision and expiry
    back_min_gap_days: int = 5          # multi-expiry: back expiry at least this many days after the front
    exit_days_before_expiry: int = 0    # 0 = hold to expiry settlement
    stop_loss_pct: float | None = None  # exit if loss >= pct of entry premium (|net premium|)
    profit_target_pct: float | None = None
    sizing: str = "fixed"               # fixed | risk_pct
    lots: int = 1
    risk_pct: float = 2.0               # % of equity risked per trade (max-loss based) for risk_pct sizing
    initial_capital: float = 1_000_000.0
    entry_weekday: int | None = None    # 0=Mon..4=Fri; decision only on this weekday
    min_premium_points: float | None = None   # require |net premium| per unit >= this at the decision bar
    iv_min: float | None = None         # ATM implied vol (decimal) at decision >= iv_min
    iv_max: float | None = None
    iv_rank_min: float | None = None    # percentile (0-100) of ATM IV vs the trailing iv_lookback decisions
    iv_rank_max: float | None = None
    iv_lookback: int = 252
    entry_time: str | None = None       # intraday only, "HH:MM" IST: first bar at/after this time each day
    exit_time: str | None = None        # intraday only: exit decision at the first bar at/after this time
    expiry_day_only: bool = False       # 0DTE: enter only on the expiry date of the selected expiry
    costs: CostModel = field(default_factory=CostModel)


@dataclass
class _Position:
    legs: list            # dicts: option_type, strike, side, qty, expiry, slot, entry_fill
    expiry: object        # front expiry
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
        if config.expiry_kind not in ("nearest", "monthly", "target_dte"):
            raise ValueError("expiry_kind must be nearest, monthly or target_dte")
        self.req = requirements(config.strategy)
        if self.req["underlying_leg"]:
            raise ValueError(f"{STRATEGY_LABELS[config.strategy]} has an underlying (futures/ETF) leg; backtesting it "
                             "needs futures or ETF price history and a futures cost model, which are not available. "
                             "Payoff analysis is available.")
        ts = chain.timestamps()
        self.intraday = len(ts) > 1 and bool((ts != ts.normalize()).any())
        self.entry_time, self.exit_time = _parse_time(config.entry_time), _parse_time(config.exit_time)
        if (self.entry_time or self.exit_time) and not self.intraday:
            raise ValueError("entry/exit times need timestamped intraday option-chain data; this chain has daily "
                             "observations only")
        self._iv_history: list[float] = []

    # ------------------------------------------------------------------ helpers
    def _in_session(self, ts) -> bool:
        return (not self.intraday) or SESSION_OPEN <= ts.time() <= SESSION_CLOSE

    def _expired(self, ts, expiry) -> bool:
        e = pd.Timestamp(expiry).date()
        if not self.intraday:
            return ts.date() >= e
        return ts.date() > e or (ts.date() == e and ts.time() >= SESSION_CLOSE)

    def _signal(self, ts) -> bool:
        if self.cfg.entry_weekday is not None and ts.weekday() != self.cfg.entry_weekday:
            return False
        if self.entry_time is not None and ts.time() < self.entry_time:
            return False
        if self.entry_signal is None:
            return True
        v = self.entry_signal.get(ts, False)
        return bool(v) and not (isinstance(v, float) and math.isnan(v))

    def _atm_iv(self, ts, expiry) -> float | None:
        spot, strikes = self.chain.underlying_price(ts), self.chain.strikes(ts, expiry)
        T = pricing.time_to_expiry(ts, expiry)
        if spot is None or not strikes or T <= 0:
            return None
        k = min(strikes, key=lambda s: abs(s - spot))
        vols = []
        for t in ("CALL", "PUT"):
            q = self.chain.quote(ts, expiry, k, t)
            if q is None:
                continue
            iv = q.get("iv")
            if iv is None or (isinstance(iv, float) and math.isnan(iv)):
                try:
                    iv = pricing.implied_volatility(t, q["price"], spot, k, T)
                except pricing.ImpliedVolError:
                    continue
            vols.append(float(iv))
        return float(np.mean(vols)) if vols else None

    def _pick_expiry(self, ts):
        listed = [e for e in self.chain.expiries(ts)
                  if (pd.Timestamp(e) - ts.normalize()).days >= self.cfg.min_days_to_expiry]
        if self.cfg.expiry_day_only:
            listed = [e for e in self.chain.expiries(ts) if pd.Timestamp(e).date() == ts.date()]
        if self.cfg.expiry_kind == "monthly":
            listed = [e for e in listed if e == self.registry.monthly_expiry(self.chain.underlying, e.year, e.month)]
        if not listed:
            return None
        if self.cfg.expiry_kind == "target_dte":
            return min(listed, key=lambda e: abs((pd.Timestamp(e) - ts.normalize()).days - self.cfg.target_dte))
        return listed[0]

    def _select(self, ts):
        """Contracts for a new position, chosen with information at ts only."""
        spot = self.chain.underlying_price(ts)
        if spot is None:
            return None, "no underlying price at decision bar"
        expiry = self._pick_expiry(ts)
        if expiry is None:
            return None, "no eligible expiry listed" + (" (expiry-day-only entries)" if self.cfg.expiry_day_only else "")
        back = None
        if self.req["multi_expiry"]:
            back = next((e for e in self.chain.expiries(ts)
                         if (pd.Timestamp(e) - pd.Timestamp(expiry)).days >= self.cfg.back_min_gap_days), None)
            if back is None:
                return None, "no back-month expiry listed"
        rule = self.registry.rule(self.chain.underlying, ts)
        strikes = self.chain.strikes(ts, expiry)
        if not strikes:
            return None, "no strikes listed"
        atm = min(strikes, key=lambda k: (abs(k - spot), k))
        legs = []
        for leg in strategy_legs(self.cfg.strategy, atm, rule.strike_step, self.cfg.offset, self.cfg.width):
            exp = back if leg["slot"] == "back" else expiry
            if leg["strike"] not in self.chain.strikes(ts, exp):
                return None, f"strike {leg['strike']:g} not listed for {pd.Timestamp(exp).date()}"
            legs.append({**leg, "expiry": exp})
        # entry filters, evaluated on data known at ts
        if self.cfg.min_premium_points is not None:
            qs = self._quotes(ts, legs)
            if qs is None:
                return None, "missing quote at decision bar (premium filter)"
            net = sum(-l["side"] * l["ratio"] * q["price"] for l, q in zip(legs, qs))
            if abs(net) < self.cfg.min_premium_points:
                return None, f"premium filter: |net premium| {abs(net):.2f} < {self.cfg.min_premium_points:g}"
        if any(v is not None for v in (self.cfg.iv_min, self.cfg.iv_max, self.cfg.iv_rank_min, self.cfg.iv_rank_max)):
            iv = self._atm_iv(ts, expiry)
            if iv is None:
                return None, "ATM implied volatility unavailable (IV filter)"
            hist = self._iv_history[-self.cfg.iv_lookback:]
            if self.cfg.iv_min is not None and iv < self.cfg.iv_min:
                return None, f"IV filter: ATM IV {iv:.1%} below {self.cfg.iv_min:.1%}"
            if self.cfg.iv_max is not None and iv > self.cfg.iv_max:
                return None, f"IV filter: ATM IV {iv:.1%} above {self.cfg.iv_max:.1%}"
            if self.cfg.iv_rank_min is not None or self.cfg.iv_rank_max is not None:
                if len(hist) < 20:
                    return None, "IV rank filter: fewer than 20 past observations"
                rank = 100 * float(np.mean(np.array(hist) <= iv))
                if self.cfg.iv_rank_min is not None and rank < self.cfg.iv_rank_min:
                    return None, f"IV rank {rank:.0f} below {self.cfg.iv_rank_min:g}"
                if self.cfg.iv_rank_max is not None and rank > self.cfg.iv_rank_max:
                    return None, f"IV rank {rank:.0f} above {self.cfg.iv_rank_max:g}"
        return {"expiry": expiry, "back": back, "legs": legs, "spot": spot, "atm": atm, "rule": rule}, None

    def _quotes(self, ts, legs):
        qs = [self.chain.quote(ts, l["expiry"], l["strike"], l["type"] if "type" in l else l["option_type"])
              for l in legs]
        return None if any(q is None for q in qs) else qs

    def _record_iv(self, ts):
        exps = [e for e in self.chain.expiries(ts) if (pd.Timestamp(e) - ts.normalize()).days >= 1]
        if exps:
            iv = self._atm_iv(ts, exps[0])
            if iv is not None:
                self._iv_history.append(iv)

    def _settlement_spot(self, expiry):
        e = pd.Timestamp(expiry)
        series = self.chain.underlying_series()
        if self.intraday:
            day = series[(series.index.normalize() == e.normalize())
                         & (series.index <= e.normalize() + pd.Timedelta(hours=15, minutes=30))]
            if len(day):
                return float(day.iloc[-1]), False
        else:
            v = self.chain.underlying_price(e)
            if v is not None:
                return float(v), False
        prior = series.loc[:e + pd.Timedelta(hours=15, minutes=30)]
        if not len(prior):
            raise ValueError("cannot settle: no underlying price at or before expiry")
        return float(prior.iloc[-1]), True

    # ------------------------------------------------------------------ main loop
    def run(self) -> dict:
        cfg, costs = self.cfg, self.cfg.costs
        ts_index = pd.DatetimeIndex([t for t in self.chain.timestamps() if self._in_session(t)])
        if len(ts_index) < 3:
            raise ValueError("not enough observations to backtest")
        track_iv = any(v is not None for v in (cfg.iv_rank_min, cfg.iv_rank_max))
        cash = cfg.initial_capital
        pos: _Position | None = None
        pending_entry = None          # selection decided at t, executed at t+1
        equity, trades, skipped = {}, [], []

        def leg_text(l):
            tag = "/B" if l["slot"] == "back" else ""
            return (f"{'+' if l['side'] > 0 else '-'}{l['option_type'][0]} {l['strike']:g}{tag}"
                    f"{'' if l['ratio'] == 1 else ' x' + str(l['ratio'])} @{l['entry_fill']:.2f}->{l['exit_fill']:.2f}")

        def close_trade(p, ts, reason, proceeds, exit_charges, extra=None):
            gross = p.entry_premium_rupees + proceeds
            total_charges = p.charges + exit_charges
            trades.append({
                "entry_time": p.entry_ts, "exit_time": ts, "exit_reason": reason, "expiry": pd.Timestamp(p.expiry),
                "strategy": STRATEGY_LABELS[cfg.strategy], "lots": p.lots, "lot_size": p.lot_size,
                "legs": "; ".join(leg_text(l) for l in p.legs),
                "entry_premium_rupees": p.entry_premium_rupees, "gross_pnl": gross, "charges": total_charges,
                "net_pnl": gross - total_charges, "max_loss_rupees": p.max_loss_rupees,
                "stale_marks": p.stale_marks, "delayed_exit_bars": p.delayed_exit_bars,
                "data_source": self.chain.data_source, **(extra or {})})

        def settle(p: _Position, ts, reason):
            nonlocal cash
            spot, estimated = self._settlement_spot(p.expiry)
            proceeds, charges, back_estimated = 0.0, 0.0, False
            for leg in p.legs:
                if leg["slot"] == "back" and not self._expired(ts, leg["expiry"]):
                    q = self.chain.quote(ts, leg["expiry"], leg["strike"], leg["option_type"])
                    if q is None:
                        price, back_estimated = p.marks[(leg["strike"], leg["option_type"], leg["slot"])], True
                        fill = price
                    else:
                        fill = costs.fill_price(-leg["side"], q["price"], q.get("bid"), q.get("ask"))
                    charges += costs.order_charges(-leg["side"], fill, leg["qty"])["total"]
                    leg["exit_fill"] = fill
                    proceeds += leg["side"] * fill * leg["qty"]
                    continue
                k = leg["strike"]
                intrinsic = max(spot - k, 0) if leg["option_type"] == "CALL" else max(k - spot, 0)
                proceeds += leg["side"] * intrinsic * leg["qty"]
                charges += costs.settlement_charges(leg["side"], intrinsic, leg["qty"])
                leg["exit_fill"] = intrinsic
            cash += proceeds - charges
            extra = {"settlement_price": spot, "settlement_estimated": estimated}
            if self.req["multi_expiry"]:
                extra["back_leg_estimated"] = back_estimated
            close_trade(p, ts, reason, proceeds, charges, extra)

        for i, ts in enumerate(ts_index):
            # ---- 1. execute orders decided on the previous bar (t-1 -> t)
            if pos is not None and pos.pending_exit and not self._expired(ts, pos.expiry):
                qs = self._quotes(ts, pos.legs)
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
                qs = self._quotes(ts, sel["legs"])
                if self._expired(ts, sel["expiry"]):
                    skipped.append({"decision_time": decided, "reason": "expiry passed before execution"})
                elif qs is None:
                    skipped.append({"decision_time": decided, "reason": "missing quote for a leg at execution bar"})
                else:
                    fills = [costs.fill_price(l["side"], q["price"], q.get("bid"), q.get("ask"))
                             for l, q in zip(sel["legs"], qs)]
                    lot_size = sel["rule"].lot_size
                    strat = build_strategy(cfg.strategy, [(l["type"], l["side"], l["strike"], f, l["ratio"], l["slot"])
                                                          for l, f in zip(sel["legs"], fills)],
                                           lot_size, 1, sel["expiry"])
                    if strat.multi_expiry:
                        T_gap = max(pricing.time_to_expiry(sel["expiry"], sel["back"]), 1 / 365)
                        a = strat.analyze_multi_expiry(T_gap, self._atm_iv(ts, sel["back"]) or 0.15, sel["spot"])
                        a["max_loss_unlimited"] = False
                    else:
                        a = strat.analyze()
                    lots = cfg.lots
                    if cfg.sizing == "risk_pct":
                        if a["max_loss_unlimited"] or a.get("model_dependent"):
                            skipped.append({"decision_time": decided,
                                            "reason": "risk sizing needs an exactly defined max loss"})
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
                        for l, f in zip(sel["legs"], fills):
                            qty = lots * l["ratio"] * lot_size
                            legs.append({"option_type": l["type"], "side": l["side"], "strike": l["strike"],
                                         "qty": qty, "ratio": l["ratio"], "slot": l["slot"], "expiry": l["expiry"],
                                         "entry_fill": f, "exit_fill": None})
                            premium += -l["side"] * f * qty
                            charges += costs.order_charges(l["side"], f, qty)["total"]
                        cash += premium - charges
                        max_loss = a["max_loss_rupees"] * lots if not a["max_loss_unlimited"] else -math.inf
                        pos = _Position(legs, sel["expiry"], ts, lots, lot_size, premium, max_loss, charges,
                                        marks={(l["strike"], l["option_type"], l["slot"]): l["entry_fill"]
                                               for l in legs})

            # ---- 2. expiry settlement (front expiry)
            if pos is not None and self._expired(ts, pos.expiry):
                settle(pos, ts, "expiry_settlement" if not pos.pending_exit else f"{pos.pending_exit} (settled)")
                pos = None

            # ---- 3. mark to market at t
            mtm = 0.0
            if pos is not None:
                for leg in pos.legs:
                    q = self.chain.quote(ts, leg["expiry"], leg["strike"], leg["option_type"])
                    key = (leg["strike"], leg["option_type"], leg["slot"])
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
                elif self.exit_time is not None and ts.time() >= self.exit_time:
                    pos.pending_exit = "exit_time"
                if pos.pending_exit:
                    pos.exit_decided_ts = ts
            # intraday templates trade at most once per session and never after the exit time
            entered_today = self.entry_time is not None and any(t["entry_time"].date() == ts.date() for t in trades)
            past_exit_time = self.exit_time is not None and ts.time() >= self.exit_time
            if pos is None and pending_entry is None and not entered_today and not past_exit_time \
                    and self._signal(ts):
                sel, why = self._select(ts)
                if sel is None:
                    skipped.append({"decision_time": ts, "reason": why})
                else:
                    pending_entry = (sel, ts)
            if track_iv:
                self._record_iv(ts)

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
            "intraday": self.intraday,
        }
        periods = 252 if not self.intraday else 252 * max(1, int(round(len(equity) / max(1, len(
            {t.date() for t in equity.index})))))
        perf = performance_summary(rets, periods=periods) if len(rets) > 2 else pd.Series(dtype=float)
        notes = [
            "Decisions on bar t, execution at bar t+1 quotes (no look-ahead).",
            "Expiring positions settle at intrinsic value on the underlying price at expiry "
            + ("(15:30 IST, intraday data)." if self.intraday else "(close of the expiry date)."),
            "Charges and spread/slippage per CostModel (illustrative, unverified rates).",
            "Margin for short legs is not modelled; capital checks cover premium debits only.",
            f"Data source: {self.chain.data_source}"
            + (" - model prices, not NSE quotes." if self.chain.data_source == "SIMULATED" else "."),
        ]
        if self.req["multi_expiry"]:
            notes.append("Multi-expiry: back legs are closed at their quote at the front expiry.")
        if any(v is not None for v in (self.cfg.iv_rank_min, self.cfg.iv_rank_max)):
            notes.append("IV rank uses only ATM implied volatilities observed before each decision.")
        return {"stats": stats, "performance": perf, "equity": equity, "drawdown": drawdown_series(rets),
                "trades": trades, "skipped": skipped,
                "config": {k: v for k, v in asdict(self.cfg).items() if k != "costs"},
                "costs": self.cfg.costs.describe(),
                "assumptions": notes}
