"""Transaction costs and fill prices for index option trades.

All rates are configurable. The defaults are *illustrative* values for NSE
index options as understood for late 2024 and are NOT verified: statutory
charges (STT, exchange transaction charges, SEBI fees, stamp duty, GST) and
broker tariffs change by circular. Check them before relying on net results.

Fill model
----------
* If the quote has bid and ask, buys fill at the ask and sells at the bid.
* Otherwise a spread is assumed: half-spread = max(tick, spread_pct x price) / 2
  on each side of the observed price (usually the bar close).
* ``slippage_ticks`` extra ticks are added against the trader on every fill.
* Prices are rounded to the 0.05 tick, against the trader.
"""

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CostModel:
    brokerage_per_order: float = 20.0       # Rs per executed order (flat-fee discount broker)
    stt_sell_pct: float = 0.1               # % of premium on option sells
    stt_exercise_pct: float = 0.125         # % of intrinsic value on ITM long options settled at expiry
    exchange_txn_pct: float = 0.03503       # % of premium turnover (NSE options)
    sebi_fee_pct: float = 0.0001            # % of turnover (Rs 10 per crore)
    stamp_duty_buy_pct: float = 0.003       # % of premium on buys
    gst_pct: float = 18.0                   # % on brokerage + exchange + SEBI charges
    tick_size: float = 0.05
    spread_pct: float = 0.5                 # assumed full bid-ask spread as % of price when no quotes
    slippage_ticks: int = 1
    verified: bool = False

    def fill_price(self, side: int, price: float, bid: float | None = None, ask: float | None = None) -> float:
        """Execution price in points for a buy (side=+1) or sell (side=-1)."""
        if bid is not None and ask is not None and not (math.isnan(bid) or math.isnan(ask)) and 0 < bid <= ask:
            base = ask if side > 0 else bid
        else:
            half = 0.0 if self.spread_pct == 0 else max(self.tick_size, price * self.spread_pct / 100) / 2
            base = price + side * half
        base += side * self.slippage_ticks * self.tick_size
        ticks = base / self.tick_size
        rounded = (math.ceil(ticks - 1e-9) if side > 0 else math.floor(ticks + 1e-9)) * self.tick_size
        return max(round(rounded, 2), 0.0)

    def order_charges(self, side: int, fill_price: float, quantity: int) -> dict:
        """Rupee charges for one executed option order (quantity in units, i.e. lots x lot size)."""
        turnover = fill_price * quantity
        brokerage = self.brokerage_per_order if quantity > 0 else 0.0
        exchange = turnover * self.exchange_txn_pct / 100
        sebi = turnover * self.sebi_fee_pct / 100
        stt = turnover * self.stt_sell_pct / 100 if side < 0 else 0.0
        stamp = turnover * self.stamp_duty_buy_pct / 100 if side > 0 else 0.0
        gst = (brokerage + exchange + sebi) * self.gst_pct / 100
        total = brokerage + exchange + sebi + stt + stamp + gst
        return {"brokerage": brokerage, "exchange": exchange, "sebi": sebi, "stt": stt,
                "stamp": stamp, "gst": gst, "total": total}

    def settlement_charges(self, side: int, intrinsic: float, quantity: int) -> float:
        """Charges when a position is cash-settled at expiry (no order placed).

        Long ITM options pay STT on intrinsic value. Short and OTM positions pay nothing.
        """
        if side > 0 and intrinsic > 0:
            return intrinsic * quantity * self.stt_exercise_pct / 100
        return 0.0

    def describe(self) -> dict:
        return asdict(self)


ZERO_COST = CostModel(brokerage_per_order=0, stt_sell_pct=0, stt_exercise_pct=0, exchange_txn_pct=0,
                      sebi_fee_pct=0, stamp_duty_buy_pct=0, gst_pct=0, spread_pct=0, slippage_ticks=0)
