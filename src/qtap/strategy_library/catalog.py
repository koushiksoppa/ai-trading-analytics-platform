"""Strategy catalog: what each strategy does, how it is built, its risks, data needs and status.

Each entry answers the same 12 questions in strategy-specific terms. The
*status* is not typed by hand: it is derived from the engine that implements
the strategy and the data it needs (see ``_derive_status``), and a test checks
that every status matches the code.

Statuses
--------
* Historical backtesting available - runs on data the platform has (or a supported upload).
* Payoff simulation available - payoff, Greeks and risk profile; no backtest yet.
* Requires additional data - implemented, but genuine results need data not bundled
  (intraday bars, intraday option chains, futures/ETF history).
* Planned - described, not implemented.
"""

from dataclasses import dataclass, field

STATUSES = ("Historical backtesting available", "Payoff simulation available", "Requires additional data",
            "Planned")
FIELDS = ("summary", "outlook", "conditions", "construction", "entry", "exit", "risk", "max_profit_loss",
          "breakevens", "greeks", "data")


@dataclass(frozen=True)
class StrategyEntry:
    key: str                 # engine key (equity rule key, options template key, ...)
    name: str
    lab: str                 # "equity" | "options"
    category: str
    engine: str              # equity_rule | pairs | legacy_equity | options | options_underlying | intraday_only | planned
    summary: str
    outlook: str
    conditions: str
    construction: str
    entry: str
    exit: str
    risk: str
    max_profit_loss: str
    breakevens: str
    greeks: str
    data: str
    tags: tuple = field(default_factory=tuple)

    @property
    def status(self) -> str:
        return _derive_status(self)

    @property
    def backtest(self) -> str:
        return {
            "equity_rule": "Yes - daily/weekly/monthly OHLCV, signal-close or next-open execution.",
            "legacy_equity": "Yes - daily OHLCV through the Strategy Lab.",
            "pairs": "Yes - daily closes of two instruments.",
            "options": "Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.",
            "options_underlying": "No - needs futures or ETF price history and a futures cost model; payoff, "
                                  "Greeks and risk profile are available.",
            "intraday_only": "Engine implemented; needs timestamped intraday data for genuine results.",
            "planned": "Not yet.",
        }[self.engine]

    def as_dict(self) -> dict:
        d = {f: getattr(self, f) for f in ("key", "name", "lab", "category", "engine") + FIELDS}
        d.update({"status": self.status, "backtest": self.backtest, "tags": list(self.tags)})
        return d


def _derive_status(e: StrategyEntry) -> str:
    if e.engine == "planned":
        return "Planned"
    if e.engine in ("intraday_only",):
        return "Requires additional data"
    if e.engine == "options_underlying":
        return "Payoff simulation available"
    return "Historical backtesting available"


E = StrategyEntry
_EQ = "equity"
_OP = "options"

_EQUITY = [
    E("ma_rules", "Moving-average rules (SMA/EMA crossover + filters)", _EQ, "Trend following", "equity_rule",
      summary="Trades crossovers between any simple (SMA) or exponential (EMA) moving averages you define, "
              "optionally confirmed by price being above/below another average (e.g. EMA 9 crossing EMA 21 "
              "while price is above SMA 200).",
      outlook="Directional - follows the prevailing trend (long-only, long/short or short-only).",
      conditions="Persistent trends; performs poorly in sideways, choppy markets where averages cross repeatedly.",
      construction="One position in the instrument; size as a fixed % of capital or volatility-targeted.",
      entry="All entry conditions true on the same bar; at least one must be a crossover *event* "
            "(previous bar vs current bar) unless state-based entry is explicitly enabled.",
      exit="Exit conditions (default: the opposite crossover), stop-loss or take-profit (% or ATR), "
           "or a reversal in long/short mode.",
      risk="Whipsaws in ranges; lag means entries come after part of the move; gap risk beyond stops.",
      max_profit_loss="Not bounded in advance; loss per trade limited only by the stop (close-based) or exit rule.",
      breakevens="Not applicable (linear position); each trade breaks even net of costs at the entry price.",
      greeks="Not an options strategy: exposure is delta 1 x position size.",
      data="Daily OHLCV (bundled NIFTY 50 stocks, NIFTY, BANKNIFTY) or an uploaded dataset.",
      tags=("sma", "ema", "crossover", "trend")),
    E("ma_crossover", "SMA crossover (state-based, original)", _EQ, "Trend following", "legacy_equity",
      summary="The original strategy: long whenever the fast SMA is above the slow SMA, from the first bar both "
              "exist; flat otherwise.",
      outlook="Bullish trend following (long-only by default).",
      conditions="Long, sustained trends; poor in ranges.",
      construction="Single position, full allocation.",
      entry="Fast SMA above slow SMA (state, not an event).",
      exit="Fast SMA at or below slow SMA.",
      risk="Whipsaws; can enter mid-trend because it is state-based.",
      max_profit_loss="Not bounded in advance.",
      breakevens="Not applicable.",
      greeks="Delta 1 when invested.",
      data="Daily OHLCV.", tags=("sma", "legacy")),
    E("bollinger_reversion", "Bollinger Band mean reversion", _EQ, "Mean reversion", "equity_rule",
      summary="Buys when price stretches below the lower Bollinger Band (and/or shorts above the upper band), "
              "betting on a return toward the middle band.",
      outlook="Neutral / mean-reverting: profits when stretched prices snap back.",
      conditions="Range-bound or oscillating markets; dangerous in strong trends where price rides a band.",
      construction="Middle band = SMA or EMA (period); bands = middle +/- k standard deviations (k = 1, 1.5, 2, "
                   "2.5, 3 or custom).",
      entry="Touch (low/high reaches the band), close outside the band, or re-entry (close crosses back "
            "inside the band, the most conservative).",
      exit="Middle band, opposite band, a z-score level, or stop-loss / take-profit (% or ATR).",
      risk="Trend continuation: 'cheap' gets cheaper; low frequency of trades with occasional large losses.",
      max_profit_loss="Not bounded in advance; stops limit losses on a closing basis only.",
      breakevens="Not applicable.",
      greeks="Delta 1 x size while in a position.",
      data="Daily OHLCV.", tags=("bollinger", "mean reversion", "volatility")),
    E("zscore_reversion", "Z-score mean reversion", _EQ, "Mean reversion", "equity_rule",
      summary="Trades statistically extreme deviations of price from its rolling mean, measured in standard "
              "deviations (z-score).",
      outlook="Neutral / mean-reverting.",
      conditions="Stationary or range-bound behaviour; fails when the mean itself shifts.",
      construction="z = (price - rolling mean) / rolling standard deviation over the chosen window.",
      entry="z crosses below -entry (long) or above +entry (short).",
      exit="|z| back inside the exit threshold; a stop when |z| exceeds the stop threshold, after which "
           "re-entry waits until |z| is back inside the entry band.",
      risk="Regime shifts make 'extreme' readings normal; thresholds tuned on history overfit easily.",
      max_profit_loss="Not bounded in advance.",
      breakevens="Not applicable.",
      greeks="Delta 1 x size.",
      data="Daily OHLCV.", tags=("z-score", "statistics", "mean reversion")),
    E("rsi", "RSI reversion / momentum", _EQ, "Oscillators", "equity_rule",
      summary="Uses the Relative Strength Index either to buy recoveries from oversold levels (reversion) or to "
              "follow strength above an overbought level (momentum).",
      outlook="Reversion style: contrarian. Momentum style: trend-following.",
      conditions="Reversion: ranging markets. Momentum: strong trending phases.",
      construction="Wilder RSI over the chosen period, with oversold, exit/mid and overbought levels.",
      entry="Reversion: RSI crosses back above oversold (long) / below overbought (short). Momentum: RSI crosses "
            "above overbought (long) / below oversold (short).",
      exit="Reversion: RSI reaches the exit level. Momentum: RSI crosses back through the mid level.",
      risk="RSI can stay extreme in trends (reversion) or reverse sharply after spikes (momentum).",
      max_profit_loss="Not bounded in advance.",
      breakevens="Not applicable.",
      greeks="Delta 1 x size.",
      data="Daily OHLCV.", tags=("rsi", "oscillator")),
    E("macd", "MACD crossover", _EQ, "Trend following", "equity_rule",
      summary="Trades crossings of the MACD line (fast EMA - slow EMA) over its signal line, optionally only on "
              "the correct side of zero.",
      outlook="Directional trend/momentum.",
      conditions="Trending markets with clean swings.",
      construction="MACD(fast, slow, signal) on the chosen price source.",
      entry="MACD crosses above signal (long) / below (short); optional zero-line filter.",
      exit="Opposite crossover, stop-loss or take-profit.",
      risk="Frequent false signals in ranges; signals lag.",
      max_profit_loss="Not bounded in advance.",
      breakevens="Not applicable.",
      greeks="Delta 1 x size.",
      data="Daily OHLCV.", tags=("macd", "momentum")),
    E("momentum", "Time-series momentum (rate of change)", _EQ, "Momentum", "equity_rule",
      summary="Goes with the instrument's own past performance: long after a strong rise over the lookback, "
              "short (if allowed) after a strong fall.",
      outlook="Directional, trend-persistence.",
      conditions="Markets with persistent multi-month trends.",
      construction="Rate of change over the lookback (e.g. 126 bars); entry and exit thresholds in %.",
      entry="ROC crosses above +entry (long) / below -entry (short).",
      exit="ROC crosses back below the exit threshold (long) / above minus the exit threshold (short).",
      risk="Momentum crashes at trend reversals; long lookbacks react slowly.",
      max_profit_loss="Not bounded in advance.",
      breakevens="Not applicable.",
      greeks="Delta 1 x size.",
      data="Daily or weekly OHLCV.", tags=("momentum", "roc")),
    E("donchian_breakout", "Channel breakout (Donchian)", _EQ, "Breakout", "equity_rule",
      summary="Buys when the close breaks above the highest high of the previous N bars (classic 'turtle' "
              "breakout), exits on a break of a shorter lower channel.",
      outlook="Directional, trend-start capture.",
      conditions="Breakouts into sustained trends; many failed breakouts in ranges.",
      construction="Entry channel = highest high / lowest low of the previous N bars (today excluded); "
                   "exit channel = M bars (M <= N).",
      entry="Close above the prior N-bar high (long) / below the prior N-bar low (short).",
      exit="Close below the prior M-bar low (long) / above the prior M-bar high (short), or stops.",
      risk="False breakouts; exits give back part of the trend.",
      max_profit_loss="Not bounded in advance.",
      breakevens="Not applicable.",
      greeks="Delta 1 x size.",
      data="Daily OHLCV with highs and lows.", tags=("breakout", "donchian", "turtle")),
    E("volatility_breakout", "Volatility breakout (ATR channel)", _EQ, "Volatility", "equity_rule",
      summary="Enters when price escapes an ATR-based band around an EMA (Keltner-style), treating a move larger "
              "than recent volatility as the start of a trend.",
      outlook="Directional, volatility-expansion.",
      conditions="Regime changes from quiet to trending.",
      construction="Middle = EMA(period); bands = EMA +/- k x ATR(window).",
      entry="Close crosses above the upper band (long) / below the lower band (short).",
      exit="Close crosses back through the EMA, or stops.",
      risk="Volatility spikes that immediately reverse.",
      max_profit_loss="Not bounded in advance.",
      breakevens="Not applicable.",
      greeks="Delta 1 x size.",
      data="Daily OHLCV with highs and lows.", tags=("atr", "keltner", "volatility")),
    E("trend_vol_target", "Trend following with volatility targeting", _EQ, "Volatility", "equity_rule",
      summary="Holds the instrument while price is above its SMA and sizes the position so its expected "
              "volatility matches a target (smaller in turbulent periods).",
      outlook="Bullish trend following with risk scaling.",
      conditions="Trending markets; scaling helps in volatile sell-offs.",
      construction="State rule price vs SMA; weight = target vol / realised vol (capped).",
      entry="Price above the SMA (state-based by design).",
      exit="Price below the SMA.",
      risk="Realised volatility lags; sudden crashes hit before the size adjusts.",
      max_profit_loss="Not bounded in advance.",
      breakevens="Not applicable.",
      greeks="Delta = position weight (varies with volatility).",
      data="Daily OHLCV.", tags=("volatility targeting", "trend")),
    E("pairs", "Pairs trading (cointegration spread)", _EQ, "Statistical arbitrage", "pairs",
      summary="Trades the spread between two related instruments: buys the cheap one and sells the expensive one "
              "when the spread's z-score is extreme, expecting convergence.",
      outlook="Market-neutral relative value.",
      conditions="Two instruments with a stable long-run relationship (cointegration), e.g. two private banks.",
      construction="Spread = log(y) - hedge ratio x log(x) (rolling hedge ratio); z-score over a rolling window.",
      entry="|z| above the entry threshold (below the stop).",
      exit="|z| back inside the exit threshold or beyond the stop.",
      risk="The relationship breaks down; short-leg availability and borrow costs in practice.",
      max_profit_loss="Not bounded in advance.",
      breakevens="Not applicable.",
      greeks="Near zero net market delta by construction.",
      data="Daily closes of two instruments.", tags=("pairs", "cointegration", "stat arb")),
    E("vwap", "VWAP reversion / trend (intraday)", _EQ, "Intraday", "intraday_only",
      summary="Uses the session volume-weighted average price as an intraday fair-value anchor (buy below / "
              "sell above, or follow breaks of VWAP).",
      outlook="Intraday reversion or trend.",
      conditions="Liquid intraday sessions.",
      construction="VWAP = cumulative typical price x volume / cumulative volume, reset every session.",
      entry="Configured deviation from VWAP.",
      exit="Return to VWAP or session end.",
      risk="Trending days; VWAP lags late in the session.",
      max_profit_loss="Not bounded in advance.",
      breakevens="Not applicable.",
      greeks="Delta 1 x size.",
      data="Timestamped intraday bars with volume. The bundled data is daily, so VWAP is not computed from it "
           "(a daily 'VWAP' would be a misleading approximation).", tags=("vwap", "intraday")),
]


def _opt(key, name, category, summary, outlook, conditions, construction, entry, exit, risk, mpl, be, greeks,
         data="Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your "
              "historical option-chain CSV.", engine="options", tags=()):
    return E(key, name, _OP, category, engine, summary, outlook, conditions, construction, entry, exit, risk, mpl,
             be, greeks, data, tags)


_UNDERLYING_DATA = ("Payoff analysis works on the index level. Backtesting needs NIFTY/BANKNIFTY futures or index-"
                    "ETF price history (not bundled) because the index itself cannot be held.")

_OPTIONS = [
    # ---------------------------------------------------------------- directional
    _opt("long_call", "Long Call", "Directional", "Buy a call: profits if the index rises above the strike by more "
         "than the premium paid; loss limited to that premium.", "Bullish.",
         "Expected sharp rise, ideally with implied volatility not already high.", "Buy 1 call (ATM or OTM).",
         "Enter when expecting an up-move before expiry.", "Sell before expiry or let it settle; optional stop/target.",
         "Time decay erodes value daily; needs the move to come before expiry.",
         "Max loss = premium paid; max profit unlimited.", "Strike + premium.",
         "Long delta, long gamma, short theta, long vega."),
    _opt("long_put", "Long Put", "Directional", "Buy a put: profits if the index falls below the strike by more "
         "than the premium; loss limited to the premium.", "Bearish (or a hedge).",
         "Expected decline or event risk.", "Buy 1 put (ATM or OTM).", "Enter ahead of an expected fall.",
         "Sell before expiry or settle.", "Time decay; the fall must happen in time.",
         "Max loss = premium; max profit = strike - premium (index cannot go below zero).", "Strike - premium.",
         "Short delta, long gamma, short theta, long vega."),
    _opt("bull_call_spread", "Bull Call Spread", "Directional", "Buy a call and sell a higher-strike call: a "
         "cheaper bullish bet with capped profit.", "Moderately bullish.", "Expected rise toward the upper strike.",
         "Buy lower-strike call, sell higher-strike call (same expiry).", "Enter on a moderately bullish view.",
         "Settle or close near the upper strike.", "Limited upside; still loses the debit if the index stays low.",
         "Max loss = net debit; max profit = strike width - net debit.", "Lower strike + net debit.",
         "Long delta (reduced), small gamma/vega, theta depends on moneyness."),
    _opt("bear_put_spread", "Bear Put Spread", "Directional", "Buy a put and sell a lower-strike put: a cheaper "
         "bearish bet with capped profit.", "Moderately bearish.", "Expected fall toward the lower strike.",
         "Buy higher-strike put, sell lower-strike put.", "Enter on a moderately bearish view.",
         "Settle or close near the lower strike.", "Limited profit; loses the debit if the index stays up.",
         "Max loss = net debit; max profit = strike width - net debit.", "Higher strike - net debit.",
         "Short delta (reduced), small gamma/vega."),
    _opt("bull_put_spread", "Bull Put Spread", "Directional", "Sell a put and buy a lower-strike put for "
         "protection: collects a credit that is kept if the index stays above the short strike.",
         "Neutral-to-bullish.", "Stable or rising markets; elevated implied volatility helps.",
         "Sell higher-strike put, buy lower-strike put (credit).", "Enter when the index is above a support level you expect to hold until expiry, with the short put below it.",
         "Let it expire worthless or close at a profit target / stop.",
         "Loss up to the strike width minus the credit if the index falls through both strikes.",
         "Max profit = net credit; max loss = strike width - net credit.", "Short strike - net credit.",
         "Long delta, short gamma, long theta, short vega."),
    _opt("bear_call_spread", "Bear Call Spread", "Directional", "Sell a call and buy a higher-strike call: collects "
         "a credit kept if the index stays below the short strike.", "Neutral-to-bearish.",
         "Capped or falling markets.", "Sell lower-strike call, buy higher-strike call (credit).",
         "Enter when expecting resistance to hold.", "Expire, profit target or stop.",
         "Loss up to width minus credit on a rally.", "Max profit = net credit; max loss = width - net credit.",
         "Short strike + net credit.", "Short delta, short gamma, long theta, short vega."),
    _opt("call_ratio_backspread", "Call Ratio Backspread", "Directional", "Sell one call and buy two higher-strike "
         "calls: profits from a large rally, small gain or loss otherwise.", "Strongly bullish / long volatility.",
         "Expected explosive up-move.", "Sell 1 call, buy 2 calls at a higher strike.",
         "Enter before an expected breakout.", "Close after the move or settle.",
         "Worst loss if the index finishes exactly at the long strike.",
         "Max profit unlimited; max loss at the upper strike = width - net credit (or + net debit).",
         "Up to two: one below the long strike (if entered for a credit) and one above it.",
         "Long gamma and vega; delta rises with the index."),
    _opt("put_ratio_backspread", "Put Ratio Backspread", "Directional", "Sell one put and buy two lower-strike puts: "
         "profits from a large fall.", "Strongly bearish / long volatility.", "Expected crash or sharp decline.",
         "Sell 1 put, buy 2 lower-strike puts.", "Enter before an expected sharp fall.", "Close after the move.",
         "Worst loss if the index finishes at the long strike.",
         "Max profit large (index to zero); max loss at the lower strike.", "Up to two, around the long strike.",
         "Long gamma and vega; short delta grows as the index falls."),
    # ---------------------------------------------------------------- neutral
    _opt("short_straddle", "Short Straddle", "Neutral & range-bound", "Sell an ATM call and an ATM put: collects "
         "the most premium and profits if the index stays near the strike.", "Neutral, short volatility.",
         "Quiet markets after a volatility spike; no scheduled events.", "Sell 1 ATM call + 1 ATM put.",
         "Enter when expecting a range and rich implied volatility.", "Profit target, stop, or time exit.",
         "Unlimited loss on large moves in either direction; margin not modelled.",
         "Max profit = total credit; max loss unlimited.", "Strike +/- total credit.",
         "Delta near zero, large short gamma, large long theta, short vega."),
    _opt("short_strangle", "Short Strangle", "Neutral & range-bound", "Sell an OTM put and an OTM call: profits "
         "while the index stays between the strikes.", "Neutral, short volatility.",
         "Range-bound markets with elevated implied volatility.", "Sell OTM put + OTM call.",
         "Enter in a range with rich premium.", "Profit target (e.g. 50% of credit), stop, or 21-DTE exit.",
         "Unlimited loss on big moves; gap risk; margin not modelled.",
         "Max profit = credit; max loss unlimited.", "Put strike - credit and call strike + credit.",
         "Short gamma, long theta, short vega."),
    _opt("iron_condor", "Iron Condor", "Neutral & range-bound", "A short strangle with protective wings: defined-"
         "risk income if the index stays inside the short strikes.", "Neutral.", "Range-bound, stable volatility.",
         "Sell OTM put + OTM call; buy further-OTM put + call.", "Enter when the index is mid-range and both short strikes sit outside the expected move.",
         "Expire, profit target or stop.", "Loss up to wing width minus credit if the index breaks out.",
         "Max profit = credit; max loss = wing width - credit.", "Short put - credit and short call + credit.",
         "Short gamma, long theta, short vega (all smaller than a strangle)."),
    _opt("iron_butterfly", "Iron Butterfly", "Neutral & range-bound", "Sell the ATM straddle and buy wings: larger "
         "credit than a condor, profits if the index pins near the centre.", "Neutral, pin-to-strike.",
         "Very quiet markets.", "Sell ATM call + put; buy OTM call + put at +/- width.", "Enter expecting low movement.",
         "Close early at a modest target; settle.", "Profit zone is narrow.",
         "Max profit = credit; max loss = width - credit.", "Centre strike +/- credit.",
         "Short gamma concentrated at the centre, long theta, short vega."),
    _opt("long_iron_butterfly", "Long Iron Butterfly", "Neutral & range-bound", "The reverse iron butterfly: buy "
         "the ATM straddle and sell the wings; profits from a move of either direction, with capped risk and "
         "reward.", "Volatility (move expected, direction unknown).", "Before events, at low implied volatility.",
         "Buy ATM call + put; sell OTM call + put.", "Enter before an expected move.", "Close after the move.",
         "Loses the debit if the index stays put.", "Max loss = net debit; max profit = width - debit.",
         "Centre strike +/- net debit.", "Long gamma at the centre, short theta, long vega."),
    _opt("jade_lizard", "Jade Lizard", "Neutral & range-bound", "Sell an OTM put and a call spread: if the total "
         "credit exceeds the call-spread width there is no upside risk.", "Neutral-to-bullish.",
         "Elevated implied volatility with a slight bullish tilt.", "Sell OTM put; sell OTM call; buy a higher call.",
         "Enter when the credit >= call-spread width (no upside loss).", "Profit target or settle.",
         "Downside like a short put (large loss if the index collapses).",
         "Max profit = credit; max loss on the downside = put strike - credit.",
         "Put strike - credit (upside breakeven only if credit < call width).",
         "Long delta, short gamma, long theta, short vega."),
    _opt("short_box", "Short Box Spread", "Neutral & range-bound", "Sell a box (bull call spread + bear put spread "
         "reversed): receives cash today and pays the strike width at expiry - effectively borrowing.",
         "No market view (financing).", "When the implied borrowing rate is attractive.",
         "Sell call K1, buy call K2, sell put K2, buy put K1.", "Enter to raise cash at the box's implied rate.",
         "Hold to expiry.", "Costs on four legs; the implied rate after costs can be poor; margin not modelled.",
         "Fixed: P&L = credit received - (K2 - K1), independent of the index.", "None (payoff is flat).",
         "All Greeks near zero (a pure rate trade)."),
    # ---------------------------------------------------------------- volatility
    _opt("long_straddle", "Long Straddle", "Volatility", "Buy an ATM call and put: profits from a large move in "
         "either direction.", "Long volatility.", "Before events (budget, policy, results) at low implied vol.",
         "Buy 1 ATM call + 1 ATM put.", "Enter before an expected big move.", "Close after the move.",
         "Loses up to the total premium if the index stays near the strike; heavy time decay.",
         "Max loss = total premium; max profit unlimited.", "Strike +/- total premium.",
         "Delta near zero, long gamma, short theta, long vega."),
    _opt("long_strangle", "Long Strangle", "Volatility", "Buy an OTM put and OTM call: a cheaper bet on a large "
         "move.", "Long volatility.", "Expected very large move.", "Buy OTM put + OTM call.",
         "Enter before an expected large move.", "Close after the move.", "Needs a larger move than a straddle.",
         "Max loss = total premium; max profit unlimited.", "Put strike - premium and call strike + premium.",
         "Long gamma, short theta, long vega."),
    _opt("call_calendar", "Call Calendar Spread", "Volatility", "Sell a near-month call and buy the same-strike "
         "next-month call: earns the faster decay of the near month.", "Neutral near the strike; long back-month "
         "volatility.", "Stable index near the strike; back-month implied vol stable or rising.",
         "Sell front-month call, buy back-month call (same strike).", "Enter with the index near the call strike and the front month's implied volatility at or above the back month's.",
         "Close both legs at the front expiry.", "Large moves away from the strike; falling back-month IV.",
         "Model-dependent: max loss is about the net debit; max profit depends on back-month value at front expiry.",
         "Model-dependent (two, around the strike).", "Short gamma, long theta, long vega (back month)."),
    _opt("put_calendar", "Put Calendar Spread", "Volatility", "Sell a near-month put and buy the same-strike "
         "next-month put.", "Neutral near the strike; long back-month vol.", "Stable index near the strike.",
         "Sell front-month put, buy back-month put.", "Enter with the index near the put strike, typically when you expect a slow drift toward it.", "Close at the front expiry.",
         "Large moves; volatility crush in the back month.", "Model-dependent (about the net debit at risk).",
         "Model-dependent.", "Short gamma, long theta, long vega."),
    _opt("diagonal_spread", "Diagonal Spread (call)", "Volatility", "Buy a back-month call and sell a higher-strike "
         "front-month call: a bullish calendar.", "Mildly bullish, long back-month vol.",
         "Slow grind higher toward the short strike.", "Buy back-month call (lower strike), sell front-month call "
         "(higher strike).", "Enter on a mildly bullish view.", "Close at the front expiry (or roll the short call).",
         "Sharp rallies through the short strike; falling volatility.",
         "Model-dependent; max loss roughly the net debit.", "Model-dependent.",
         "Long delta, short gamma near the short strike, long vega."),
    _opt("double_calendar", "Double Calendar", "Volatility", "Put calendar below and call calendar above the "
         "index: a wider profit zone than a single calendar.", "Neutral, long back-month vol.",
         "Range-bound with stable or rising implied volatility.", "Put calendar at a lower strike + call calendar "
         "at a higher strike.", "Enter with the index between the two strikes and back-month implied volatility not elevated.", "Close at the front expiry.",
         "Large moves; volatility crush.", "Model-dependent.", "Model-dependent (two).",
         "Short gamma, long theta, long vega."),
    # ---------------------------------------------------------------- advanced
    _opt("call_butterfly", "Call Butterfly", "Advanced multi-leg", "Buy one lower call, sell two middle calls, buy "
         "one upper call: a low-cost bet that the index finishes near the middle strike.", "Neutral (target price).",
         "Expected pin near a level.", "Buy K-w call, sell 2 K calls, buy K+w call.", "Enter with the middle call strike at the level you expect the index to finish at expiry.",
         "Settle or close near the target.", "Small debit lost if the index ends outside the wings.",
         "Max loss = net debit; max profit = width - debit (at the middle strike).",
         "Lower strike + debit and upper strike - debit.", "Short gamma near the centre, long theta near expiry."),
    _opt("put_butterfly", "Put Butterfly", "Advanced multi-leg", "The put version of the butterfly: same payoff "
         "shape using puts.", "Neutral (target price).", "Expected pin near a level.",
         "Buy K+w put, sell 2 K puts, buy K-w put.", "Enter with the middle put strike at the expected expiry level, often slightly below spot.", "Settle or close.",
         "Debit lost outside the wings.", "Max loss = net debit; max profit = width - debit.",
         "Around the middle strike +/- (width - debit).", "Short gamma near the centre."),
    _opt("call_broken_wing_butterfly", "Call Broken-Wing Butterfly", "Advanced multi-leg", "A call butterfly with "
         "the upper wing further away: often entered for a credit, removing downside risk but adding upside risk.",
         "Neutral-to-mildly-bullish.", "Expected drift up to the middle strike.",
         "Buy K-w call, sell 2 K calls, buy K+2w call.", "Enter for a net credit so that a fall in the index costs nothing; target the middle strike.", "Settle or close.",
         "Loss if the index rallies far beyond the upper wing.",
         "Max profit at the middle strike; max loss above the upper wing (defined).",
         "Lower strike + debit (if any) and a point above the middle strike.",
         "Short gamma around the centre; asymmetric delta."),
    _opt("put_broken_wing_butterfly", "Put Broken-Wing Butterfly", "Advanced multi-leg", "A put butterfly with the "
         "lower wing further away: typically a credit trade with risk on the downside.",
         "Neutral-to-mildly-bearish.", "Expected drift down to the middle strike.",
         "Buy K+w put, sell 2 K puts, buy K-2w put.", "Enter for a net credit so that a rally costs nothing; target the middle strike.", "Settle or close.",
         "Loss if the index falls far below the lower wing.",
         "Max profit at the middle strike; max loss below the lower wing (defined).",
         "Upper strike - debit (if any) and a point below the middle strike.",
         "Short gamma around the centre; asymmetric delta."),
    _opt("call_ratio_spread", "Call Ratio Spread", "Advanced multi-leg", "Buy one call and sell two higher-strike "
         "calls: profits from a moderate rise, with unlimited risk on a large rally.", "Mildly bullish.",
         "Moderate up-move, implied volatility high.", "Buy 1 call, sell 2 higher calls.",
         "Enter near zero cost when expecting a measured rise to the short strike, not a breakout.", "Close if the index approaches the short strike quickly.",
         "Unlimited loss above the upper breakeven.",
         "Max profit at the short strike; max loss unlimited.", "One or two (above the short strike).",
         "Short gamma and vega; delta turns negative on a rally."),
    _opt("put_ratio_spread", "Put Ratio Spread", "Advanced multi-leg", "Buy one put and sell two lower-strike puts: "
         "profits from a moderate fall, with large risk on a crash.", "Mildly bearish.",
         "Moderate decline, high implied volatility.", "Buy 1 put, sell 2 lower puts.",
         "Enter near zero cost when expecting a measured fall to the short strike, not a crash.", "Close if the index falls toward the short strike fast.",
         "Large loss on a crash (index toward zero).",
         "Max profit at the short strike; max loss large (bounded only by zero).", "Below the short strike.",
         "Short gamma and vega."),
    # ---------------------------------------------------------------- income / portfolio
    _opt("covered_call", "Covered Call", "Income & portfolio", "Own the underlying and sell an OTM call against it: "
         "earns premium but caps upside.", "Neutral-to-mildly-bullish.", "Flat or slowly rising markets.",
         "Long underlying (index future or ETF - the index itself cannot be held) + short OTM call.",
         "Enter when expecting limited upside.", "Let the call expire/settle; roll monthly.",
         "Full downside of the underlying, minus the premium; upside capped at the call strike.",
         "Max profit = call strike - entry + premium; max loss = entry - premium (underlying to zero).",
         "Entry - premium.", "Delta < 1, short gamma, long theta, short vega.",
         data=_UNDERLYING_DATA, engine="options_underlying"),
    _opt("cash_secured_put", "Cash-Secured Put", "Income & portfolio", "Sell an OTM put while holding cash equal to "
         "the strike x lot size. Index options settle in cash, so there is no share assignment.",
         "Neutral-to-bullish.", "Stable markets; willingness to absorb a decline.",
         "Sell 1 OTM put; hold cash collateral.", "Enter when you would be content to own index exposure at the put strike, holding the cash for it.",
         "Expire/settle or close at a profit target.", "Loss like owning the index below the strike.",
         "Max profit = premium; max loss = strike - premium (index to zero).", "Strike - premium.",
         "Long delta, short gamma, long theta, short vega."),
    _opt("protective_put", "Protective Put", "Income & portfolio", "Own the underlying and buy a put: insurance "
         "against a fall.", "Bullish with downside protection.", "Holding long exposure through event risk.",
         "Long underlying (future/ETF proxy) + long OTM put.", "Enter to hedge a long position.",
         "Let the put expire or monetise it after a fall.", "Premium drag if no fall occurs.",
         "Max loss = entry - put strike + premium; max profit unlimited.", "Entry + premium.",
         "Delta < 1, long gamma, short theta, long vega.", data=_UNDERLYING_DATA, engine="options_underlying"),
    _opt("collar", "Collar", "Income & portfolio", "Own the underlying, buy a put and sell a call: the call premium "
         "pays for the protection, capping both gain and loss.", "Neutral-to-bullish, hedged.",
         "Protecting gains cheaply.", "Long underlying + long OTM put + short OTM call.",
         "Enter to lock a range around the current price.", "Hold to expiry or roll.",
         "Upside given up above the call strike.", "Max profit and max loss both defined by the two strikes.",
         "Entry +/- net option premium.", "Reduced delta, small gamma/vega.",
         data=_UNDERLYING_DATA, engine="options_underlying"),
    _opt("wheel_put_phase", "Wheel - phase 1 (cash-secured put)", "Income & portfolio", "First half of the wheel: "
         "sell cash-secured puts until one finishes in the money. Index options settle in cash, so the "
         "'assignment' step is replaced by buying the underlying (future/ETF) at that point.",
         "Neutral-to-bullish income.", "Stable or rising markets.", "Sell OTM put; hold cash.",
         "Sell a put each cycle.", "If the put finishes in the money, move to phase 2.",
         "Loss like owning the index below the strike.", "As cash-secured put.", "Strike - premium.",
         "Long delta, short gamma, long theta."),
    _opt("wheel_call_phase", "Wheel - phase 2 (covered call)", "Income & portfolio", "Second half of the wheel: "
         "hold the underlying (future/ETF proxy) and sell covered calls until it is 'called away' (an in-the-money "
         "call at expiry), then return to phase 1.", "Neutral-to-mildly-bullish.", "Recovering or flat markets.",
         "Long underlying + short OTM call.", "Sell a call each cycle while holding the underlying.",
         "If the call finishes in the money, exit the underlying and return to phase 1.",
         "Full downside of the underlying.", "As covered call.", "Entry - premium.",
         "Delta < 1, short gamma, long theta.", data=_UNDERLYING_DATA, engine="options_underlying"),
]

CATALOG: dict[str, StrategyEntry] = {e.key: e for e in _EQUITY + _OPTIONS}


def get(key: str) -> StrategyEntry:
    if key not in CATALOG:
        raise KeyError(f"no strategy {key!r} in the library")
    return CATALOG[key]


def categories(lab: str | None = None) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for e in CATALOG.values():
        if lab is None or e.lab == lab:
            out.setdefault(e.category, []).append(e.key)
    return out


def search(query: str = "", lab: str | None = None, category: str | None = None,
           status: str | None = None) -> list[StrategyEntry]:
    q = query.strip().lower()
    hits = []
    for e in CATALOG.values():
        if lab and e.lab != lab or category and e.category != category or status and e.status != status:
            continue
        text = " ".join([e.name, e.category, e.summary, e.outlook, " ".join(e.tags)]).lower()
        if not q or all(word in text for word in q.split()):
            hits.append(e)
    return hits


LABELS = {"summary": "What it does", "outlook": "Market outlook", "conditions": "Suitable conditions",
          "construction": "Construction", "entry": "Entry", "exit": "Exit", "risk": "Risk characteristics",
          "max_profit_loss": "Maximum profit / loss", "breakevens": "Breakevens", "greeks": "Greeks",
          "data": "Data requirements"}


def to_markdown() -> str:
    """Strategy reference document (docs/STRATEGIES.md is generated from this)."""
    lines = ["# Strategy reference", "",
             "Generated from `src/qtap/strategy_library/catalog.py` by `python -m qtap strategy-docs`. "
             "Descriptions are educational; they are not recommendations and imply nothing about profitability.", ""]
    for lab, title in (("equity", "Equity & technical strategies"), ("options", "Indian index options strategies")):
        lines += [f"## {title}", ""]
        for cat, keys in categories(lab).items():
            lines += [f"### {cat}", ""]
            for k in keys:
                e = CATALOG[k]
                lines += [f"#### {e.name}", "", f"*Status:* **{e.status}** · *Backtesting:* {e.backtest}", ""]
                lines += [f"- **{LABELS[f]}:** {getattr(e, f)}" for f in FIELDS]
                lines.append("")
    return "\n".join(lines)
