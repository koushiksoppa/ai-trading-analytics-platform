# Strategy reference

Generated from `src/qtap/strategy_library/catalog.py` by `python -m qtap strategy-docs`. Descriptions are educational; they are not recommendations and imply nothing about profitability.

## Equity & technical strategies

### Trend following

#### Moving-average rules (SMA/EMA crossover + filters)

*Status:* **Historical backtesting available** · *Backtesting:* Yes - daily/weekly/monthly OHLCV, signal-close or next-open execution.

- **What it does:** Trades crossovers between any simple (SMA) or exponential (EMA) moving averages you define, optionally confirmed by price being above/below another average (e.g. EMA 9 crossing EMA 21 while price is above SMA 200).
- **Market outlook:** Directional - follows the prevailing trend (long-only, long/short or short-only).
- **Suitable conditions:** Persistent trends; performs poorly in sideways, choppy markets where averages cross repeatedly.
- **Construction:** One position in the instrument; size as a fixed % of capital or volatility-targeted.
- **Entry:** All entry conditions true on the same bar; at least one must be a crossover *event* (previous bar vs current bar) unless state-based entry is explicitly enabled.
- **Exit:** Exit conditions (default: the opposite crossover), stop-loss or take-profit (% or ATR), or a reversal in long/short mode.
- **Risk characteristics:** Whipsaws in ranges; lag means entries come after part of the move; gap risk beyond stops.
- **Maximum profit / loss:** Not bounded in advance; loss per trade limited only by the stop (close-based) or exit rule.
- **Breakevens:** Not applicable (linear position); each trade breaks even net of costs at the entry price.
- **Greeks:** Not an options strategy: exposure is delta 1 x position size.
- **Data requirements:** Daily OHLCV (bundled NIFTY 50 stocks, NIFTY, BANKNIFTY) or an uploaded dataset.

#### SMA crossover (state-based, original)

*Status:* **Historical backtesting available** · *Backtesting:* Yes - daily OHLCV through the Strategy Lab.

- **What it does:** The original strategy: long whenever the fast SMA is above the slow SMA, from the first bar both exist; flat otherwise.
- **Market outlook:** Bullish trend following (long-only by default).
- **Suitable conditions:** Long, sustained trends; poor in ranges.
- **Construction:** Single position, full allocation.
- **Entry:** Fast SMA above slow SMA (state, not an event).
- **Exit:** Fast SMA at or below slow SMA.
- **Risk characteristics:** Whipsaws; can enter mid-trend because it is state-based.
- **Maximum profit / loss:** Not bounded in advance.
- **Breakevens:** Not applicable.
- **Greeks:** Delta 1 when invested.
- **Data requirements:** Daily OHLCV.

#### MACD crossover

*Status:* **Historical backtesting available** · *Backtesting:* Yes - daily/weekly/monthly OHLCV, signal-close or next-open execution.

- **What it does:** Trades crossings of the MACD line (fast EMA - slow EMA) over its signal line, optionally only on the correct side of zero.
- **Market outlook:** Directional trend/momentum.
- **Suitable conditions:** Trending markets with clean swings.
- **Construction:** MACD(fast, slow, signal) on the chosen price source.
- **Entry:** MACD crosses above signal (long) / below (short); optional zero-line filter.
- **Exit:** Opposite crossover, stop-loss or take-profit.
- **Risk characteristics:** Frequent false signals in ranges; signals lag.
- **Maximum profit / loss:** Not bounded in advance.
- **Breakevens:** Not applicable.
- **Greeks:** Delta 1 x size.
- **Data requirements:** Daily OHLCV.

### Mean reversion

#### Bollinger Band mean reversion

*Status:* **Historical backtesting available** · *Backtesting:* Yes - daily/weekly/monthly OHLCV, signal-close or next-open execution.

- **What it does:** Buys when price stretches below the lower Bollinger Band (and/or shorts above the upper band), betting on a return toward the middle band.
- **Market outlook:** Neutral / mean-reverting: profits when stretched prices snap back.
- **Suitable conditions:** Range-bound or oscillating markets; dangerous in strong trends where price rides a band.
- **Construction:** Middle band = SMA or EMA (period); bands = middle +/- k standard deviations (k = 1, 1.5, 2, 2.5, 3 or custom).
- **Entry:** Touch (low/high reaches the band), close outside the band, or re-entry (close crosses back inside the band, the most conservative).
- **Exit:** Middle band, opposite band, a z-score level, or stop-loss / take-profit (% or ATR).
- **Risk characteristics:** Trend continuation: 'cheap' gets cheaper; low frequency of trades with occasional large losses.
- **Maximum profit / loss:** Not bounded in advance; stops limit losses on a closing basis only.
- **Breakevens:** Not applicable.
- **Greeks:** Delta 1 x size while in a position.
- **Data requirements:** Daily OHLCV.

#### Z-score mean reversion

*Status:* **Historical backtesting available** · *Backtesting:* Yes - daily/weekly/monthly OHLCV, signal-close or next-open execution.

- **What it does:** Trades statistically extreme deviations of price from its rolling mean, measured in standard deviations (z-score).
- **Market outlook:** Neutral / mean-reverting.
- **Suitable conditions:** Stationary or range-bound behaviour; fails when the mean itself shifts.
- **Construction:** z = (price - rolling mean) / rolling standard deviation over the chosen window.
- **Entry:** z crosses below -entry (long) or above +entry (short).
- **Exit:** |z| back inside the exit threshold; a stop when |z| exceeds the stop threshold, after which re-entry waits until |z| is back inside the entry band.
- **Risk characteristics:** Regime shifts make 'extreme' readings normal; thresholds tuned on history overfit easily.
- **Maximum profit / loss:** Not bounded in advance.
- **Breakevens:** Not applicable.
- **Greeks:** Delta 1 x size.
- **Data requirements:** Daily OHLCV.

### Oscillators

#### RSI reversion / momentum

*Status:* **Historical backtesting available** · *Backtesting:* Yes - daily/weekly/monthly OHLCV, signal-close or next-open execution.

- **What it does:** Uses the Relative Strength Index either to buy recoveries from oversold levels (reversion) or to follow strength above an overbought level (momentum).
- **Market outlook:** Reversion style: contrarian. Momentum style: trend-following.
- **Suitable conditions:** Reversion: ranging markets. Momentum: strong trending phases.
- **Construction:** Wilder RSI over the chosen period, with oversold, exit/mid and overbought levels.
- **Entry:** Reversion: RSI crosses back above oversold (long) / below overbought (short). Momentum: RSI crosses above overbought (long) / below oversold (short).
- **Exit:** Reversion: RSI reaches the exit level. Momentum: RSI crosses back through the mid level.
- **Risk characteristics:** RSI can stay extreme in trends (reversion) or reverse sharply after spikes (momentum).
- **Maximum profit / loss:** Not bounded in advance.
- **Breakevens:** Not applicable.
- **Greeks:** Delta 1 x size.
- **Data requirements:** Daily OHLCV.

### Momentum

#### Time-series momentum (rate of change)

*Status:* **Historical backtesting available** · *Backtesting:* Yes - daily/weekly/monthly OHLCV, signal-close or next-open execution.

- **What it does:** Goes with the instrument's own past performance: long after a strong rise over the lookback, short (if allowed) after a strong fall.
- **Market outlook:** Directional, trend-persistence.
- **Suitable conditions:** Markets with persistent multi-month trends.
- **Construction:** Rate of change over the lookback (e.g. 126 bars); entry and exit thresholds in %.
- **Entry:** ROC crosses above +entry (long) / below -entry (short).
- **Exit:** ROC crosses back below the exit threshold (long) / above minus the exit threshold (short).
- **Risk characteristics:** Momentum crashes at trend reversals; long lookbacks react slowly.
- **Maximum profit / loss:** Not bounded in advance.
- **Breakevens:** Not applicable.
- **Greeks:** Delta 1 x size.
- **Data requirements:** Daily or weekly OHLCV.

### Breakout

#### Channel breakout (Donchian)

*Status:* **Historical backtesting available** · *Backtesting:* Yes - daily/weekly/monthly OHLCV, signal-close or next-open execution.

- **What it does:** Buys when the close breaks above the highest high of the previous N bars (classic 'turtle' breakout), exits on a break of a shorter lower channel.
- **Market outlook:** Directional, trend-start capture.
- **Suitable conditions:** Breakouts into sustained trends; many failed breakouts in ranges.
- **Construction:** Entry channel = highest high / lowest low of the previous N bars (today excluded); exit channel = M bars (M <= N).
- **Entry:** Close above the prior N-bar high (long) / below the prior N-bar low (short).
- **Exit:** Close below the prior M-bar low (long) / above the prior M-bar high (short), or stops.
- **Risk characteristics:** False breakouts; exits give back part of the trend.
- **Maximum profit / loss:** Not bounded in advance.
- **Breakevens:** Not applicable.
- **Greeks:** Delta 1 x size.
- **Data requirements:** Daily OHLCV with highs and lows.

### Volatility

#### Volatility breakout (ATR channel)

*Status:* **Historical backtesting available** · *Backtesting:* Yes - daily/weekly/monthly OHLCV, signal-close or next-open execution.

- **What it does:** Enters when price escapes an ATR-based band around an EMA (Keltner-style), treating a move larger than recent volatility as the start of a trend.
- **Market outlook:** Directional, volatility-expansion.
- **Suitable conditions:** Regime changes from quiet to trending.
- **Construction:** Middle = EMA(period); bands = EMA +/- k x ATR(window).
- **Entry:** Close crosses above the upper band (long) / below the lower band (short).
- **Exit:** Close crosses back through the EMA, or stops.
- **Risk characteristics:** Volatility spikes that immediately reverse.
- **Maximum profit / loss:** Not bounded in advance.
- **Breakevens:** Not applicable.
- **Greeks:** Delta 1 x size.
- **Data requirements:** Daily OHLCV with highs and lows.

#### Trend following with volatility targeting

*Status:* **Historical backtesting available** · *Backtesting:* Yes - daily/weekly/monthly OHLCV, signal-close or next-open execution.

- **What it does:** Holds the instrument while price is above its SMA and sizes the position so its expected volatility matches a target (smaller in turbulent periods).
- **Market outlook:** Bullish trend following with risk scaling.
- **Suitable conditions:** Trending markets; scaling helps in volatile sell-offs.
- **Construction:** State rule price vs SMA; weight = target vol / realised vol (capped).
- **Entry:** Price above the SMA (state-based by design).
- **Exit:** Price below the SMA.
- **Risk characteristics:** Realised volatility lags; sudden crashes hit before the size adjusts.
- **Maximum profit / loss:** Not bounded in advance.
- **Breakevens:** Not applicable.
- **Greeks:** Delta = position weight (varies with volatility).
- **Data requirements:** Daily OHLCV.

### Statistical arbitrage

#### Pairs trading (cointegration spread)

*Status:* **Historical backtesting available** · *Backtesting:* Yes - daily closes of two instruments.

- **What it does:** Trades the spread between two related instruments: buys the cheap one and sells the expensive one when the spread's z-score is extreme, expecting convergence.
- **Market outlook:** Market-neutral relative value.
- **Suitable conditions:** Two instruments with a stable long-run relationship (cointegration), e.g. two private banks.
- **Construction:** Spread = log(y) - hedge ratio x log(x) (rolling hedge ratio); z-score over a rolling window.
- **Entry:** |z| above the entry threshold (below the stop).
- **Exit:** |z| back inside the exit threshold or beyond the stop.
- **Risk characteristics:** The relationship breaks down; short-leg availability and borrow costs in practice.
- **Maximum profit / loss:** Not bounded in advance.
- **Breakevens:** Not applicable.
- **Greeks:** Near zero net market delta by construction.
- **Data requirements:** Daily closes of two instruments.

### Intraday

#### VWAP reversion / trend (intraday)

*Status:* **Requires additional data** · *Backtesting:* Engine implemented; needs timestamped intraday data for genuine results.

- **What it does:** Uses the session volume-weighted average price as an intraday fair-value anchor (buy below / sell above, or follow breaks of VWAP).
- **Market outlook:** Intraday reversion or trend.
- **Suitable conditions:** Liquid intraday sessions.
- **Construction:** VWAP = cumulative typical price x volume / cumulative volume, reset every session.
- **Entry:** Configured deviation from VWAP.
- **Exit:** Return to VWAP or session end.
- **Risk characteristics:** Trending days; VWAP lags late in the session.
- **Maximum profit / loss:** Not bounded in advance.
- **Breakevens:** Not applicable.
- **Greeks:** Delta 1 x size.
- **Data requirements:** Timestamped intraday bars with volume. The bundled data is daily, so VWAP is not computed from it (a daily 'VWAP' would be a misleading approximation).

## Indian index options strategies

### Directional

#### Long Call

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Buy a call: profits if the index rises above the strike by more than the premium paid; loss limited to that premium.
- **Market outlook:** Bullish.
- **Suitable conditions:** Expected sharp rise, ideally with implied volatility not already high.
- **Construction:** Buy 1 call (ATM or OTM).
- **Entry:** Enter when expecting an up-move before expiry.
- **Exit:** Sell before expiry or let it settle; optional stop/target.
- **Risk characteristics:** Time decay erodes value daily; needs the move to come before expiry.
- **Maximum profit / loss:** Max loss = premium paid; max profit unlimited.
- **Breakevens:** Strike + premium.
- **Greeks:** Long delta, long gamma, short theta, long vega.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Long Put

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Buy a put: profits if the index falls below the strike by more than the premium; loss limited to the premium.
- **Market outlook:** Bearish (or a hedge).
- **Suitable conditions:** Expected decline or event risk.
- **Construction:** Buy 1 put (ATM or OTM).
- **Entry:** Enter ahead of an expected fall.
- **Exit:** Sell before expiry or settle.
- **Risk characteristics:** Time decay; the fall must happen in time.
- **Maximum profit / loss:** Max loss = premium; max profit = strike - premium (index cannot go below zero).
- **Breakevens:** Strike - premium.
- **Greeks:** Short delta, long gamma, short theta, long vega.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Bull Call Spread

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Buy a call and sell a higher-strike call: a cheaper bullish bet with capped profit.
- **Market outlook:** Moderately bullish.
- **Suitable conditions:** Expected rise toward the upper strike.
- **Construction:** Buy lower-strike call, sell higher-strike call (same expiry).
- **Entry:** Enter on a moderately bullish view.
- **Exit:** Settle or close near the upper strike.
- **Risk characteristics:** Limited upside; still loses the debit if the index stays low.
- **Maximum profit / loss:** Max loss = net debit; max profit = strike width - net debit.
- **Breakevens:** Lower strike + net debit.
- **Greeks:** Long delta (reduced), small gamma/vega, theta depends on moneyness.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Bear Put Spread

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Buy a put and sell a lower-strike put: a cheaper bearish bet with capped profit.
- **Market outlook:** Moderately bearish.
- **Suitable conditions:** Expected fall toward the lower strike.
- **Construction:** Buy higher-strike put, sell lower-strike put.
- **Entry:** Enter on a moderately bearish view.
- **Exit:** Settle or close near the lower strike.
- **Risk characteristics:** Limited profit; loses the debit if the index stays up.
- **Maximum profit / loss:** Max loss = net debit; max profit = strike width - net debit.
- **Breakevens:** Higher strike - net debit.
- **Greeks:** Short delta (reduced), small gamma/vega.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Bull Put Spread

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Sell a put and buy a lower-strike put for protection: collects a credit that is kept if the index stays above the short strike.
- **Market outlook:** Neutral-to-bullish.
- **Suitable conditions:** Stable or rising markets; elevated implied volatility helps.
- **Construction:** Sell higher-strike put, buy lower-strike put (credit).
- **Entry:** Enter when the index is above a support level you expect to hold until expiry, with the short put below it.
- **Exit:** Let it expire worthless or close at a profit target / stop.
- **Risk characteristics:** Loss up to the strike width minus the credit if the index falls through both strikes.
- **Maximum profit / loss:** Max profit = net credit; max loss = strike width - net credit.
- **Breakevens:** Short strike - net credit.
- **Greeks:** Long delta, short gamma, long theta, short vega.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Bear Call Spread

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Sell a call and buy a higher-strike call: collects a credit kept if the index stays below the short strike.
- **Market outlook:** Neutral-to-bearish.
- **Suitable conditions:** Capped or falling markets.
- **Construction:** Sell lower-strike call, buy higher-strike call (credit).
- **Entry:** Enter when expecting resistance to hold.
- **Exit:** Expire, profit target or stop.
- **Risk characteristics:** Loss up to width minus credit on a rally.
- **Maximum profit / loss:** Max profit = net credit; max loss = width - net credit.
- **Breakevens:** Short strike + net credit.
- **Greeks:** Short delta, short gamma, long theta, short vega.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Call Ratio Backspread

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Sell one call and buy two higher-strike calls: profits from a large rally, small gain or loss otherwise.
- **Market outlook:** Strongly bullish / long volatility.
- **Suitable conditions:** Expected explosive up-move.
- **Construction:** Sell 1 call, buy 2 calls at a higher strike.
- **Entry:** Enter before an expected breakout.
- **Exit:** Close after the move or settle.
- **Risk characteristics:** Worst loss if the index finishes exactly at the long strike.
- **Maximum profit / loss:** Max profit unlimited; max loss at the upper strike = width - net credit (or + net debit).
- **Breakevens:** Up to two: one below the long strike (if entered for a credit) and one above it.
- **Greeks:** Long gamma and vega; delta rises with the index.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Put Ratio Backspread

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Sell one put and buy two lower-strike puts: profits from a large fall.
- **Market outlook:** Strongly bearish / long volatility.
- **Suitable conditions:** Expected crash or sharp decline.
- **Construction:** Sell 1 put, buy 2 lower-strike puts.
- **Entry:** Enter before an expected sharp fall.
- **Exit:** Close after the move.
- **Risk characteristics:** Worst loss if the index finishes at the long strike.
- **Maximum profit / loss:** Max profit large (index to zero); max loss at the lower strike.
- **Breakevens:** Up to two, around the long strike.
- **Greeks:** Long gamma and vega; short delta grows as the index falls.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

### Neutral & range-bound

#### Short Straddle

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Sell an ATM call and an ATM put: collects the most premium and profits if the index stays near the strike.
- **Market outlook:** Neutral, short volatility.
- **Suitable conditions:** Quiet markets after a volatility spike; no scheduled events.
- **Construction:** Sell 1 ATM call + 1 ATM put.
- **Entry:** Enter when expecting a range and rich implied volatility.
- **Exit:** Profit target, stop, or time exit.
- **Risk characteristics:** Unlimited loss on large moves in either direction; margin not modelled.
- **Maximum profit / loss:** Max profit = total credit; max loss unlimited.
- **Breakevens:** Strike +/- total credit.
- **Greeks:** Delta near zero, large short gamma, large long theta, short vega.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Short Strangle

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Sell an OTM put and an OTM call: profits while the index stays between the strikes.
- **Market outlook:** Neutral, short volatility.
- **Suitable conditions:** Range-bound markets with elevated implied volatility.
- **Construction:** Sell OTM put + OTM call.
- **Entry:** Enter in a range with rich premium.
- **Exit:** Profit target (e.g. 50% of credit), stop, or 21-DTE exit.
- **Risk characteristics:** Unlimited loss on big moves; gap risk; margin not modelled.
- **Maximum profit / loss:** Max profit = credit; max loss unlimited.
- **Breakevens:** Put strike - credit and call strike + credit.
- **Greeks:** Short gamma, long theta, short vega.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Iron Condor

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** A short strangle with protective wings: defined-risk income if the index stays inside the short strikes.
- **Market outlook:** Neutral.
- **Suitable conditions:** Range-bound, stable volatility.
- **Construction:** Sell OTM put + OTM call; buy further-OTM put + call.
- **Entry:** Enter when the index is mid-range and both short strikes sit outside the expected move.
- **Exit:** Expire, profit target or stop.
- **Risk characteristics:** Loss up to wing width minus credit if the index breaks out.
- **Maximum profit / loss:** Max profit = credit; max loss = wing width - credit.
- **Breakevens:** Short put - credit and short call + credit.
- **Greeks:** Short gamma, long theta, short vega (all smaller than a strangle).
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Iron Butterfly

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Sell the ATM straddle and buy wings: larger credit than a condor, profits if the index pins near the centre.
- **Market outlook:** Neutral, pin-to-strike.
- **Suitable conditions:** Very quiet markets.
- **Construction:** Sell ATM call + put; buy OTM call + put at +/- width.
- **Entry:** Enter expecting low movement.
- **Exit:** Close early at a modest target; settle.
- **Risk characteristics:** Profit zone is narrow.
- **Maximum profit / loss:** Max profit = credit; max loss = width - credit.
- **Breakevens:** Centre strike +/- credit.
- **Greeks:** Short gamma concentrated at the centre, long theta, short vega.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Long Iron Butterfly

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** The reverse iron butterfly: buy the ATM straddle and sell the wings; profits from a move of either direction, with capped risk and reward.
- **Market outlook:** Volatility (move expected, direction unknown).
- **Suitable conditions:** Before events, at low implied volatility.
- **Construction:** Buy ATM call + put; sell OTM call + put.
- **Entry:** Enter before an expected move.
- **Exit:** Close after the move.
- **Risk characteristics:** Loses the debit if the index stays put.
- **Maximum profit / loss:** Max loss = net debit; max profit = width - debit.
- **Breakevens:** Centre strike +/- net debit.
- **Greeks:** Long gamma at the centre, short theta, long vega.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Jade Lizard

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Sell an OTM put and a call spread: if the total credit exceeds the call-spread width there is no upside risk.
- **Market outlook:** Neutral-to-bullish.
- **Suitable conditions:** Elevated implied volatility with a slight bullish tilt.
- **Construction:** Sell OTM put; sell OTM call; buy a higher call.
- **Entry:** Enter when the credit >= call-spread width (no upside loss).
- **Exit:** Profit target or settle.
- **Risk characteristics:** Downside like a short put (large loss if the index collapses).
- **Maximum profit / loss:** Max profit = credit; max loss on the downside = put strike - credit.
- **Breakevens:** Put strike - credit (upside breakeven only if credit < call width).
- **Greeks:** Long delta, short gamma, long theta, short vega.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Short Box Spread

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Sell a box (bull call spread + bear put spread reversed): receives cash today and pays the strike width at expiry - effectively borrowing.
- **Market outlook:** No market view (financing).
- **Suitable conditions:** When the implied borrowing rate is attractive.
- **Construction:** Sell call K1, buy call K2, sell put K2, buy put K1.
- **Entry:** Enter to raise cash at the box's implied rate.
- **Exit:** Hold to expiry.
- **Risk characteristics:** Costs on four legs; the implied rate after costs can be poor; margin not modelled.
- **Maximum profit / loss:** Fixed: P&L = credit received - (K2 - K1), independent of the index.
- **Breakevens:** None (payoff is flat).
- **Greeks:** All Greeks near zero (a pure rate trade).
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

### Volatility

#### Long Straddle

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Buy an ATM call and put: profits from a large move in either direction.
- **Market outlook:** Long volatility.
- **Suitable conditions:** Before events (budget, policy, results) at low implied vol.
- **Construction:** Buy 1 ATM call + 1 ATM put.
- **Entry:** Enter before an expected big move.
- **Exit:** Close after the move.
- **Risk characteristics:** Loses up to the total premium if the index stays near the strike; heavy time decay.
- **Maximum profit / loss:** Max loss = total premium; max profit unlimited.
- **Breakevens:** Strike +/- total premium.
- **Greeks:** Delta near zero, long gamma, short theta, long vega.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Long Strangle

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Buy an OTM put and OTM call: a cheaper bet on a large move.
- **Market outlook:** Long volatility.
- **Suitable conditions:** Expected very large move.
- **Construction:** Buy OTM put + OTM call.
- **Entry:** Enter before an expected large move.
- **Exit:** Close after the move.
- **Risk characteristics:** Needs a larger move than a straddle.
- **Maximum profit / loss:** Max loss = total premium; max profit unlimited.
- **Breakevens:** Put strike - premium and call strike + premium.
- **Greeks:** Long gamma, short theta, long vega.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Call Calendar Spread

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Sell a near-month call and buy the same-strike next-month call: earns the faster decay of the near month.
- **Market outlook:** Neutral near the strike; long back-month volatility.
- **Suitable conditions:** Stable index near the strike; back-month implied vol stable or rising.
- **Construction:** Sell front-month call, buy back-month call (same strike).
- **Entry:** Enter with the index near the call strike and the front month's implied volatility at or above the back month's.
- **Exit:** Close both legs at the front expiry.
- **Risk characteristics:** Large moves away from the strike; falling back-month IV.
- **Maximum profit / loss:** Model-dependent: max loss is about the net debit; max profit depends on back-month value at front expiry.
- **Breakevens:** Model-dependent (two, around the strike).
- **Greeks:** Short gamma, long theta, long vega (back month).
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Put Calendar Spread

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Sell a near-month put and buy the same-strike next-month put.
- **Market outlook:** Neutral near the strike; long back-month vol.
- **Suitable conditions:** Stable index near the strike.
- **Construction:** Sell front-month put, buy back-month put.
- **Entry:** Enter with the index near the put strike, typically when you expect a slow drift toward it.
- **Exit:** Close at the front expiry.
- **Risk characteristics:** Large moves; volatility crush in the back month.
- **Maximum profit / loss:** Model-dependent (about the net debit at risk).
- **Breakevens:** Model-dependent.
- **Greeks:** Short gamma, long theta, long vega.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Diagonal Spread (call)

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Buy a back-month call and sell a higher-strike front-month call: a bullish calendar.
- **Market outlook:** Mildly bullish, long back-month vol.
- **Suitable conditions:** Slow grind higher toward the short strike.
- **Construction:** Buy back-month call (lower strike), sell front-month call (higher strike).
- **Entry:** Enter on a mildly bullish view.
- **Exit:** Close at the front expiry (or roll the short call).
- **Risk characteristics:** Sharp rallies through the short strike; falling volatility.
- **Maximum profit / loss:** Model-dependent; max loss roughly the net debit.
- **Breakevens:** Model-dependent.
- **Greeks:** Long delta, short gamma near the short strike, long vega.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Double Calendar

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Put calendar below and call calendar above the index: a wider profit zone than a single calendar.
- **Market outlook:** Neutral, long back-month vol.
- **Suitable conditions:** Range-bound with stable or rising implied volatility.
- **Construction:** Put calendar at a lower strike + call calendar at a higher strike.
- **Entry:** Enter with the index between the two strikes and back-month implied volatility not elevated.
- **Exit:** Close at the front expiry.
- **Risk characteristics:** Large moves; volatility crush.
- **Maximum profit / loss:** Model-dependent.
- **Breakevens:** Model-dependent (two).
- **Greeks:** Short gamma, long theta, long vega.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

### Advanced multi-leg

#### Call Butterfly

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Buy one lower call, sell two middle calls, buy one upper call: a low-cost bet that the index finishes near the middle strike.
- **Market outlook:** Neutral (target price).
- **Suitable conditions:** Expected pin near a level.
- **Construction:** Buy K-w call, sell 2 K calls, buy K+w call.
- **Entry:** Enter with the middle call strike at the level you expect the index to finish at expiry.
- **Exit:** Settle or close near the target.
- **Risk characteristics:** Small debit lost if the index ends outside the wings.
- **Maximum profit / loss:** Max loss = net debit; max profit = width - debit (at the middle strike).
- **Breakevens:** Lower strike + debit and upper strike - debit.
- **Greeks:** Short gamma near the centre, long theta near expiry.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Put Butterfly

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** The put version of the butterfly: same payoff shape using puts.
- **Market outlook:** Neutral (target price).
- **Suitable conditions:** Expected pin near a level.
- **Construction:** Buy K+w put, sell 2 K puts, buy K-w put.
- **Entry:** Enter with the middle put strike at the expected expiry level, often slightly below spot.
- **Exit:** Settle or close.
- **Risk characteristics:** Debit lost outside the wings.
- **Maximum profit / loss:** Max loss = net debit; max profit = width - debit.
- **Breakevens:** Around the middle strike +/- (width - debit).
- **Greeks:** Short gamma near the centre.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Call Broken-Wing Butterfly

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** A call butterfly with the upper wing further away: often entered for a credit, removing downside risk but adding upside risk.
- **Market outlook:** Neutral-to-mildly-bullish.
- **Suitable conditions:** Expected drift up to the middle strike.
- **Construction:** Buy K-w call, sell 2 K calls, buy K+2w call.
- **Entry:** Enter for a net credit so that a fall in the index costs nothing; target the middle strike.
- **Exit:** Settle or close.
- **Risk characteristics:** Loss if the index rallies far beyond the upper wing.
- **Maximum profit / loss:** Max profit at the middle strike; max loss above the upper wing (defined).
- **Breakevens:** Lower strike + debit (if any) and a point above the middle strike.
- **Greeks:** Short gamma around the centre; asymmetric delta.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Put Broken-Wing Butterfly

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** A put butterfly with the lower wing further away: typically a credit trade with risk on the downside.
- **Market outlook:** Neutral-to-mildly-bearish.
- **Suitable conditions:** Expected drift down to the middle strike.
- **Construction:** Buy K+w put, sell 2 K puts, buy K-2w put.
- **Entry:** Enter for a net credit so that a rally costs nothing; target the middle strike.
- **Exit:** Settle or close.
- **Risk characteristics:** Loss if the index falls far below the lower wing.
- **Maximum profit / loss:** Max profit at the middle strike; max loss below the lower wing (defined).
- **Breakevens:** Upper strike - debit (if any) and a point below the middle strike.
- **Greeks:** Short gamma around the centre; asymmetric delta.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Call Ratio Spread

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Buy one call and sell two higher-strike calls: profits from a moderate rise, with unlimited risk on a large rally.
- **Market outlook:** Mildly bullish.
- **Suitable conditions:** Moderate up-move, implied volatility high.
- **Construction:** Buy 1 call, sell 2 higher calls.
- **Entry:** Enter near zero cost when expecting a measured rise to the short strike, not a breakout.
- **Exit:** Close if the index approaches the short strike quickly.
- **Risk characteristics:** Unlimited loss above the upper breakeven.
- **Maximum profit / loss:** Max profit at the short strike; max loss unlimited.
- **Breakevens:** One or two (above the short strike).
- **Greeks:** Short gamma and vega; delta turns negative on a rally.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Put Ratio Spread

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Buy one put and sell two lower-strike puts: profits from a moderate fall, with large risk on a crash.
- **Market outlook:** Mildly bearish.
- **Suitable conditions:** Moderate decline, high implied volatility.
- **Construction:** Buy 1 put, sell 2 lower puts.
- **Entry:** Enter near zero cost when expecting a measured fall to the short strike, not a crash.
- **Exit:** Close if the index falls toward the short strike fast.
- **Risk characteristics:** Large loss on a crash (index toward zero).
- **Maximum profit / loss:** Max profit at the short strike; max loss large (bounded only by zero).
- **Breakevens:** Below the short strike.
- **Greeks:** Short gamma and vega.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

### Income & portfolio

#### Covered Call

*Status:* **Payoff simulation available** · *Backtesting:* No - needs futures or ETF price history and a futures cost model; payoff, Greeks and risk profile are available.

- **What it does:** Own the underlying and sell an OTM call against it: earns premium but caps upside.
- **Market outlook:** Neutral-to-mildly-bullish.
- **Suitable conditions:** Flat or slowly rising markets.
- **Construction:** Long underlying (index future or ETF - the index itself cannot be held) + short OTM call.
- **Entry:** Enter when expecting limited upside.
- **Exit:** Let the call expire/settle; roll monthly.
- **Risk characteristics:** Full downside of the underlying, minus the premium; upside capped at the call strike.
- **Maximum profit / loss:** Max profit = call strike - entry + premium; max loss = entry - premium (underlying to zero).
- **Breakevens:** Entry - premium.
- **Greeks:** Delta < 1, short gamma, long theta, short vega.
- **Data requirements:** Payoff analysis works on the index level. Backtesting needs NIFTY/BANKNIFTY futures or index-ETF price history (not bundled) because the index itself cannot be held.

#### Cash-Secured Put

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** Sell an OTM put while holding cash equal to the strike x lot size. Index options settle in cash, so there is no share assignment.
- **Market outlook:** Neutral-to-bullish.
- **Suitable conditions:** Stable markets; willingness to absorb a decline.
- **Construction:** Sell 1 OTM put; hold cash collateral.
- **Entry:** Enter when you would be content to own index exposure at the put strike, holding the cash for it.
- **Exit:** Expire/settle or close at a profit target.
- **Risk characteristics:** Loss like owning the index below the strike.
- **Maximum profit / loss:** Max profit = premium; max loss = strike - premium (index to zero).
- **Breakevens:** Strike - premium.
- **Greeks:** Long delta, short gamma, long theta, short vega.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Protective Put

*Status:* **Payoff simulation available** · *Backtesting:* No - needs futures or ETF price history and a futures cost model; payoff, Greeks and risk profile are available.

- **What it does:** Own the underlying and buy a put: insurance against a fall.
- **Market outlook:** Bullish with downside protection.
- **Suitable conditions:** Holding long exposure through event risk.
- **Construction:** Long underlying (future/ETF proxy) + long OTM put.
- **Entry:** Enter to hedge a long position.
- **Exit:** Let the put expire or monetise it after a fall.
- **Risk characteristics:** Premium drag if no fall occurs.
- **Maximum profit / loss:** Max loss = entry - put strike + premium; max profit unlimited.
- **Breakevens:** Entry + premium.
- **Greeks:** Delta < 1, long gamma, short theta, long vega.
- **Data requirements:** Payoff analysis works on the index level. Backtesting needs NIFTY/BANKNIFTY futures or index-ETF price history (not bundled) because the index itself cannot be held.

#### Collar

*Status:* **Payoff simulation available** · *Backtesting:* No - needs futures or ETF price history and a futures cost model; payoff, Greeks and risk profile are available.

- **What it does:** Own the underlying, buy a put and sell a call: the call premium pays for the protection, capping both gain and loss.
- **Market outlook:** Neutral-to-bullish, hedged.
- **Suitable conditions:** Protecting gains cheaply.
- **Construction:** Long underlying + long OTM put + short OTM call.
- **Entry:** Enter to lock a range around the current price.
- **Exit:** Hold to expiry or roll.
- **Risk characteristics:** Upside given up above the call strike.
- **Maximum profit / loss:** Max profit and max loss both defined by the two strikes.
- **Breakevens:** Entry +/- net option premium.
- **Greeks:** Reduced delta, small gamma/vega.
- **Data requirements:** Payoff analysis works on the index level. Backtesting needs NIFTY/BANKNIFTY futures or index-ETF price history (not bundled) because the index itself cannot be held.

#### Wheel - phase 1 (cash-secured put)

*Status:* **Historical backtesting available** · *Backtesting:* Yes - simulated chains (NIFTY, BANKNIFTY) and uploaded historical option-chain CSVs.

- **What it does:** First half of the wheel: sell cash-secured puts until one finishes in the money. Index options settle in cash, so the 'assignment' step is replaced by buying the underlying (future/ETF) at that point.
- **Market outlook:** Neutral-to-bullish income.
- **Suitable conditions:** Stable or rising markets.
- **Construction:** Sell OTM put; hold cash.
- **Entry:** Sell a put each cycle.
- **Exit:** If the put finishes in the money, move to phase 2.
- **Risk characteristics:** Loss like owning the index below the strike.
- **Maximum profit / loss:** As cash-secured put.
- **Breakevens:** Strike - premium.
- **Greeks:** Long delta, short gamma, long theta.
- **Data requirements:** Index level plus an option chain: simulated (Black-Scholes) for NIFTY and BANKNIFTY, or your historical option-chain CSV.

#### Wheel - phase 2 (covered call)

*Status:* **Payoff simulation available** · *Backtesting:* No - needs futures or ETF price history and a futures cost model; payoff, Greeks and risk profile are available.

- **What it does:** Second half of the wheel: hold the underlying (future/ETF proxy) and sell covered calls until it is 'called away' (an in-the-money call at expiry), then return to phase 1.
- **Market outlook:** Neutral-to-mildly-bullish.
- **Suitable conditions:** Recovering or flat markets.
- **Construction:** Long underlying + short OTM call.
- **Entry:** Sell a call each cycle while holding the underlying.
- **Exit:** If the call finishes in the money, exit the underlying and return to phase 1.
- **Risk characteristics:** Full downside of the underlying.
- **Maximum profit / loss:** As covered call.
- **Breakevens:** Entry - premium.
- **Greeks:** Delta < 1, short gamma, long theta.
- **Data requirements:** Payoff analysis works on the index level. Backtesting needs NIFTY/BANKNIFTY futures or index-ETF price history (not bundled) because the index itself cannot be held.

