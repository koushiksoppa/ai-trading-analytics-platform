# Scope, limitations and responsible use

## What this platform is

A research and analytics platform. It analyses historical market data, tests statistical
hypotheses and backtests rule-based strategies under explicit assumptions. Every number is
computed by deterministic Python code. The AI assistant selects those tools and explains
their outputs.

## What this platform is not

* It is not investment advice. Outputs describe historical data and are not
  recommendations to buy or sell any security.
* It is not a trading system. It has no broker connection and cannot place, modify or cancel
  orders. Strategies run on historical data only.
* It does not forecast prices. No model in the platform predicts future prices. The
  walk-forward ML module estimates cross-sectional ranking skill and reports how weak that
  skill is.

## Why past performance is not evidence of future profit

* Backtests fit a single historical path. Parameters that worked can stop working.
* Searching across many strategies or parameters inflates the best result (data snooping).
  Out-of-sample validation reduces this effect but does not remove it.
* Costs, slippage and liquidity in live trading are usually worse than modelled.
* Survivorship bias: the universe only contains companies that still exist today.

## The rule-based trend label

The `trend_label` (BULLISH / BEARISH / NEUTRAL) comes from fixed indicator rules: price
against the 20-day SMA and EMA, MACD against its signal line, and RSI bounds. It describes
current technical conditions. It has not been validated as a predictive signal.

## AI assistant guard rails

* All figures must come from tool outputs in the same conversation. A grounding check flags
  any number in an answer that does not match a tool output.
* The assistant cannot run arbitrary code, modify data or access the network beyond the
  configured LLM provider.
* Expensive or state-changing actions (universe-wide scans, saving reports to disk) need
  explicit human approval before they run.
* Without an OpenAI API key, the deterministic research workflow still produces a complete,
  templated report. Only the conversational assistant and the narrative summary are
  disabled.
