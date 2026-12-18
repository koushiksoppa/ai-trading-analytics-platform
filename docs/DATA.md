# Data sources and limitations

## Bundled snapshot (`data/raw/nse_{open,high,low,close,volume}.csv`)

| Series | Source | Coverage | Notes |
|---|---|---|---|
| 32 NIFTY 50 constituents | Yahoo Finance, split/dividend adjusted | 2015-01-01 to 2026-12-15, daily | **Survivorship bias:** today's members only |
| NIFTY 50 (`^NSEI`) | Yahoo Finance | same | Index volume is indicative |
| NIFTY BANK (`^NSEBANK`) | Yahoo Finance, added in v4 | 2015-01-01 to 2026-12-15, 2,947 rows | Validated (see below); 4 NIFTY trading days without BANKNIFTY data are left empty |

All analyses are reproducible offline from the snapshot. `python -m qtap download` refreshes the
universe and changes every result. `python -m qtap add-index SYMBOL` adds one index without
touching existing series.

### BANKNIFTY validation (`docs/data_nsebank_validation.json`)

* Hard checks, all passed: no duplicate dates, all prices positive, no High < Low, no missing closes.
* Close always inside the High-Low range.
* Daily moves above 8% on 8 dates: 2019-09-20 (corporate tax cut), March-April 2020 (COVID), and
  2021-02-01 (budget). These match real market events.
* Calendar: 4 NIFTY trading days have no BANKNIFTY observation. They stay empty and are never filled.
* Existing series were verified unchanged after the import (maximum absolute difference 0).

## Uploaded data

* **Equity OHLCV CSV** (Datasets & Knowledge page or `POST /datasets`): validated for dates,
  positive prices, High >= Low and duplicates. Large one-day jumps are flagged as possible
  unadjusted splits.
* **Option-chain CSV** (Options Strategy Lab): required columns are `timestamp, underlying, expiry,
  strike, option_type, close, underlying_price`. Optional: `open, high, low, volume,
  open_interest, implied_volatility, bid, ask`. Unusable rows are dropped and counted, never
  repaired by guessing. Intraday timestamps are supported, and bars outside 09:15-15:30 IST are
  ignored by the backtester.

## Simulated option chains

Generated from a historical index series (`^NSEI` or `^NSEBANK`):
* Prices: Black-Scholes, with one flat volatility equal to trailing 21-day realised volatility
  times a multiplier.
* Listed expiries: the next weekly expiries plus three monthly expiries.

Every quote and result is labelled `SIMULATED`. These are **not NSE quotes**: there is no skew,
no event premium and no liquidity limit.

## What is not available

| Needed for | Data |
|---|---|
| Genuine historical options backtests | Licensed NSE option-chain history (daily or intraday) |
| 0DTE / 9:20 AM / intraday expiry-day templates | Timestamped intraday option chains |
| VWAP and intraday equity strategies | Intraday OHLCV with volume |
| Covered call, protective put, collar, wheel backtests | NIFTY/BANKNIFTY futures or index-ETF history |
| Point-in-time index membership (survivorship-free) | Historical constituent lists |
| Short-option margin | NSE SPAN + exposure margin files or a broker calculator |
