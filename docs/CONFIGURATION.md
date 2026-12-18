# Configuration

Settings are read from environment variables or a local `.env` file (never committed). See
`.env.example`.

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | unset | Enables the conversational assistant and AI report summaries |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat model for tool calling |
| `RAG_EMBEDDINGS` | `local` | `local` (TF-IDF, offline) or `openai` |
| `DATABASE_URL` | `sqlite:///data/app/qtap.db` | Any SQLAlchemy URL |
| `API_TOKEN` | unset | If set, the API requires an `X-API-Key` header (except `/health`) |

## Files you may want to edit

| File | What it controls | Verify against |
|---|---|---|
| `src/qtap/options/contract_specs.json` | Lot sizes, strike steps, expiry weekday, weekly expiries and the holiday list, each with an `effective_from` date. BANKNIFTY's `index_symbol` (`^NSEBANK`) enables simulation | NSE F&O circulars |
| `src/qtap/options/costs.py` (`CostModel` defaults) | Brokerage, STT, exchange and SEBI charges, stamp duty, GST, assumed spread, slippage ticks | Current statutory rates and your broker's tariff |
| `src/qtap/config.py` | Equity universe, sectors, risk-free rate (6.5%), default commission (3 bps) and slippage (5 bps), `INDICES` | Your research assumptions |

Every value in `contract_specs.json` is marked `"verified": false`. The defaults are the
maintainer's best understanding, not checked against official sources.

## Per-run settings (UI, API, CLI)

* **Execution model:** `signal_close` (default) or `next_open`. See BACKTESTING.md.
* **Costs:** commission and slippage in bps per unit of turnover (equity), or a `CostModel` (options).
* **Sizing:** fixed % of capital, or a volatility target (equity); fixed lots, or % of equity at max loss (options).
* **Timeframe:** daily, weekly (Friday close) or monthly (month-end close).
