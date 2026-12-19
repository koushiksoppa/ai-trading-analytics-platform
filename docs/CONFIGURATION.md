# Configuration

Settings are read from environment variables, a local `.env` file (never committed) or Streamlit
secrets, in that order of precedence. See `.env.example`.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` or `groq`. Selects the key, model and endpoint used for chat, tool calling, report summaries and run records |
| `OPENAI_API_KEY` | unset | OpenAI key (provider `openai`) |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI chat model |
| `GROQ_API_KEY` | unset | Groq key (provider `groq`) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq chat model |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | Groq's OpenAI-compatible endpoint (must be `https://`) |
| `RAG_EMBEDDINGS` | `local` | `local` (TF-IDF, offline) or `openai` (OpenAI provider only; Groq falls back to `local`) |
| `DALALOS_API_KEY` | unset | DalalOS key for company fundamentals (see [FUNDAMENTALS.md](FUNDAMENTALS.md)) |
| `DALALOS_BASE_URL` / `DALALOS_TIMEOUT_SECONDS` / `DALALOS_CACHE_TTL_HOURS` | `https://mcp.dalalos.in/v1` / `15` / `24` | Endpoint, timeout and response-cache lifetime |
| `PUBLIC_DEPLOYMENT` | `false` | `true` keeps the AI assistant disabled on an internet-facing deployment |
| `DATABASE_URL` | `sqlite:///data/app/qtap.db` | Any SQLAlchemy URL |
| `API_TOKEN` | unset | If set, the API requires an `X-API-Key` header (except `/health`) |

## LLM providers

Both providers go through the OpenAI Python SDK; Groq uses its OpenAI-compatible endpoint. The
assistant stays disabled, with a message saying why, when the selected provider has no key, the key
is malformed (quotes, spaces, placeholder text, too short), `LLM_PROVIDER` is unknown, or AI access
is blocked for a public deployment. Keys are never logged, stored, shown or returned by the API.

**Local `.env`, Groq example** (placeholders only):

```bash
LLM_PROVIDER=groq
GROQ_API_KEY=<your-groq-api-key>
GROQ_MODEL=openai/gpt-oss-120b
GROQ_BASE_URL=https://api.groq.com/openai/v1
```

**Streamlit secrets** (`.streamlit/secrets.toml` locally, which is gitignored, or the app's *Secrets*
panel on Streamlit Community Cloud). Root-level keys, read explicitly through `st.secrets`:

```toml
LLM_PROVIDER = "groq"
GROQ_API_KEY = "<your-groq-api-key>"
GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
```

**Public AI access is disabled.** A key found in Streamlit secrets is treated as a shared, hosted
key: the app reports the provider as configured but keeps the assistant and AI summaries off, even
if Streamlit also exports the secret as an environment variable. `PUBLIC_DEPLOYMENT=true` does the
same on other hosts. This stays in place until per-user usage controls (authentication, rate limits
and quotas) are implemented and verified: a shared key on an open public app would let anyone spend
it.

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
