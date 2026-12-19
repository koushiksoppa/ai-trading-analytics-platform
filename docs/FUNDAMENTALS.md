# Company fundamentals (DalalOS)

Status: **phase 1, API foundation.** A tested client for three DalalOS REST endpoints. There is
no dashboard page, AI agent, valuation or peer comparison yet, and nothing is exposed publicly.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DALALOS_API_KEY` | unset | Bearer key (environment, `.env` or Streamlit secrets). Never logged or cached |
| `DALALOS_BASE_URL` | `https://mcp.dalalos.in/v1` | Must be `https://` |
| `DALALOS_TIMEOUT_SECONDS` | `15` | Connect/read timeout per request |
| `DALALOS_CACHE_TTL_HOURS` | `24` | How long successful responses are reused (`0` disables the cache) |
| `DALALOS_CACHE_DIR` | `data/app/dalalos_cache` | On-disk cache (gitignored) |

A key found in Streamlit secrets, or `PUBLIC_DEPLOYMENT=true`, marks the data as hosted
(`Settings.dalalos_public_access_blocked`). Later phases must not show DalalOS data publicly
until its usage permissions are confirmed.

## Usage

```python
from qtap.fundamentals import DalalOSClient

with DalalOSClient.from_settings() as client:
    profile = client.profile("TCS")                       # "TCS.NS" also accepted
    fin = client.financials("TCS", period_type="quarterly", statement_type="consolidated", limit=2)
    auto = client.financials("TCS")                       # API defaults: quarterly, auto
    holders = client.shareholding("TCS", limit=2)

fin.scope_mismatch               # an explicit consolidated/standalone request was served differently
auto.served_statement_type       # the type DalalOS chose for an auto request
fin.figure(0, "income", "revenue")  # value, status (ok | missing | unresolved) and unit from definitions
fin.meta.source, fin.meta.stale, fin.meta.as_of, fin.meta.from_cache
```

## Behaviour

* **Endpoints:** `GET /stocks/{symbol}/profile`, `/stocks/{symbol}/financials`,
  `/stocks/{symbol}/shareholding` (`limit`).
* **Financials parameters** (official documentation):

  | Parameter | Values | Default |
  |---|---|---|
  | `period_type` | `quarterly`, `half_yearly`, `annual` | `quarterly` |
  | `statement_type` | `auto`, `consolidated`, `standalone` | `auto` |
  | `limit` | positive integer | server default |

  Values are case-insensitive in QTAP (normalised to lowercase) and anything else is refused
  before a request is sent. The client always sends both parameters explicitly, so the cache key
  is unambiguous.
* **Errors:** typed, user-safe exceptions for 400, 401, 402 (credits used up), 403, 404, 409, 429,
  5xx, timeouts, connection failures and malformed envelopes. The key is redacted from every
  message and exceptions are not chained to request objects.
* **Retries:** only 429, only when the server sends `Retry-After` (at most once, at most 30 s).
  Nothing else is retried, to conserve credits.
* **Envelope:** `status` must be `success` with a `data` object, or `success` with
  `reason_code: no_data` (an empty result). Anything else is rejected.
* **Metadata kept:** `source`, `stale`, `data_age_seconds`, `cached_at`, `as_of`, `freshness`,
  `reason_code`, the credits header of the original fetch, and whether the result came from
  QTAP's cache.
* **Statement scope:** requested vs served (`statement_scope.requested/served/reason`) is kept.
  For an explicit `consolidated` or `standalone` request, `scope_mismatch` flags a different served
  type and `require_scope_match=True` turns it into an error. With `auto`, DalalOS chooses; the
  choice is `served_statement_type` and is never a mismatch. `auto`, consolidated and standalone
  responses are cached under different keys and never mixed.
* **Missing data** stays `None`. A value that is not a plain number is reported as *unresolved*
  and kept raw. Nothing is replaced with zero.
* **Units** are read only from `definitions[section][field].unit`. A figure without a definition
  has `unit=None` and kind `unknown`. A scale (crore, lakh, ...) is reported only if the unit text
  names it. INR crore is never assumed.
* **Cache:** successful responses only, keyed by path and query parameters (never the key), in
  memory and on disk, with a TTL.

## Data semantics (official documentation)

* **Quarterly** periods provide the P&L (income statement).
* **Balance sheets** are generally filed **half-yearly**, so quarterly periods often have no
  balance sheet (`balance_sheet` is `null`, `balance_sheet_available` is `false`). Request
  `half_yearly` or `annual` for balance-sheet figures; a missing balance sheet is reported as
  missing, never as zero.
* **Cash-flow statements** come with **annual** financial data.
* **Banks and NBFCs** have company-specific financial schemas: their `income` and
  `balance_sheet` fields differ from those of other companies. Later phases must read each
  company's fields and `definitions` rather than assume a common set; a field a company does not
  report is `missing`.

## Sources for the schema

* DalalOS REST docs: <https://dalalos.in/docs/rest-api> (envelope, status and reason codes,
  `no_data`) and <https://dalalos.in/data-api/company-financials> (amounts in rupees, ratios as
  fractions, per-field `definitions`).
* Official financials documentation (supplied for this phase): `period_type` and
  `statement_type` values and defaults, and the data semantics above.
* Field paths observed in the TCS smoke test (three requests, 3 credits). Test fixtures copy those
  paths with synthetic values.

## Unresolved fields (not guessed)

| Item | What is unknown | Current handling |
|---|---|---|
| Values inside `income`, `balance_sheet`, `ratios` | Whether every value is a plain number (some may be objects) | Numbers are parsed; anything else is `unresolved` and kept raw |
| `definitions` unit vocabulary | The exact unit strings DalalOS uses | Raw string kept; coarse kind (currency, fraction, percent, per share) only from words in it |
| `identity.face_value` | Type and unit | Kept raw, not interpreted |
| Bank / NBFC field names | The schemas are company-specific (confirmed); the actual field names are not documented | Raw blocks kept; any field not reported is `missing` |
| Paging | `data.page.first_key` / `last_key` are lists; cursor parameter not documented | Not used; `total_rows`, `returned_rows` and `truncated` are kept |
| `Retry-After` on 429 | Not documented whether it is sent | Retried only if present |
| `X-DalalOS-Credits-Charged` | Observed as `1` per request; not documented | Stored as a string on the original fetch |
| `mf_pct` per period | Seen only under `latest`, not in each period | Per-period values cover the observed `_pct` fields |
| Shareholding units | No `definitions` block observed | Documented as percentages (fields end in `_pct`) |
