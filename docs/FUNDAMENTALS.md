# Company fundamentals (DalalOS)

Status: **phase 2, analytics engine.** Phase 1 is a tested client for three DalalOS REST endpoints;
phase 2 adds a deterministic analytics layer on top of it (`qtap.fundamentals.analytics`). There
is no dashboard page, AI agent or peer comparison yet, and nothing is exposed publicly.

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

## Analytics engine (phase 2)

`analyze(quarterly=..., annual=..., profile=..., holdings=...)` returns a `FundamentalAnalysis`
with sections `growth`, `profitability`, `financial_health`, `cash_flow`, `valuation`,
`shareholding` and `warnings`. Each entry is a `MetricResult`:

| Field | Meaning |
|---|---|
| `origin` | `provider_reported` (taken as reported) or `qtap_calculated` |
| `status` | `ok`, `unavailable`, `not_applicable`, `unresolved` or `not_meaningful`; only `ok` carries a value |
| `value`, `unit` | the number and its unit (`fraction`, `fraction per year`, `x`, `percent`, `percentage points`, or a currency unit from `definitions`) |
| `period_end`, `compared_period_end`, `period_label`, `period_months`, `statement_type`, `currency` | what the value refers to |
| `source`, `as_of`, `stale`, `filed_at` | provenance from DalalOS |
| `formula`, `source_fields`, `inputs` | how it was computed; `inputs` keep each raw value with its own unit |
| `explanation`, `notes` | why a metric is not `ok`, and caveats |

### Fields read (verified paths only)

| Key | Path | Verified by |
|---|---|---|
| revenue | `income.revenue_from_operations` | DalalOS financials docs example; smoke test |
| operating profit | `income.operating_income` | smoke test (`latest_period_income`, `ttm`) |
| EBITDA | `income.ebitda` | docs example; smoke test |
| net profit | `income.net_income` | docs example; smoke test |
| net profit to owners | `income.net_income_owners` | docs example; smoke test |
| EPS | `income.eps` | docs example; smoke test |
| EBIT | `income.ebit_ex_other_income` | smoke test (`ttm`); used only where a period reports it |
| total assets, equity, debt | `balance_sheet.total_assets`, `.stockholders_equity`, `.total_debt` | docs example |
| provider margins | `ratios.ebitda_margin`, `.operating_margin`, `.net_margin` (fractions) | docs example |
| valuation | profile `market.pe`, `.pb`, `.market_cap`, `.price`, `.bse_reported.*`, `identity.face_value` | smoke test |
| holdings | shareholding `periods[].*_pct`, `periods[].*_change_pp`, `latest.mf_pct` | smoke test |

### Metrics and formulas

| Metric | Formula | Origin |
|---|---|---|
| Revenue, operating profit, net profit, EPS growth: YoY | value / same-length period ending 12 months earlier - 1 (quarterly: same quarter last year) | calculated |
| ... absolute change (`<key>_change_<comparison>`) | value - earlier value, in the reported unit; reported for every comparison, including losses | calculated |
| ... QoQ | quarter / immediately preceding quarter - 1 (3-month periods only) | calculated |
| ... annual | fiscal year / previous fiscal year - 1 | calculated |
| ... CAGR | (end / start) ^ (1 / years) - 1, years = actual days between period ends / 365.25 | calculated |
| Operating, EBITDA, net margin | operating_income, ebitda, net_income / revenue_from_operations | calculated |
| Provider margins | `ratios.*` as reported | provider |
| Debt-to-equity | total_debt / stockholders_equity (same balance-sheet date; never total liabilities) | calculated |
| ROE | net_income_owners (fiscal year) / average stockholders_equity at the start and end of that year | calculated |
| ROCE | ebit_ex_other_income (fiscal year) / average (stockholders_equity + total_debt) at the start and end | calculated |
| Asset growth, equity growth | balance-sheet value / value 12 months earlier - 1 | calculated |
| P/E, P/B, market cap, price, BSE-reported ROE and margins | as reported in the profile | provider |
| Shareholding | latest `_pct` values; QoQ, 1-year and 3-year changes in percentage points; 1-year relative change (fraction) reported separately | provider / calculated |
| Provider shareholding changes | `periods[].*_change_pp` as reported (comparison period not documented) | provider |

### Comparison and data-quality rules

* Periods are compared only with the same statement type, the same length in months, and the same
  `flow_basis` / `data_basis` labels when DalalOS provides them. Responses are never merged, so
  consolidated and standalone (or quarterly and annual) figures are never mixed; a warning is
  raised when the quarterly and annual responses have different statement types.
* A missing period or figure is `unavailable`; a value that is not a plain finite number (including
  NaN, infinity or an integer too large for a float) is `unresolved`. Nothing becomes zero; a reported
  zero (e.g. zero debt) is kept as a genuine zero.
* **Percentage growth** is reported only between two positive values. From a zero base, from a loss
  to a profit, between two losses, or from a profit to a loss it is `not_meaningful`, never a
  conventional positive or negative percentage. The **absolute change** is reported separately in
  the reported unit and stays valid for losses. A fall from a positive value to exactly zero is -100 %.
* **CAGR** needs positive start and end values and a positive elapsed time; an overflowing or
  infinite result is `not_meaningful`.
* **Margins** need a positive revenue; zero or negative revenue is `not_meaningful`. A negative
  margin on positive revenue is a valid result.
* **ROE / ROCE** need a positive denominator at both the start and the end of the year (equity, or
  equity + debt); otherwise `not_meaningful`, even if the average would be positive. A loss gives a
  valid negative return.
* **Debt-to-equity** needs positive equity and non-negative debt; otherwise `not_meaningful`.
* Every calculated value passes a finiteness check: a non-finite result becomes `not_meaningful`, and
  `MetricResult` refuses an `ok` status without a finite value.
* Units come from `definitions`. Growth requires the field's unit to be defined. Two amounts are
  combined only when every word of both units is a currency or scale word ("INR", "INR crore",
  "rupees in lakh"); scales are converted (thousand, lakh, million, crore, billion) only when stated.
  Anything else (undefined, "INR per share", an unknown word, another currency) is `unresolved`.
  Percentages stay percentages; percentage-point and relative changes are separate metrics.
* Mutual-fund holdings (`latest.mf_pct`) are reported on their own and never added to DII.
* Banks and NBFCs (detected from DalalOS `company_type` / `sector` / `industry` labels, or set with
  `company_class`): operating, EBITDA and gross margin, debt-to-equity, current ratio, ROCE,
  interest coverage and free cash flow are `not_applicable`. ROE still applies. An unknown company
  type is analysed as industrial with a warning.

### Deliberately unresolved

| Metric | Why |
|---|---|
| Gross margin | no verified cost-of-goods-sold field |
| Current ratio | no verified current-assets / current-liabilities fields (`working_capital_ratios` content not documented) |
| Interest coverage | no verified interest-expense field; the value field of `interest_coverage_history` is not documented |
| Operating, investing, financing cash flow; OCF / net income; free cash flow | cash-flow field paths and the capex sign convention are not verified. The engine is ready (`CashFlowFields`) and tested with synthetic paths; it never uses investing cash flow as capex |
| Face value | reported, but its unit is not documented (raw value kept in `inputs`) |
| Pledged percentage per period | only DalalOS's own `pledged_pct_change_pp` is verified |
| Mutual-fund holding changes | MF holdings appear only under `latest`, not per period |
| ROA, provider ROCE, EV/EBITDA, sector benchmarks | not in the DalalOS profile response |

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
