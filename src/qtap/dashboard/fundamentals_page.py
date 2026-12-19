"""Fundamental Analysis page: DalalOS profile, statements, shareholding, corporate actions and peers, the
deterministic analytics, and a grounded AI research note.

Private and local only. DalalOS is called only when the user presses a load button (core data, corporate
events, peers); results are kept in the session (reruns send no requests) and the client's response cache
answers repeated loads without using credits. The AI note is generated only on request, from the data
already loaded. Every figure is shown with its unit, period, statement basis and source; anything that is
not ``ok`` is shown as its status, never as a number. No DalalOS data is offered for download.
"""

import json
from html import escape

import pandas as pd
import streamlit as st

from qtap import services
from qtap.dashboard import charts
from qtap.fundamentals.analytics import SHAREHOLDING_CATEGORIES
from qtap.fundamentals.client import PERIOD_TYPES, STATEMENT_TYPES
from qtap.fundamentals.events import compare_peers, dividend_timeline, filter_actions
from qtap.fundamentals.metrics import MetricResult, convert_amount
from qtap.fundamentals.models import UnitInfo, classify_unit, number_or_none
from qtap.settings import get_settings

PERIOD_LABELS = {"quarterly": "Quarterly", "half_yearly": "Half-yearly", "annual": "Annual"}
STATEMENT_LABELS = {"auto": "Auto (DalalOS chooses)", "consolidated": "Consolidated", "standalone": "Standalone"}
STATUS_TEXT = {"unavailable": "Unavailable", "unresolved": "Unresolved", "not_applicable": "Not applicable",
               "not_meaningful": "Not meaningful"}
ORIGIN_ICON = {"provider_reported": "📄", "qtap_calculated": "🧮"}
ORIGIN_TEXT = {"provider_reported": "Reported by DalalOS", "qtap_calculated": "Calculated by QTAP"}
UNAVAILABLE = "Unavailable"
INCOME_ROWS = (("Revenue from operations", "revenue_from_operations"), ("Operating income", "operating_income"),
               ("EBITDA", "ebitda"), ("Net income", "net_income"), ("Net income to owners", "net_income_owners"),
               ("EPS", "eps"))
BALANCE_ROWS = (("Total assets", "total_assets"), ("Total liabilities", "total_liabilities"),
                ("Shareholders' equity", "stockholders_equity"), ("Total debt", "total_debt"))
HOLDING_LABELS = {"promoter_pct": "Promoter", "fii_pct": "FII", "dii_pct": "DII", "mf_pct": "Mutual funds",
                  "public_pct": "Public", "retail_and_other_pct": "Retail and other",
                  "non_promoter_pct": "Non-promoter"}
METRIC_LABELS = {"pe": "P/E", "pb": "P/B", "roe": "ROE", "roce": "ROCE", "roa": "ROA", "eps": "EPS",
                 "ebitda": "EBITDA", "qoq": "QoQ", "yoy": "YoY", "cagr": "CAGR", "pp": "(pp)", "bse": "BSE",
                 "pct": "%", "ocf": "OCF", "mf": "MF", "fii": "FII", "dii": "DII"}
CRORE = UnitInfo(section="display", field="display", unit="INR crore", kind="currency", scale="crore")
INR = UnitInfo(section="display", field="display", unit="INR", kind="currency")
NO_EXPORT = {"displaylogo": False, "modeBarButtonsToRemove": ["toImage"]}   # DalalOS data is not exported
# scoped to this page's container (class st-key-fa_page): compact cards, no table download toolbar
PAGE_CSS = """<style>
.st-key-fa_page [data-testid="stMetricValue"] { font-size: 1.45rem; }
.st-key-fa_page [data-testid="stMetricLabel"] p { font-size: 0.82rem; }
.st-key-fa_page [data-testid="stMetric"] { padding: 0.55rem 0.8rem; }
.st-key-fa_page [data-testid="stElementToolbar"] { display: none; }
.st-key-fa_page [data-testid="stTable"] { font-size: 0.86rem; }
.st-key-fa_page h3 { margin-bottom: 0.1rem; }
.st-key-fa_page .fa-cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(178px, 1fr));
  gap: 0.6rem; margin: 0.2rem 0 0.8rem 0; }
.st-key-fa_page .fa-card { border: 1px solid rgba(128, 128, 128, 0.38); border-radius: 0.55rem;
  padding: 0.6rem 0.8rem 0.55rem 0.8rem; background: rgba(128, 128, 128, 0.07); min-width: 0; }
.st-key-fa_page .fa-label { font-size: 0.82rem; font-weight: 600; opacity: 0.9; margin-bottom: 0.15rem; }
.st-key-fa_page .fa-value { font-size: 1.6rem; font-weight: 700; line-height: 1.2; overflow-wrap: anywhere; }
.st-key-fa_page .fa-card.na .fa-value { font-size: 1.05rem; font-weight: 600; opacity: 0.75; }
.st-key-fa_page .fa-unit { font-size: 0.78rem; opacity: 0.85; margin-top: 0.1rem; }
.st-key-fa_page .fa-caption { font-size: 0.74rem; opacity: 0.7; margin-top: 0.25rem; }
.st-key-fa_page .fa-origin { font-weight: 600; }
</style>"""


# ------------------------------------------------------------------ formatting
def format_indian(value: float, decimals: int = 2) -> str:
    """12345678.9 -> '1,23,45,678.90' (Indian digit grouping: thousands, then lakhs and crores)."""
    sign = "-" if value < 0 else ""
    text = f"{abs(value):.{decimals}f}"
    whole, _, frac = text.partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        whole = ",".join(([head] if head else []) + groups + [tail])
    return sign + whole + (f".{frac}" if frac else "")


def rupees(value: float, decimals: int = 2) -> str:
    return f"₹{format_indian(value, decimals)}"


def crore_text(value: float | None, unit: str | None = "INR") -> str:
    """An INR amount as '₹12,50,000 Cr', converted only when its unit is a recognised INR unit."""
    if value is None:
        return UNAVAILABLE
    kind, scale = classify_unit(unit)
    crore = convert_amount(value, UnitInfo(section="x", field="x", unit=unit, kind=kind, scale=scale), CRORE)
    return f"₹{format_indian(crore, 0)} Cr" if crore is not None else f"{format_indian(value)} {unit or ''}".strip()


def metric_label(name: str) -> str:
    """'revenue_growth_yoy' -> 'Revenue growth YoY'."""
    words = [METRIC_LABELS.get(w, w) for w in name.split("_")]
    text = " ".join(words).replace("provider ", "Reported ")
    return text[:1].upper() + text[1:]


def format_value(r: MetricResult) -> str:
    """The display text of a result: the number with its unit when ok, otherwise its status."""
    if r.status != "ok":
        return STATUS_TEXT[r.status]
    v, unit = r.value, r.unit or ""
    if unit == "fraction":
        return f"{v:.1%}"
    if unit == "fraction per year":
        return f"{v:.1%} a year"
    if unit == "x":
        return f"{v:,.2f}x"
    if unit == "percent":
        return f"{v:.2f}%"
    if unit == "percentage points":
        return f"{v:+.2f} pp"
    if classify_unit(unit)[0] == "currency":
        return f"{format_indian(v)} {unit}"
    return f"{v:,.2f} {unit}".strip()


def _help(r: MetricResult) -> str:
    parts = [ORIGIN_TEXT[r.origin] if r.status == "ok" else STATUS_TEXT[r.status]]
    if r.period_end:
        parts.append(f"period ending {r.period_end}" + (f" vs {r.compared_period_end}" if r.compared_period_end
                                                         else ""))
    if r.statement_type:
        parts.append(r.statement_type)
    if r.formula:
        parts.append(f"formula: {r.formula}")
    if r.explanation:
        parts.append(r.explanation)
    if r.source:
        parts.append(f"source: {r.source}")
    parts += r.notes
    return " · ".join(parts)


def metric_card(col, label: str, r: MetricResult | None):
    if r is None:
        col.metric(label, UNAVAILABLE, border=True, help="not calculated for the loaded data")
        return
    col.metric(f"{ORIGIN_ICON[r.origin]} {label}", format_value(r), border=True, help=_help(r))


def latest(results: list[MetricResult], name: str) -> MetricResult | None:
    """The most recent result with this name (results without a period come last)."""
    hits = [r for r in results if r.name == name]
    return max(hits, key=lambda r: (r.period_end is not None, r.period_end or 0), default=None) if hits else None


def results_table(results: list[MetricResult]) -> pd.DataFrame:
    return pd.DataFrame([{"Metric": metric_label(r.name), "Period end": r.period_end,
                          "Compared with": r.compared_period_end, "Value": format_value(r),
                          "Status": STATUS_TEXT.get(r.status, "OK"), "Origin": ORIGIN_TEXT[r.origin],
                          "Basis": r.statement_type, "Formula or reason": r.explanation or r.formula}
                         for r in results])


def _period_label(p) -> str:
    return p.fiscal_label or (p.period_end.isoformat() if p.period_end else "undated")


def _table(df: pd.DataFrame):
    """A static table: no download toolbar and no grid selection / clipboard copy (DalalOS data is not
    offered for export). Empty cells read '—'."""
    st.table(df.astype(object).where(pd.notna(df), "—").astype(str), hide_index=True)


def _plot(fig, key: str):
    st.plotly_chart(fig, width="stretch", theme="streamlit", key=key, config=NO_EXPORT)


# ------------------------------------------------------------------ statement tables
def statement_frame(fin, section: str, rows, in_crore: bool, periods: list[int]) -> tuple[pd.DataFrame, dict]:
    """A table of reported figures (one column per period) and the plotted values per row.

    Missing figures show as 'Unavailable' and unresolved shapes as 'Unresolved'; nothing is zero.
    Crore conversion is applied only when the defined unit converts exactly.
    """
    table, plotted = [], {}
    for label, field in rows:
        unit = fin.unit(section, field)
        convertible = in_crore and unit.unit and convert_amount(1.0, unit, CRORE) is not None
        shown_unit = "INR crore (converted)" if convertible else (unit.unit or "not defined")
        row, values = {"Line item": label, "Unit": shown_unit}, []
        for i in periods:
            f = fin.figure(i, section, field)
            col = _period_label(fin.periods[i])
            if f.status == "ok":
                v = convert_amount(f.value, unit, CRORE) if convertible else f.value
                row[col], value = format_indian(v), v
            else:
                row[col], value = ("Unresolved" if f.status == "unresolved" else UNAVAILABLE), None
            values.append(value)
        table.append(row)
        plotted[label] = (values, shown_unit)
    return pd.DataFrame(table), plotted


def _ordered_periods(fin) -> list[int]:
    return sorted((i for i, p in enumerate(fin.periods) if p.period_end), key=lambda i: fin.periods[i].period_end)


# ------------------------------------------------------------------ shared pieces
def _freshness_line(meta, extra: str = "") -> str:
    bits = [f"Source: {meta.source or 'not reported'}", f"as of {meta.as_of or 'not reported'}"]
    if meta.data_age_seconds is not None:
        bits.append(f"data age {meta.data_age_seconds:,.0f} s")
    bits.append("served from QTAP cache (no credits)" if meta.from_cache else
                f"fetched {meta.fetched_at or ''} (credits charged: {meta.credits_charged or 'not reported'})")
    return " · ".join(bits) + (f" · {extra}" if extra else "")


def _stale_banner(meta, section: str):
    if meta.stale:
        st.warning(f"DalalOS marks the {section} data as **stale**.", icon="⏳")


def amount_in_crore(r: MetricResult | None) -> tuple[str, str]:
    """(display text, tooltip) for a large reported amount: '₹… Cr (converted)' when the unit converts exactly."""
    if r is None or r.status != "ok":
        return (UNAVAILABLE if r is None else STATUS_TEXT[r.status]), (_help(r) if r else "")
    text = crore_text(r.value, r.unit)
    exact = f"reported value: {format_indian(r.value)} {r.unit}. {_help(r)}"
    return (f"{text} (converted)" if text.endswith(" Cr") else text), exact


def company_header(r: dict):
    """Section A: company identity, listing codes, freshness and data coverage."""
    p, match = r.get("profile"), r.get("company")
    name = (p.name if p else None) or (match.name if match else None) or r["symbol"]
    nse = (p.nse_symbol if p else None) or (match.nse_symbol if match else None)
    bse = (match.bse_code if match else None) or (str(p.bse_code) if p and p.bse_code else None)
    isin = (p.isin if p else None) or (match.isin if match else None)
    sector = (p.sector if p else None) or (match.sector if match else None)
    industry = (p.industry if p else None) or (match.industry if match else None)
    st.subheader(name)
    metas = [obj.meta for obj in (r.get("profile"), r.get("financials"), r.get("holdings")) if obj is not None]
    stale = any(m.stale for m in metas)
    as_of = max((m.as_of for m in metas if m.as_of), default=None)
    badges = [f":blue-badge[NSE: {nse}]" if nse else ":gray-badge[Not NSE-listed]",
              f":blue-badge[BSE: {bse}]" if bse else ":gray-badge[BSE code not reported]",
              f":gray-badge[ISIN: {isin}]" if isin else ":gray-badge[ISIN unavailable]",
              f":violet-badge[{sector}" + (f" · {industry}" if industry else "") + "]" if sector
              else ":violet-badge[Sector unavailable]",
              ":orange-badge[:material/schedule: Stale data]" if stale else
              ":green-badge[:material/check_circle: Fresh data]",
              f":gray-badge[As of {as_of}]" if as_of else ":gray-badge[As-of date unavailable]",
              ":gray-badge[:material/lock: Private · local only]"]
    # one line of inline badges: wraps on narrow screens instead of truncating
    st.markdown(" ".join(badges), help="Freshness combines the DalalOS stale flags of the loaded sections. DalalOS "
                                       "data is not shown on public deployments and is not offered for download.")
    st.markdown(" ".join(_coverage_badge(c) for c in services.fundamentals_coverage(r)),
                help="What DalalOS returned for this company. Not every company has every dataset.")


COVERAGE_COLOURS = {"available": "green", "unavailable": "gray", "warning": "orange", "not_loaded": "gray"}


def coverage_label(c: dict) -> str:
    item, status = c["item"], c["status"]
    if item == "Company found":
        return "Company found" if status == "available" else "Company not found"
    if item == "Recent filing":
        return "No recent filing" if status == "warning" else "Recent filing"
    if status == "not_loaded":
        return f"{item} not loaded"
    return f"{item} {'available' if status == 'available' else 'unavailable'}"


def _coverage_badge(c: dict) -> str:
    return f":{COVERAGE_COLOURS[c['status']]}-badge[{coverage_label(c)}]"


# ------------------------------------------------------------------ overview cards
def card_html(label: str, value: str, unit: str | None = None, caption: str | None = None, tooltip: str | None = None,
              origin: str | None = None, available: bool = True) -> str:
    """One KPI card: visible label, large value, unit line, caption, and a hover tooltip with source details."""
    classes = ["fa-card"] + ([] if available else ["na"]) + (
        [{"provider_reported": "fa-origin-prov", "qtap_calculated": "fa-origin-calc"}[origin]] if origin else [])
    parts = [f'<div class="{" ".join(classes)}" title="{escape(tooltip or "", quote=True)}">',
             f'<div class="fa-label">{escape(label)}</div>', f'<div class="fa-value">{escape(value)}</div>']
    if unit:
        parts.append(f'<div class="fa-unit">{escape(unit)}</div>')
    if caption or origin:
        tag = f'<span class="fa-origin">{ORIGIN_TEXT[origin]}</span>' if origin else ""
        sep = " · " if origin and caption else ""
        parts.append(f'<div class="fa-caption">{tag}{sep}{escape(caption or "")}</div>')
    return "".join(parts) + "</div>"


def cards(items: list[str]):
    st.html('<div class="fa-cards">' + "".join(items) + "</div>")


def metric_card_html(label: str, r: MetricResult | None, unit: str | None = None) -> str:
    """A card for a MetricResult: the value only when ok, otherwise its status and reason (never a zero)."""
    if r is None:
        return card_html(label, UNAVAILABLE, caption="not calculated for the loaded data", available=False)
    when = f"as of {r.as_of}" if r.origin == "provider_reported" and r.as_of else (
        f"period ending {r.period_end}" if r.period_end else "")
    if r.status != "ok":
        return card_html(label, STATUS_TEXT[r.status], caption=r.explanation or when, tooltip=_help(r),
                         origin=r.origin, available=False)
    return card_html(label, format_value(r), unit=unit, caption=when, tooltip=_help(r), origin=r.origin)


def _price_text(value: float, currency: str | None) -> str:
    return rupees(value) if currency == "INR" else f"{format_indian(value)} {currency or ''}".strip()


def overview(r: dict):
    p = r["profile"]
    if p is None:
        st.error(r["errors"].get("profile", "The company profile could not be loaded."))
        return
    _stale_banner(p.meta, "profile")
    val, market, currency = r["analysis"].valuation, p.market, p.market_currency
    trade_date = market.get("trade_date")
    # ---- Section B: market snapshot
    st.markdown("##### Market snapshot")
    price, cap = latest(val, "price"), latest(val, "market_cap")
    items = []
    if price and price.status == "ok":
        items.append(card_html("Last price", _price_text(price.value, currency),
                               unit=f"{currency} per share (market currency)", caption=f"trade date {trade_date}",
                               tooltip=_help(price), origin="provider_reported"))
    else:
        items.append(metric_card_html("Last price", price))
    if cap and cap.status == "ok":
        text, exact = amount_in_crore(cap)
        items.append(card_html("Market capitalisation", text.replace(" (converted)", ""),
                               unit="INR crore, converted from the reported INR value"
                               if text.endswith("(converted)") else cap.unit,
                               caption=f"as of {cap.as_of}" if cap.as_of else None, tooltip=exact,
                               origin="provider_reported"))
    else:
        items.append(metric_card_html("Market capitalisation", cap))
    week = market.get("week52") if isinstance(market.get("week52"), dict) else {}
    week_help = (f"DalalOS market.week52_high / week52_low; validity: {week.get('validity', 'not reported')}; "
                 f"as of {week.get('as_of', 'not reported')}; source {market.get('source', 'not reported')}")
    for label, key, sub in (("52-week high", "week52_high", "high"), ("52-week low", "week52_low", "low")):
        value, _ = number_or_none(market.get(key, week.get(sub)))
        items.append(card_html(label, UNAVAILABLE, caption="not reported", tooltip=week_help, available=False)
                     if value is None else
                     card_html(label, _price_text(value, currency), unit=f"{currency} per share (market currency)",
                               caption=f"as of {week.get('as_of')}" if week.get("as_of") else None,
                               tooltip=week_help, origin="provider_reported"))
    face = latest(val, "face_value")
    raw_face = face.inputs[0].value if face and face.inputs else None
    items.append(card_html("Face value", UNAVAILABLE if raw_face is None else str(raw_face),
                           unit="unit not documented by DalalOS", caption="as reported",
                           tooltip="identity.face_value exactly as reported; DalalOS does not document its unit",
                           origin="provider_reported" if raw_face is not None else None,
                           available=raw_face is not None))
    cards(items)
    st.caption("Price change is not shown: DalalOS does not document the unit of market.change / pct_change.")
    # ---- Section C: valuation
    st.markdown("##### Valuation and returns")
    h = r["analysis"].financial_health
    cards([metric_card_html("P/E", latest(val, "pe"), unit="times (price ÷ earnings per share)"),
           metric_card_html("P/B", latest(val, "pb"), unit="times (price ÷ book value per share)"),
           metric_card_html("ROE (BSE-reported)", latest(val, "bse_reported_roe"), unit="percent of equity"),
           metric_card_html("ROE (annual)", latest(h, "roe"), unit="percent of average equity"),
           metric_card_html("ROCE (annual)", latest(h, "roce"), unit="percent of average capital employed"),
           metric_card_html("EV/EBITDA", latest(val, "ev_ebitda"), unit="times"),
           metric_card_html("Operating margin (BSE)", latest(val, "bse_reported_operating_margin"),
                            unit="percent of revenue"),
           metric_card_html("Net margin (BSE)", latest(val, "bse_reported_net_margin"), unit="percent of revenue")])
    latest_period = p.latest_fiscal_label or (p.latest_period_end.isoformat() if p.latest_period_end else None)
    st.caption(f"Latest reported period: {latest_period or 'not reported'} "
               f"({p.fundamentals_statement_type or 'basis not reported'}). Hover a card for its source and formula. "
               + _freshness_line(p.meta))


def valuation_section(r: dict):
    a = r["analysis"]
    if r["profile"] is None:
        st.error(r["errors"].get("profile", "The company profile could not be loaded."))
        return
    st.caption("📄 reported by DalalOS · 🧮 calculated by QTAP. Missing valuation figures are not recalculated.")
    v, h = a.valuation, a.financial_health
    c = st.columns(4)
    metric_card(c[0], "P/E", latest(v, "pe"))
    metric_card(c[1], "P/B", latest(v, "pb"))
    metric_card(c[2], "ROE · BSE", latest(v, "bse_reported_roe"))
    metric_card(c[3], "ROE · QTAP", latest(h, "roe"))
    c = st.columns(4)
    metric_card(c[0], "ROCE · QTAP", latest(h, "roce"))
    metric_card(c[1], "ROCE · reported", latest(v, "roce_reported"))
    metric_card(c[2], "EV/EBITDA", latest(v, "ev_ebitda"))
    metric_card(c[3], "Sector bench.", latest(v, "sector_benchmarks"))
    with st.expander("All valuation results"):
        _table(results_table(v))


def statements_section(r: dict, dark: bool):
    fin = r["financials"]
    if fin is None:
        st.error(r["errors"].get("financials", "The financial statements could not be loaded."))
        return
    _stale_banner(fin.meta, "financial statements")
    served = fin.served_statement_type or "not reported"
    scope = f"Requested **{fin.requested_statement_type}**, served **{served}**"
    if fin.statement_scope.reason:
        scope += f" ({fin.statement_scope.reason})"
    st.markdown(f"{PERIOD_LABELS.get(fin.requested_period_type, fin.requested_period_type)} statements · "
                f"{scope} · currency **{fin.currency or 'not reported'}**")
    if fin.scope_mismatch:
        st.warning(f"DalalOS served {served} statements although {fin.requested_statement_type} was requested.")
    if fin.periods_with_other_statement_type:
        st.warning("Some periods carry a different statement type; they are never compared with the others.")
    in_crore = st.toggle("Show amounts in INR crore (converted from the reported unit where exact)", value=True,
                         key="fa_crore", help="Only amounts whose unit is a recognised INR unit are converted; "
                                              "switch off to see the values exactly as reported.")
    order = _ordered_periods(fin)
    labels = [_period_label(fin.periods[i]) for i in order]
    st.markdown("##### Income statement")
    income, plotted = statement_frame(fin, "income", INCOME_ROWS, in_crore, order)
    _table(income)
    rev, rev_unit = plotted["Revenue from operations"]
    ni, ni_unit = plotted["Net income"]
    if any(v is not None for v in rev + ni):
        series = {"Revenue from operations": rev, "Net income": ni} if rev_unit == ni_unit else \
            {"Revenue from operations": rev}
        _plot(charts.fundamentals_bars(labels, series, rev_unit, "Revenue and net income", dark), "fa_income_chart")
    st.markdown("##### Balance sheet")
    with_bs = [i for i in order if fin.periods[i].balance_sheet]
    if with_bs:
        bs, _ = statement_frame(fin, "balance_sheet", BALANCE_ROWS, in_crore, with_bs)
        _table(bs)
        st.caption("Balance sheets are generally filed half-yearly; periods without one are left out of this table, "
                   "never shown as zero.")
    else:
        st.info("No balance sheet in the loaded periods. DalalOS balance sheets are generally half-yearly: "
                "load half-yearly or annual data.")
    st.markdown("##### Cash flow")
    st.caption("Cash-flow statements come with annual data. Their DalalOS field paths are not yet verified, so "
               "cash-flow figures are not shown (see docs/FUNDAMENTALS.md).")
    with st.expander("Periods loaded"):
        _table(pd.DataFrame([{"Period": _period_label(p), "Period end": p.period_end,
                                    "Months": p.months, "Basis": p.statement_type, "Filed": p.filed_at,
                                    "Source": p.source, "Balance sheet": p.balance_sheet_available,
                                    "Cash flow": p.cash_flow_available} for p in (fin.periods[i] for i in order)]))
    st.caption(_freshness_line(fin.meta, f"{fin.returned_rows} of {fin.total_rows} periods returned"
                               if fin.total_rows else ""))


def growth_section(r: dict, dark: bool):
    a, fin = r["analysis"], r["financials"]
    if fin is None:
        st.error(r["errors"].get("financials", "The financial statements could not be loaded."))
        return
    g, prof = a.growth, a.profitability
    pt = fin.requested_period_type
    cmp_ = {"quarterly": "yoy", "half_yearly": "yoy", "annual": "annual"}[pt]
    st.caption("Growth compares the same period length (quarterly: the same quarter a year earlier). Between a "
               "loss and a profit a percentage is 'Not meaningful'; the absolute change is in the table below.")
    c = st.columns(4)
    tag = {"yoy": "YoY", "annual": "annual"}[cmp_]
    metric_card(c[0], f"Revenue {tag}", latest(g, f"revenue_growth_{cmp_}"))
    metric_card(c[1], f"Net profit {tag}", latest(g, f"net_profit_growth_{cmp_}"))
    metric_card(c[2], f"EPS {tag}", latest(g, f"eps_growth_{cmp_}"))
    if pt == "annual":
        metric_card(c[3], "Revenue CAGR", latest(g, "revenue_cagr"))
    elif pt == "quarterly":
        metric_card(c[3], "Revenue QoQ", latest(g, "revenue_growth_qoq"))
    else:
        c[3].metric("Revenue CAGR", "Load annual data", border=True, help="CAGR is calculated on annual periods")
    c = st.columns(4)
    metric_card(c[0], "Op. margin", latest(prof, "operating_margin"))
    metric_card(c[1], "EBITDA margin", latest(prof, "ebitda_margin"))
    metric_card(c[2], "Net margin", latest(prof, "net_margin"))
    metric_card(c[3], "Reported net margin", latest(prof, "provider_net_margin"))
    order = _ordered_periods(fin)
    labels = [_period_label(fin.periods[i]) for i in order]
    ends = [fin.periods[i].period_end for i in order]
    series = {}
    for name, label in (("operating_margin", "Operating margin"), ("ebitda_margin", "EBITDA margin"),
                        ("net_margin", "Net margin")):
        by_end = {x.period_end: x.value for x in prof if x.name == name and x.status == "ok"}
        series[label] = [by_end.get(e) for e in ends]
    if any(v is not None for vs in series.values() for v in vs):
        _plot(charts.fundamentals_lines(labels, series, "Margin (QTAP-calculated)", "Profitability trend", dark,
                                        percent_fraction=True), "fa_margin_chart")
    with st.expander("All growth and profitability results"):
        _table(results_table(g + prof))


def health_section(r: dict):
    a = r["analysis"]
    if r["financials"] is None:
        st.error(r["errors"].get("financials", "The financial statements could not be loaded."))
        return
    if a.company_class == "financial":
        st.info("Bank / NBFC: industrial-company metrics (debt-to-equity, ROCE, current ratio, interest coverage, "
                "free cash flow, operating and EBITDA margins) are shown as not applicable.", icon="🏦")
    h = a.financial_health
    c = st.columns(4)
    metric_card(c[0], "Debt-to-equity", latest(h, "debt_to_equity"))
    metric_card(c[1], "ROE, annual", latest(h, "roe"))
    metric_card(c[2], "ROCE, annual", latest(h, "roce"))
    metric_card(c[3], "Assets YoY", latest(h, "asset_growth_yoy"))
    c = st.columns(4)
    metric_card(c[0], "Equity YoY", latest(h, "equity_growth_yoy"))
    metric_card(c[1], "Current ratio", latest(h, "current_ratio"))
    metric_card(c[2], "Interest cover", latest(h, "interest_coverage"))
    if not h or all(x.name in ("current_ratio", "interest_coverage") for x in h):
        st.caption("No balance sheets in the loaded periods: load half-yearly or annual data for these metrics.")
    with st.expander("All financial-health results"):
        _table(results_table(h))


def holdings_table(sh: list[MetricResult]) -> pd.DataFrame:
    """One row per category: latest holding and its changes. MF and pledges are separate rows, never added."""
    not_per_period = "Unavailable"
    rows = []
    for cat in (*SHAREHOLDING_CATEGORIES[:3], "mf_pct", *SHAREHOLDING_CATEGORIES[3:], "pledged_pct"):
        current = latest(sh, cat)
        if current is None:
            continue
        label = "Promoter pledged" if cat == "pledged_pct" else HOLDING_LABELS.get(cat, cat)
        row = {"Category": f"{ORIGIN_ICON[current.origin]} {label}", "Latest": format_value(current)}
        for span in ("qoq", "1y", "3y"):
            change = latest(sh, f"{cat}_change_{span}_pp")
            row[f"🧮 Change {span} (pp)"] = format_value(change) if change else not_per_period
        rel = latest(sh, f"{cat}_relative_change_1y")
        row["🧮 Relative change 1y (%)"] = format_value(rel) if rel else not_per_period
        rows.append(row)
    return pd.DataFrame(rows)


def shareholding_section(r: dict, dark: bool):
    hold = r["holdings"]
    if hold is None:
        st.error(r["errors"].get("holdings", "The shareholding pattern could not be loaded."))
        return
    _stale_banner(hold.meta, "shareholding")
    sh = r["analysis"].shareholding
    dated = sorted((p for p in hold.periods if p.period_end), key=lambda p: p.period_end)
    quarter = dated[-1].period_end if dated else None
    st.caption(f"Latest reporting quarter: **{quarter or 'not reported'}**. Percentages of total shares as "
               "reported by DalalOS. Categories overlap and are never added together; mutual funds are shown on "
               "their own and are not added to DII.")
    if dated:
        labels = [p.period_end.isoformat() for p in dated]
        series = {HOLDING_LABELS[k]: [p.values.get(k) for p in dated] for k in SHAREHOLDING_CATEGORIES
                  if k in HOLDING_LABELS and any(p.values.get(k) is not None for p in dated)}
        _plot(charts.fundamentals_lines(labels, series, "% of shares", "Ownership trend", dark, suffix="%"),
              "fa_holding_chart")
    st.markdown("**Holdings and changes** — percentage points (pp) are differences of percentages; the relative "
                "change is a separate figure. 📄 reported by DalalOS · 🧮 calculated by QTAP.")
    _table(holdings_table(sh))
    st.caption(_freshness_line(hold.meta))


# ------------------------------------------------------------------ corporate actions and dividends (phase 4)
ABSENT = "—"   # a descriptive field DalalOS did not send (not a missing figure)


def _source_cell(url, reason) -> str:
    return url or (f"no link: {reason}" if reason else ABSENT)


def _or_dash(value):
    return ABSENT if value is None else value


def corporate_actions_section(r: dict, dark: bool):
    if r.get("corporate_actions") is None and r.get("dividends") is None:
        c1, c2 = st.columns([1, 3])
        years = c1.selectbox("History (years)", services.CORPORATE_ACTION_YEARS, index=2, key="fa_events_years",
                             help="DalalOS clips the range to your plan's history (Free 3 years, Plus 5, Pro 10).")
        c2.caption("Corporate actions and dividends are loaded separately to conserve credits: two requests "
                   "(1 credit each, 0 when there is no data), cached afterwards.")
        if c2.button("Load corporate actions and dividends", key="fa_events_load"):
            with st.spinner("Loading corporate actions and dividends..."):
                try:
                    loaded = services.load_corporate_events(r["symbol"], years)
                except services.ServiceError as exc:
                    st.error(str(exc))
                    return
            r.update(corporate_actions=loaded["corporate_actions"], dividends=loaded["dividends"],
                     events_errors=loaded["errors"], events_years=years)
            st.rerun()  # redraw without the load controls
        else:
            return
    for key, message in (r.get("events_errors") or {}).items():
        st.error(f"{key.replace('_', ' ').capitalize()}: {message}")
    ca, dv = r.get("corporate_actions"), r.get("dividends")
    if ca is not None:
        _stale_banner(ca.meta, "corporate actions")
        st.markdown(f"##### Corporate actions · last {r.get('events_years')} years")
        present = sorted({a.event_type for a in ca.actions if a.event_type})
        dated = [a.ex_date for a in ca.actions if a.ex_date]
        c1, c2 = st.columns([1.4, 1])
        types = c1.multiselect("Event types", present, default=present, key="fa_ca_types")
        span = c2.date_input("Ex-date range", value=(min(dated), max(dated)) if dated else (), key="fa_ca_dates",
                             help="Actions without an ex-date are hidden while a date range is set.")
        start, end = (span[0], span[1]) if isinstance(span, (tuple, list)) and len(span) == 2 else (None, None)
        shown = filter_actions(ca.actions, types, start, end) if types else []
        _table(pd.DataFrame([{
            "Ex-date": _or_dash(a.ex_date), "Event": _or_dash(a.event_type), "Sub-type": _or_dash(a.sub_type),
            "Ratio (as reported)": _or_dash(a.ratio_text), "Amount (as reported)": ABSENT if a.amount is None
            else format_indian(a.amount), "Record date": _or_dash(a.record_date),
            "Payment date": _or_dash(a.payment_date), "Purpose (as reported)": _or_dash(a.raw_purpose),
            "Source": _source_cell(a.source_url, a.source_url_reason)}
            for a in shown]))
        st.caption(f"{len(shown)} of {len(ca.actions)} actions shown. Ratios, amounts and purposes are shown exactly "
                   "as reported; QTAP does not derive split factors or adjusted prices."
                   + (" More actions exist beyond the first page (not loaded)." if ca.next_cursor else ""))
        st.caption(_freshness_line(ca.meta))
    if dv is not None:
        _stale_banner(dv.meta, "dividends")
        st.markdown("##### Dividends")
        c = st.columns(3)
        c[0].metric("📄 Trailing 12-month dividend", "Unavailable" if dv.trailing_12m_dividend is None else
                    f"{rupees(dv.trailing_12m_dividend)} / share", border=True,
                    help="As reported by DalalOS (rupees per share).")
        c[1].metric("📄 Dividends in history", f"{len(dv.dividends)}", border=True)
        c[2].metric("Dividend yield", "Not shown", border=True,
                    help="The provider documentation gives conflicting units for the yield, and QTAP does not "
                         "derive one without a verified definition.")
        timeline = dividend_timeline(dv.dividends)
        if timeline:
            _plot(charts.fundamentals_bars([d.ex_date.isoformat() for d in timeline],
                                           {"Dividend per share": [d.amount for d in timeline]},
                                           "₹ per share (reported)", "Ex-date timeline", dark), "fa_div_chart")
        a, b = st.columns([1.3, 1])
        with a:
            _table(pd.DataFrame([{
                "Ex-date": d.ex_date, "Type": d.type, "₹ per share": rupees(d.amount) if d.amount is not None else
                ("Declared as % of face value (no ₹ amount)" if d.amount_status == "amount_unavailable"
                 else STATUS_TEXT.get(d.amount_status, UNAVAILABLE)), "Record date": _or_dash(d.record_date),
                "Payment date": _or_dash(d.payment_date), "Source": _source_cell(d.source_url, d.source_url_reason)}
                for d in dv.dividends]))
        with b:
            _table(pd.DataFrame([{"Fiscal year": t.fy, "Total ₹ per share": UNAVAILABLE if t.total is None
                                        else rupees(t.total), "Dividends": t.count} for t in dv.annual_totals]))
            st.caption("Annual totals as reported by DalalOS.")
        st.caption(_freshness_line(dv.meta))


# ------------------------------------------------------------------ peers (phase 4)
PEER_COLUMNS = (("market_cap", "Market cap (₹ Cr)"), ("price", "Price (₹)"), ("pe", "P/E"), ("pb", "P/B"),
                ("revenue_ttm", "Revenue TTM (₹ Cr)"), ("net_income_ttm", "Net income TTM (₹ Cr)"),
                ("net_margin", "Net margin"), ("roe", "ROE"), ("roa", "ROA"), ("roce", "ROCE"),
                ("debt_to_equity", "Debt/equity"))


def _peer_cell(metric: str, value, withheld: str | None) -> str:
    if value is None:
        return "Not comparable" if withheld and "basis" in withheld else UNAVAILABLE
    if metric in ("market_cap", "revenue_ttm", "net_income_ttm"):
        return crore_text(value, "INR")
    if metric == "price":
        return rupees(value)
    if metric in ("net_margin", "roe", "roa", "roce"):
        return f"{value:.1%}"
    return f"{value:,.2f}x"


def peers_section(r: dict, dark: bool):
    if r.get("peers") is None:
        c1, c2 = st.columns([1, 3])
        limit = c1.selectbox("Peers", services.PEER_LIMITS, index=1, key="fa_peers_limit")
        c2.caption("Peer comparison is loaded separately to conserve credits: one request to DalalOS /peers, cached "
                   "afterwards. The purpose-specific relevant-peers route is not used.")
        if c2.button("Load peer comparison", key="fa_peers_load"):
            with st.spinner("Loading peers..."):
                try:
                    loaded = services.load_peers(r["symbol"], limit)
                except services.ServiceError as exc:
                    st.error(str(exc))
                    return
            r.update(peers=loaded["peers"], peers_errors=loaded["errors"])
            st.rerun()
        else:
            return
    for message in (r.get("peers_errors") or {}).values():
        st.error(f"Peers: {message}")
    peers = r.get("peers")
    if peers is None:
        return
    _stale_banner(peers.meta, "peer comparison")
    st.caption(f"Peer group: {peers.grain or 'not reported'} = {peers.grain_value or 'not reported'}"
               + (" (widened)" if peers.grain_widened else "") + (" · market-cap banded" if peers.size_banded else "")
               + f" · {len(peers.rows) if peers.peer_count is None else peers.peer_count} peers. TTM-based figures "
               "are compared only when the peer's TTM basis matches the query company's.")
    comps = compare_peers(peers)
    _table(pd.DataFrame([{
        "Company": ("★ " if c.row.is_query else "") + (c.row.name or c.row.nse_symbol or "Name unavailable"),
        "Symbol": c.row.nse_symbol, "TTM basis": c.row.ttm_basis or "not reported",
        "Basis vs query": "query company" if c.row.is_query else c.basis.replace("_", " "),
        **{label: _peer_cell(m, c.comparable.get(m), c.withheld.get(m)) for m, label in PEER_COLUMNS}}
        for c in comps]))
    pe_rows = [(c.row.nse_symbol or c.row.name, c.comparable.get("pe")) for c in comps if c.comparable.get("pe")]
    if len(pe_rows) > 1:
        _plot(charts.fundamentals_bars([s for s, _ in pe_rows], {"P/E (reported)": [v for _, v in pe_rows]}, "P/E (x)",
                                       "P/E of comparable peers", dark, height=300), "fa_peer_pe")
    if peers.peer_medians:
        st.caption("Peer medians (reported by DalalOS): " + ", ".join(
            f"{metric_label(k)} {('' if v is None else (f'{v:.1%}' if k in ('net_margin', 'roe') else f'{v:,.2f}x'))}"
            .strip() for k, v in peers.peer_medians.items()))
    with st.expander("Why some peer figures are not shown"):
        _table(pd.DataFrame([{"Company": c.row.name or c.row.nse_symbol, "Metric": metric_label(m),
                                    "Reason": reason} for c in comps for m, reason in c.withheld.items()]))
    st.caption(_freshness_line(peers.meta) + (" · more peers beyond the first page (not loaded)"
                                              if peers.next_cursor else ""))


# ------------------------------------------------------------------ AI research note (phase 5)
def ai_section(r: dict):
    settings = get_settings()
    st.caption("A research note written by the configured LLM from a deterministic digest of the data already "
               "loaded on this page. It makes no DalalOS request, has no tools, and every figure is checked "
               "against the digest. Load corporate actions and peers first to include them.")
    if not settings.llm_configured:
        st.info(f"{settings.llm_status} The deterministic analysis above works without it. For local use set "
                "`LLM_PROVIDER=groq` and `GROQ_API_KEY=<your-key>` in `.env` and restart.", icon="🤖")
        return
    st.caption(f"Model: {settings.provider_label} · {settings.llm_model}")
    report_key = (r["symbol"], r.get("period_type"), r.get("statement_type"), r.get("limit"),
                  r.get("corporate_actions") is not None, r.get("peers") is not None)
    if st.button("Generate Fundamental Research Report", type="primary", key="fa_ai_generate"):
        with st.spinner("Writing the research note..."):
            try:
                st.session_state["fa_report"] = (report_key, services.fundamental_research_report(r))
            except services.ServiceError as exc:
                st.error(str(exc))
                return
    stored = st.session_state.get("fa_report")
    if stored is None or stored[0][0] != r["symbol"]:
        return
    if stored[0] != report_key:
        st.info("The loaded data changed since this note was written. Generate it again to include the changes.",
                icon="🔄")
    rep = stored[1]
    g = rep["grounding"]
    if g["grounded"]:
        st.success(f"All {g['numbers_checked']} figures in the note match the digest.", icon="✅")
    else:
        st.warning("Figures not found in the digest (treat as unverified): " + ", ".join(g["ungrounded_numbers"]),
                   icon="⚠️")
    if rep["policy_flags"]:
        st.warning("The note contains recommendation-like language, which QTAP does not provide: "
                   + ", ".join(rep["policy_flags"]), icon="⚠️")
    if rep["missing_sections"]:
        st.caption("Sections missing from the note: " + ", ".join(rep["missing_sections"]))
    with st.container(border=True):
        st.markdown(rep["report"])
    st.caption(f"{rep['disclaimer']} Model: {rep['provider']} · {rep['model']} · run {rep['run_id'][:8]}.")
    with st.expander("Digest sent to the model"):
        st.text(json.dumps(rep["digest"], indent=2, ensure_ascii=False))   # plain text: no copy button


# ------------------------------------------------------------------ sources
def sources_section(r: dict):
    rows = []
    for key, label in (("profile", "Company profile"), ("financials", "Financial statements"),
                       ("holdings", "Shareholding"), ("corporate_actions", "Corporate actions"),
                       ("dividends", "Dividends"), ("peers", "Peers")):
        obj = r.get(key)
        if obj is None:
            detail = r["errors"].get(key) or (r.get("events_errors") or {}).get(key) or \
                (r.get("peers_errors") or {}).get(key) or "not loaded"
            rows.append({"Section": label, "Status": "error" if detail != "not loaded" else "not loaded",
                         "Detail": detail})
            continue
        m = obj.meta
        rows.append({"Section": label, "Status": "stale" if m.stale else "ok", "Endpoint": m.endpoint,
                     "Source": m.source, "As of": m.as_of, "Data age (s)": m.data_age_seconds,
                     "Provider cached at": m.cached_at, "Fetched by QTAP": m.fetched_at,
                     "From QTAP cache": m.from_cache, "Credits charged": m.credits_charged,
                     "Basis": getattr(obj, "served_statement_type", None)})
    _table(pd.DataFrame(rows))
    for w in r["analysis"].warnings:
        st.warning(w)
    st.caption("DalalOS data is shown for private, local research only: it is not published, exported or "
               "redistributed. Exchange-derived and valuation figures carry the provider's own terms.")


# ------------------------------------------------------------------ company search
def match_label(m) -> str:
    codes = " · ".join(x for x in (f"NSE {m.nse_symbol}" if m.nse_symbol else None,
                                   f"BSE {m.bse_code}" if m.bse_code else None, m.isin) if x)
    return f"{m.name or 'Name unavailable'} — {codes or 'no identifiers'}"


def search_panel():
    """Search the full DalalOS company universe; returns the selected ``CompanyMatch`` or None."""
    st.markdown("##### Find a company")
    with st.form("fa_search_form", border=False):
        c1, c2, c3 = st.columns([3, 0.9, 0.9], vertical_alignment="bottom")
        query = c1.text_input("Company name, NSE symbol, BSE code or ISIN", key="fa_query",
                              placeholder="e.g. Tata Consultancy, TCS, 532540 or INE467B01029")
        limit = c2.selectbox("Results", services.FUNDAMENTALS_SEARCH_LIMITS, key="fa_search_limit")
        submitted = c3.form_submit_button("Search", key="fa_search_submit", width="stretch")
    if submitted:
        with st.spinner("Searching DalalOS..."):
            try:
                st.session_state["fa_search"] = services.search_fundamental_companies(query, limit)
                st.session_state.pop("fa_search_error", None)
            except services.ServiceError as exc:
                st.session_state["fa_search_error"] = str(exc)
                st.session_state.pop("fa_search", None)
    if err := st.session_state.get("fa_search_error"):
        st.error(err)
        return None
    found = st.session_state.get("fa_search")
    if found is None:
        st.caption("Searches the full DalalOS company universe (NSE- and BSE-listed), independently of the "
                   "backtesting universe. Each search is one request; results are cached.")
        return None
    if not found.shape_resolved:
        st.warning("DalalOS returned search results in an unrecognised shape; no company is shown.")
    if not found.matches:
        st.info(f"No company matches “{found.query}”. Try the full name, NSE symbol, BSE code or ISIN.")
        return None
    if found.typo_suggestion:
        st.info(f"No exact match for “{found.query}”: DalalOS suggests the closest names below.")
    if found.duplicate_names:
        st.warning("Several companies share a name (" + ", ".join(found.duplicate_names) + "): choose by ISIN, NSE "
                   "symbol or BSE code.", icon="⚠️")
    _table(pd.DataFrame([{"Company": m.name, "NSE": m.nse_symbol, "BSE": m.bse_code, "ISIN": m.isin,
                          "Sector": m.sector, "Industry": m.industry, "Type": m.company_type,
                          "Listing": m.listing} for m in found.matches]))
    usable = [m for m in found.matches if m.identifier]
    if not usable:
        st.warning("None of the matches has an ISIN, NSE symbol or BSE code, so none can be loaded.")
        return None
    ids = list(dict.fromkeys(m.identifier for m in usable))
    by_id = {m.identifier: m for m in reversed(usable)}
    picked = st.radio(f"Select a company ({len(ids)} of {len(found.matches)} matches)", ids,
                      format_func=lambda i: match_label(by_id[i]), key="fa_pick")
    return by_id.get(picked)


# ------------------------------------------------------------------ page
def render(dark=False):
    with st.container(key="fa_page"):
        st.html(PAGE_CSS)
        _render(dark)


def _render(dark: bool):
    st.header("Fundamental Analysis")
    st.caption("Company fundamentals from DalalOS with QTAP's deterministic analytics. Private and local only. "
               "Not investment advice.")
    access = services.fundamentals_access()
    if access["status"] == "blocked":
        st.warning(access["message"], icon="🔒")
        return
    if access["status"] == "not_configured":
        st.info(f"{access['message']} Add `DALALOS_API_KEY=<your-key>` to your local `.env` and restart the "
                "dashboard. See docs/FUNDAMENTALS.md.", icon="🔑")
        return

    company = search_panel()
    c2, c3, c4 = st.columns([1, 1.2, 0.9])
    period_type = c2.selectbox("Period", PERIOD_TYPES, format_func=PERIOD_LABELS.get, key="fa_period")
    statement_type = c3.selectbox("Statement basis", STATEMENT_TYPES, format_func=STATEMENT_LABELS.get,
                                  key="fa_statement")
    limit = c4.select_slider("History", services.FUNDAMENTALS_HISTORY_LIMITS, value=8, key="fa_limit",
                             help="Number of reporting periods requested")
    identifier = company.identifier if company else None
    config = (identifier, period_type, statement_type, limit)
    if st.button("Load Fundamental Analysis", type="primary", key="fa_load", disabled=identifier is None,
                 help=None if identifier else "Search for a company and select it first."):
        with st.spinner("Loading from DalalOS (cached responses are reused)..."):
            try:
                loaded = services.load_fundamentals(*config)
                loaded["company"] = company
                st.session_state["fa_result"] = (config, loaded)
                st.session_state.pop("fa_error", None)
            except services.ServiceError as exc:
                st.session_state["fa_error"] = str(exc)
                st.session_state.pop("fa_result", None)
    if err := st.session_state.get("fa_error"):
        st.error(err)
        return
    stored = st.session_state.get("fa_result")
    if stored is None:
        st.info("Search for a company, select it and press **Load Fundamental Analysis**. Data is fetched only "
                "then, and repeated loads are answered from the local cache.")
        return
    if stored[0] != config:
        st.info("Selections changed since the last load. Press **Load Fundamental Analysis** to update.", icon="🔄")
    r = stored[1]
    company_header(r)
    for key, message in r["errors"].items():
        st.error(f"{key.capitalize()}: {message}")
    tabs = st.tabs(["Overview", "Valuation", "Statements", "Growth & profitability", "Financial health",
                    "Shareholding", "Corporate actions", "Peers", "AI analysis", "Sources"])
    with tabs[0]:
        overview(r)
    with tabs[1]:
        valuation_section(r)
    with tabs[2]:
        statements_section(r, dark)
    with tabs[3]:
        growth_section(r, dark)
    with tabs[4]:
        health_section(r)
    with tabs[5]:
        shareholding_section(r, dark)
    with tabs[6]:
        corporate_actions_section(r, dark)
    with tabs[7]:
        peers_section(r, dark)
    with tabs[8]:
        ai_section(r)
    with tabs[9]:
        sources_section(r)
