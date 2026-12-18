"""Reusable dashboard components: library picker, strategy details, schema-driven forms, tables."""

import math

import pandas as pd
import streamlit as st

from qtap.strategy_library import CATALOG, STATUSES, categories, search
from qtap.strategy_library.catalog import FIELDS, LABELS

STATUS_ICON = {"Historical backtesting available": "✅", "Payoff simulation available": "🧮",
               "Requires additional data": "📦", "Planned": "🗓️"}
PCT = {"Total Return", "CAGR", "Volatility", "Max Drawdown", "Win Rate", "Avg Trade", "Exposure", "win_rate",
       "Annualised return", "Hit rate"}


def fmt(v, key=""):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "-"
    if key in PCT:
        return f"{v:.2%}"
    if key in ("Trades", "bars", "n_trades"):
        return f"{int(v)}"
    return f"{v:,.2f}" if isinstance(v, (int, float)) else str(v)


def metrics_frame(metrics: dict[str, dict]) -> pd.DataFrame:
    keys = list(dict.fromkeys(k for m in metrics.values() for k in m))
    return pd.DataFrame({name: [fmt(m.get(k), k) for k in keys] for name, m in metrics.items()}, index=keys)


def status_badge(status: str) -> str:
    return f"{STATUS_ICON.get(status, '')} {status}"


def data_banner(source: str, detail: str = ""):
    if "SIMULATED" in str(source).upper():
        st.warning(f"**SIMULATED DATA.** Black-Scholes model prices, not NSE quotes. {detail}", icon="⚠️")
    else:
        st.info(f"**HISTORICAL DATA** - {source}. {detail}", icon="📄")


def library_picker(lab: str, key: str, default: str | None = None, implemented_only=False,
                   pick_key: str | None = None) -> str | None:
    """Category + search + status filter, then a short list of matching strategies."""
    cats = ["All categories"] + list(categories(lab))
    c1, c2, c3 = st.columns([1.2, 1.4, 1.2])
    cat = c1.selectbox("Category", cats, key=f"{key}_cat")
    q = c2.text_input("Search", key=f"{key}_q", placeholder="e.g. spread, mean reversion, volatility")
    statuses = ["Any status"] + list(STATUSES)
    status = c3.selectbox("Status", statuses, key=f"{key}_status")
    hits = search(q, lab=lab, category=None if cat == "All categories" else cat,
                  status=None if status == "Any status" else status)
    if implemented_only:
        hits = [h for h in hits if h.engine not in ("planned",)]
    if not hits:
        st.info("No strategy matches these filters.")
        return None
    keys = [h.key for h in hits]
    idx = keys.index(default) if default in keys else 0
    return st.selectbox("Strategy", keys, index=idx, key=pick_key or f"{key}_pick",
                        format_func=lambda k: f"{CATALOG[k].category} · {CATALOG[k].name}  ({STATUS_ICON.get(CATALOG[k].status, '')})")


def strategy_details(entry, expanded=True):
    with st.expander(f"About this strategy: {entry.name}", expanded=expanded):
        st.markdown(f"**Status:** {status_badge(entry.status)}  \n**Backtesting:** {entry.backtest}")
        left, right = st.columns(2)
        for i, f in enumerate(FIELDS):
            (left if i % 2 == 0 else right).markdown(f"**{LABELS[f]}.** {getattr(entry, f)}")


def _ma_editor(default: list, key: str) -> tuple[list, list]:
    df = pd.DataFrame([{"type": m["type"], "period": int(m["period"]), "visible": True} for m in default])
    edited = st.data_editor(
        df, num_rows="dynamic", hide_index=True, use_container_width=True, key=key,
        column_config={"type": st.column_config.SelectboxColumn("Type", options=["sma", "ema"], required=True),
                       "period": st.column_config.NumberColumn("Period", min_value=1, max_value=1000, step=1,
                                                               required=True),
                       "visible": st.column_config.CheckboxColumn("Show on chart", default=True)})
    rows = edited.dropna(subset=["type", "period"])
    mas = [{"type": r.type, "period": int(r.period)} for r in rows.itertuples()]
    visible = [f"{r.type.upper()} {int(r.period)}" for r in rows.itertuples() if bool(r.visible)]
    return mas, visible


def _conditions_editor(default: list, refs: list, key: str, label: str) -> list:
    ops = ["cross_above", "cross_below", "above", "below"]
    df = pd.DataFrame(default or [], columns=["op", "left", "right"])
    edited = st.data_editor(
        df, num_rows="dynamic", hide_index=True, use_container_width=True, key=key,
        column_config={"op": st.column_config.SelectboxColumn(label, options=ops, required=True),
                       "left": st.column_config.SelectboxColumn("Left", options=refs, required=True),
                       "right": st.column_config.SelectboxColumn("Right", options=refs, required=True)})
    return [{"op": r.op, "left": r.left, "right": r.right} for r in edited.dropna().itertuples()]


def schema_form(schema: list[dict], key: str) -> dict:
    """Widgets generated from a strategy's parameter schema."""
    params, visible = {}, None
    simple = [p for p in schema if p["kind"] in ("int", "float", "choice", "bool")]
    special = {p["name"]: p for p in schema if p["kind"] in ("ma_list", "conditions")}
    if "mas" in special:
        st.markdown("**Moving averages** (add or remove rows; any SMA/EMA period)")
        params["mas"], visible = _ma_editor(special["mas"]["default"], f"{key}_mas")
        refs = ["price"] + [f"{m['type'].upper()} {m['period']}" for m in params["mas"]]
        st.markdown("**Entry conditions** (all must hold on the same bar; *cross* = event on that bar)")
        params["entry"] = _conditions_editor(special["entry"]["default"], refs, f"{key}_entry", "Entry condition")
        st.markdown("**Exit conditions** (all must hold)")
        params["exit"] = _conditions_editor(special["exit"]["default"], refs, f"{key}_exit", "Exit condition")
    cols = st.columns(3)
    for i, p in enumerate(simple):
        c = cols[i % 3]
        k = f"{key}_{p['name']}"
        if p["kind"] == "bool":
            params[p["name"]] = c.checkbox(p["label"], value=bool(p["default"]), key=k, help=p["help"] or None)
        elif p["kind"] == "choice":
            params[p["name"]] = c.selectbox(p["label"], p["choices"], index=p["choices"].index(p["default"]), key=k,
                                            help=p["help"] or None)
        elif p["kind"] == "int":
            params[p["name"]] = int(c.number_input(p["label"], min_value=int(p["min"]), max_value=int(p["max"]),
                                                   value=int(p["default"]), step=1, key=k, help=p["help"] or None))
        else:
            params[p["name"]] = float(c.number_input(p["label"], min_value=float(p["min"]), max_value=float(p["max"]),
                                                     value=float(p["default"]), key=k, help=p["help"] or None))
    if visible is not None:
        params["visible"] = visible
    return params
