"""Equity & Technical Strategy Lab: library -> details -> configuration -> chart -> backtest."""

import pandas as pd
import streamlit as st

from qtap import services
from qtap.dashboard import charts
from qtap.dashboard.components import data_banner, library_picker, metrics_frame, schema_form, strategy_details
from qtap.strategy_library import get

EXECUTION_LABELS = {"signal_close": "Signal close (default): fill at the signal bar's close",
                    "next_open": "Next bar open: fill at the following open"}
TIMEFRAMES = {"daily": "Daily", "weekly": "Weekly", "monthly": "Monthly"}


def render(instrument: str, commission: float, slippage: float, dark=False):
    catalog = services.equity_strategy_catalog()
    key = library_picker("equity", "eq_lib", default="ma_rules")
    if key is None:
        return
    entry = get(key)
    strategy_details(entry, expanded=False)
    if key not in catalog:
        if key == "pairs":
            _pairs(commission, slippage, dark)
        elif key == "ma_crossover":
            st.info("The original state-based SMA crossover lives in the **Single backtest** and **Out-of-sample "
                    "validation** tabs; the configurable version is *Moving-average rules* in this library.")
        else:
            st.warning(f"{entry.name}: {entry.data}")
        return

    c1, c2, c3, c4 = st.columns(4)
    timeframe = c1.selectbox("Timeframe", list(TIMEFRAMES), format_func=TIMEFRAMES.get, key="eq_tf")
    start = c2.date_input("From", pd.Timestamp("2015-01-01"), key="eq_start")
    end = c3.date_input("To", pd.Timestamp("2026-12-15"), key="eq_end")
    capital = c4.number_input("Initial capital (₹)", 10_000, 1_000_000_000, 1_000_000, 50_000, key="eq_cap")
    if start >= end:
        st.error("The start date must be before the end date.")
        return
    with st.container(border=True):
        st.markdown(f"**Configure: {catalog[key]['name']}**")
        params = schema_form(catalog[key]["params"], f"eq_{key}")
        c1, c2, c3 = st.columns(3)
        execution = c1.selectbox("Execution", list(EXECUTION_LABELS), format_func=EXECUTION_LABELS.get,
                                 key="eq_exec")
        sizing = c2.selectbox("Position sizing", ["fixed_fraction", "vol_target"],
                              index=0 if catalog[key]["sizing_default"] == "fixed_fraction" else 1, key=f"eq_sz_{key}",
                              format_func={"fixed_fraction": "Fixed % of capital",
                                           "vol_target": "Volatility target"}.get)
        if sizing == "fixed_fraction":
            sizing_kw = {"position_pct": c3.slider("Capital per position (%)", 5, 100, 100, 5, key="eq_pct")}
        else:
            sizing_kw = {"target_vol": c3.slider("Target volatility (%)", 2, 40, 15, 1, key="eq_tv")}
    try:
        r = services.run_equity_strategy(instrument, key, params, timeframe, str(start), str(end), sizing, sizing_kw,
                                         float(capital), commission, slippage, execution)
    except services.ServiceError as exc:
        st.error(f"Cannot run this configuration: {exc}")
        return
    _show(r, dark)


def _show(r: dict, dark: bool):
    data_banner(r["data_source"], f"{r['instrument']}, {r['timeframe']} bars, {r['window_start']} to {r['window_end']}.")
    m, b = r["metrics"], r["benchmark"]["metrics"]
    k = st.columns(4)
    k[0].metric("Total return", f"{m['Total Return']:.1%}", f"B&H {b['Total Return']:.1%}", delta_color="off",
                delta_arrow="off")
    k[1].metric("CAGR", f"{m['CAGR']:.1%}" if m["CAGR"] is not None else "-")
    k[2].metric("Sharpe", f"{m['Sharpe']:.2f}" if m["Sharpe"] is not None else "-",
                f"B&H {b['Sharpe']:.2f}" if b["Sharpe"] is not None else None, delta_color="off", delta_arrow="off")
    k[3].metric("Max drawdown", f"{m['Max Drawdown']:.1%}" if m["Max Drawdown"] is not None else "-")
    k = st.columns(4)
    k[0].metric("Trades", m["Trades"])
    k[1].metric("Win rate", f"{m['Win Rate']:.0%}" if m["Win Rate"] is not None else "-")
    k[2].metric("Profit factor", f"{m['Profit Factor']:.2f}" if m["Profit Factor"] is not None else "-")
    k[3].metric("Sortino", f"{m['Sortino']:.2f}" if m["Sortino"] is not None else "-")
    st.caption(f"Execution: {r['execution']}. Costs: {r['costs']}. "
               + (f"{r['extra']['deferred_fills']} fills deferred (missing opens). " if r["extra"].get("deferred_fills") else "")
               + " ".join(r["notes"]))
    overlays = list(r["chart"]["overlays"])
    show = st.multiselect("Lines on chart", overlays, default=overlays, key="eq_show")
    st.plotly_chart(charts.strategy_chart(r["chart"], f"{r['instrument']} - {r['name']}", dark, show),
                    use_container_width=True, theme="streamlit")
    a, b2 = st.columns(2)
    with a:
        st.plotly_chart(charts.lines({r["name"]: r["series"]["equity"], r["benchmark"]["name"]:
                                      r["series"]["benchmark_equity"]}, "Equity vs buy & hold (₹)", None, dark,
                                     log=True, height=300), use_container_width=True, theme="streamlit")
    with b2:
        st.plotly_chart(charts.drawdown(r["series"]["drawdown"], "Drawdown", dark), use_container_width=True,
                        theme="streamlit")
    if r["monthly_returns"]["years"]:
        st.plotly_chart(charts.monthly_heatmap(r["monthly_returns"], "Monthly returns", dark),
                        use_container_width=True, theme="streamlit")
    st.dataframe(metrics_frame({r["name"]: m, r["benchmark"]["name"]: b}), use_container_width=True)
    with st.expander(f"Trade history ({len(r['trades'])})"):
        if r["trades"]:
            st.dataframe(pd.DataFrame(r["trades"]).iloc[::-1], hide_index=True, use_container_width=True)
        else:
            st.info("No trades in this window.")


def _pairs(commission, slippage, dark):
    tickers = services.snapshot_tickers()
    c1, c2, c3 = st.columns(3)
    y = c1.selectbox("Instrument Y", tickers, index=tickers.index("HDFCBANK.NS"), key="pr_y")
    x = c2.selectbox("Instrument X", tickers, index=tickers.index("ICICIBANK.NS"), key="pr_x")
    start = c3.date_input("From", pd.Timestamp("2021-01-01"), key="pr_start")
    c1, c2, c3 = st.columns(3)
    entry = c1.number_input("Entry |z|", 0.5, 5.0, 2.0, 0.1, key="pr_e")
    exit_ = c2.number_input("Exit |z|", 0.0, 4.0, 0.5, 0.1, key="pr_x2")
    stop = c3.number_input("Stop |z|", 1.0, 10.0, 4.0, 0.1, key="pr_s")
    try:
        r = services.run_pairs_strategy(y, x, str(start), None, entry, exit_, stop, commission_bps=commission,
                                        slippage_bps=slippage)
    except services.ServiceError as exc:
        st.error(str(exc))
        return
    data_banner(r["data_source"])
    st.caption(r["cointegration"]["interpretation"])
    st.plotly_chart(charts.lines({"Spread z-score": r["spread_zscore"]}, "Spread z-score", None, dark, height=260),
                    use_container_width=True, theme="streamlit")
    st.plotly_chart(charts.lines({r["name"]: r["series"]["equity"]}, "Equity (₹)", None, dark, height=280),
                    use_container_width=True, theme="streamlit")
    st.dataframe(metrics_frame({r["name"]: r["metrics"]}), use_container_width=True)


def index_comparison(dark=False):
    st.caption("NIFTY 50 (^NSEI) and NIFTY BANK (^NSEBANK) daily history from the validated snapshot. Only dates "
               "where both traded are compared; a missing series is reported, never substituted.")
    c1, c2 = st.columns(2)
    tf = c1.selectbox("Timeframe", list(TIMEFRAMES), format_func=TIMEFRAMES.get, key="ix_tf")
    start = c2.date_input("From", pd.Timestamp("2015-01-01"), key="ix_start")
    try:
        c = services.index_comparison(("^NSEI", "^NSEBANK"), str(start), None, tf)
    except services.ServiceError as exc:
        st.error(str(exc))
        return
    for m in c["missing"]:
        st.warning(f"{m['instrument']}: {m['reason']}")
    st.plotly_chart(charts.lines(c["rebased"], "Rebased to 100", None, dark, log=True), use_container_width=True,
                    theme="streamlit")
    k = st.columns(3)
    k[0].metric("Return correlation", f"{c['correlation']:.2f}")
    k[1].metric("BANKNIFTY beta to NIFTY", f"{c['beta_second_on_first']:.2f}")
    k[2].metric("Common bars", c["common_bars"])
    st.plotly_chart(charts.lines({"63-bar rolling correlation": c["rolling_correlation_63"]},
                                 "Rolling correlation", None, dark, height=260), use_container_width=True,
                    theme="streamlit")
    st.dataframe(metrics_frame(c["metrics"]), use_container_width=True)
