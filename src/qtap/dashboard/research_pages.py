"""Strategy Comparison, Backtesting & Research, and Portfolio Analytics pages."""

import json

import pandas as pd
import streamlit as st

from qtap import services
from qtap.dashboard import charts
from qtap.dashboard.components import fmt, metrics_frame

PRESETS = {
    "MA configurations on NIFTY": [
        {"kind": "equity", "instrument": "^NSEI", "strategy": "ma_rules", "name": "SMA 14/26",
         "params": json.dumps({"mas": [{"type": "sma", "period": 14}, {"type": "sma", "period": 26}],
                               "entry": [{"op": "cross_above", "left": "SMA 14", "right": "SMA 26"}],
                               "exit": [{"op": "cross_below", "left": "SMA 14", "right": "SMA 26"}]})},
        {"kind": "equity", "instrument": "^NSEI", "strategy": "ma_rules", "name": "EMA 9/21",
         "params": json.dumps({"mas": [{"type": "ema", "period": 9}, {"type": "ema", "period": 21}],
                               "entry": [{"op": "cross_above", "left": "EMA 9", "right": "EMA 21"}],
                               "exit": [{"op": "cross_below", "left": "EMA 9", "right": "EMA 21"}]})},
        {"kind": "equity", "instrument": "^NSEI", "strategy": "ma_rules", "name": "EMA 9/21 + SMA 200 filter",
         "params": "{}"},
    ],
    "Bollinger standard deviations": [
        {"kind": "equity", "instrument": "^NSEI", "strategy": "bollinger_reversion", "name": f"BB {k} SD",
         "params": json.dumps({"k": k, "entry_rule": "reentry"})} for k in (1.5, 2.0, 2.5, 3.0)],
    "NIFTY vs BANKNIFTY (Donchian breakout)": [
        {"kind": "equity", "instrument": i, "strategy": "donchian_breakout", "name": f"{i} breakout", "params": "{}"}
        for i in ("^NSEI", "^NSEBANK")],
    "Technical strategies on NIFTY": [
        {"kind": "equity", "instrument": "^NSEI", "strategy": s, "name": s, "params": "{}"}
        for s in ("macd", "rsi", "momentum", "volatility_breakout", "trend_vol_target")],
    "Options research templates (simulated NIFTY)": [
        {"kind": "options", "instrument": "NIFTY", "strategy": t, "name": t, "params": "{}"}
        for t in ("dte45_short_strangle", "high_iv_iron_condor", "low_iv_long_straddle")],
}


def _specs_from_table(df: pd.DataFrame, start: str) -> list[dict]:
    specs = []
    for i, row in enumerate(df.dropna(subset=["kind", "instrument", "strategy"]).itertuples(), 1):
        try:
            params = json.loads(row.params or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"row {i}: parameters are not valid JSON ({exc.msg})") from exc
        name = row.name if isinstance(row.name, str) and row.name else f"{row.strategy} ({row.instrument})"
        if row.kind == "equity":
            specs.append({"kind": "equity", "instrument": row.instrument, "strategy": row.strategy, "params": params,
                          "name": name, "start": start})
        elif row.kind == "options":
            from qtap.options.templates import TEMPLATES
            spec = {"kind": "options", "underlying": row.instrument, "name": name, "start": start, "config": params}
            spec["template" if row.strategy in TEMPLATES else "strategy"] = row.strategy
            specs.append(spec)
        elif row.kind == "pairs":
            y, x = str(row.instrument).split("/")
            specs.append({"kind": "pairs", "instrument_y": y.strip(), "instrument_x": x.strip(), "name": name,
                          "start": start, **params})
        else:
            raise ValueError(f"row {i}: kind must be equity, options or pairs")
    return specs


def render_compare(dark=False):
    st.header("Strategy comparison")
    st.caption("Compare equity rules, pairs and options strategies on one window, one capital base and the stated "
               "costs. Differences in data or assumptions are listed under each comparison.")
    preset = st.selectbox("Start from a preset", list(PRESETS), key="cmp_preset")
    table = pd.DataFrame(PRESETS[preset])
    edited = st.data_editor(
        table, num_rows="dynamic", hide_index=True, use_container_width=True, key=f"cmp_table_{preset}",
        column_config={
            "kind": st.column_config.SelectboxColumn("Kind", options=["equity", "options", "pairs"], required=True),
            "instrument": st.column_config.TextColumn("Instrument / underlying (pairs: Y/X)", required=True),
            "strategy": st.column_config.TextColumn("Strategy or template key", required=True),
            "name": st.column_config.TextColumn("Label"),
            "params": st.column_config.TextColumn("Parameters (JSON)")})
    c1, c2, c3 = st.columns(3)
    start = c1.date_input("From", pd.Timestamp("2020-01-01"), key="cmp_start")
    capital = c2.number_input("Initial capital (₹)", 10_000, 1_000_000_000, 1_000_000, 50_000, key="cmp_cap")
    common = c3.toggle("Common window only", value=True, key="cmp_common")
    if not st.button("Run comparison", type="primary", key="cmp_run"):
        st.info("Edit the table (strategy keys are listed in the Strategy Library) and run the comparison.")
        return
    try:
        c = services.compare_strategies_payload(_specs_from_table(edited, str(start)), float(capital), common)
    except (ValueError, services.ServiceError) as exc:
        st.error(str(exc))
        return
    st.session_state["cmp_result"] = c
    _show_compare(c, dark)


def _show_compare(c: dict, dark: bool):
    st.subheader(f"Comparison window {c['window_start']} to {c['window_end']}")
    for d in c["disclosures"]:
        st.warning(d, icon="ℹ️")
    names = list(c["metrics"])
    slots = {n: i for i, n in enumerate(names)}
    st.plotly_chart(charts.lines(c["equity"], "Equity (₹, net of costs)", None, dark, log=True, slots=slots),
                    use_container_width=True, theme="streamlit")
    st.plotly_chart(charts.drawdowns(c["drawdown"], "Drawdown", dark), use_container_width=True, theme="streamlit")
    st.dataframe(metrics_frame(c["metrics"]), use_container_width=True)
    pick = st.selectbox("Monthly returns and trade distribution for", names, key="cmp_detail")
    a, b = st.columns(2)
    with a:
        if c["monthly"][pick]["years"]:
            st.plotly_chart(charts.monthly_heatmap(c["monthly"][pick], f"{pick}: monthly returns", dark),
                            use_container_width=True, theme="streamlit")
    with b:
        st.plotly_chart(charts.trade_histogram(c["trade_distribution"][pick], pick, dark, slots[pick] % 8),
                        use_container_width=True, theme="streamlit")
    with st.expander("Assumptions per strategy"):
        st.dataframe(pd.DataFrame(c["assumptions"]).T, use_container_width=True)


def _parse_grid(text: str) -> dict:
    """'entry_n: 20, 55, 100; exit_n: 10, 20' -> {'entry_n': [20, 55, 100], 'exit_n': [10, 20]}"""
    grid = {}
    for part in [p for p in text.split(";") if p.strip()]:
        if ":" not in part:
            raise ValueError(f"'{part.strip()}' needs the form name: v1, v2")
        name, values = part.split(":", 1)
        vals = []
        for v in values.split(","):
            v = v.strip()
            if not v:
                continue
            try:
                vals.append(int(v) if v.lstrip("-").isdigit() else float(v))
            except ValueError:
                vals.append(v)
        if not vals:
            raise ValueError(f"no values for {name.strip()}")
        grid[name.strip()] = vals
    if not grid:
        raise ValueError("enter at least one parameter")
    return grid


DEFAULT_GRIDS = {"donchian_breakout": "entry_n: 20, 55, 100; exit_n: 10, 20", "macd": "fast: 8, 12; slow: 21, 26",
                 "momentum": "lookback: 63, 126, 252", "rsi": "period: 7, 14, 21",
                 "bollinger_reversion": "k: 1.5, 2, 2.5, 3", "zscore_reversion": "window: 10, 20, 40",
                 "volatility_breakout": "k: 1.5, 2, 3", "trend_vol_target": "period: 50, 100, 200",
                 "ma_rules": "stop_value: 3, 5, 8"}


def render_research(dark=False):
    st.header("Backtesting & research validation")
    st.caption("How much should a backtest be trusted? Parameters are chosen on training data only, checked on a "
               "validation period, and reported once on an untouched test period, with sensitivity, stability, "
               "regime and Monte Carlo diagnostics.")
    catalog = services.equity_strategy_catalog()
    c1, c2, c3 = st.columns(3)
    inst = c1.selectbox("Instrument", services.snapshot_tickers(), index=services.snapshot_tickers().index("^NSEI"),
                        key="rv_inst")
    key = c2.selectbox("Strategy", list(catalog), format_func=lambda k: catalog[k]["name"], key="rv_key")
    objective = c3.selectbox("Objective", ["Sharpe", "Sortino", "CAGR", "Calmar"], key="rv_obj")
    grid_text = st.text_input("Parameter grid (name: values; separate parameters with ';')",
                              DEFAULT_GRIDS.get(key, ""), key=f"rv_grid_{key}")
    if not st.button("Run validation", type="primary", key="rv_run"):
        st.info("Choose a strategy and grid, then run. A 3-6 combination grid takes several seconds.")
        _risk_neutral_check()
        return
    try:
        r = services.validation_report(inst, key, {}, _parse_grid(grid_text), objective=objective,
                                       monte_carlo_paths=300)
    except (ValueError, services.ServiceError) as exc:
        st.error(str(exc))
        return
    s = r["split"]
    st.warning(r["warning"], icon="⚠️")
    k = st.columns(4)
    k[0].metric("Chosen parameters", ", ".join(f"{a}={b}" for a, b in s["chosen_params"].items()))
    k[1].metric(f"Train {objective}", fmt(s["train_score"]))
    k[2].metric(f"Validation {objective}", fmt(s["validation_score"]))
    k[3].metric(f"Test {objective} (untouched)", fmt(s["test_metrics"].get(objective)),
                f"rank {s['test_rank_among_all']} of {s['n_candidates']}", delta_color="off", delta_arrow="off")
    st.caption(f"Train to {s['split']['train_end']}, validation to {s['split']['validation_end']}, test to "
               f"{s['split']['end']}. {s['note']}")
    st.dataframe(pd.DataFrame(s["candidates"]), use_container_width=True, hide_index=True)
    a, b = st.columns(2)
    with a:
        st.markdown("**Walk-forward (re-selected every window)**")
        st.plotly_chart(charts.lines({"Walk-forward OOS": r["walk_forward"]["equity"]}, None, None, dark,
                                     height=260), use_container_width=True, theme="streamlit")
        st.dataframe(metrics_frame({"walk-forward": r["walk_forward"]["metrics"]}), use_container_width=True)
    with b:
        st.markdown("**Parameter stability**")
        stab = r["stability"]
        st.metric("Share of grid with positive score", f"{stab['share_positive']:.0%}")
        st.metric("Share within 25% of best", f"{stab['share_within_25pct_of_best']:.0%}")
        st.caption(stab["note"])
    st.markdown("**Cost and slippage sensitivity** (same signals, re-costed)")
    st.dataframe(metrics_frame(r["cost_sensitivity"]), use_container_width=True)
    st.dataframe(metrics_frame(r["slippage_sensitivity"]), use_container_width=True)
    st.markdown("**Market regimes** (trend = price vs 200-bar SMA; volatility vs its expanding median)")
    st.dataframe(pd.DataFrame(r["regimes"]).T.map(lambda v: fmt(v)) if r["regimes"] else pd.DataFrame(),
                 use_container_width=True)
    mc = r["monte_carlo"]
    st.markdown(f"**Monte Carlo** - {mc['measure']} ({mc['paths']} paths)")
    st.dataframe(pd.DataFrame({k: mc[k] for k in ("cagr", "max_drawdown", "terminal_wealth")}).map(fmt),
                 use_container_width=True)
    if r["bootstrap_trades"]:
        bt = r["bootstrap_trades"]
        st.caption(f"Trade bootstrap ({bt['n_trades']} trades): probability of a losing sequence "
                   f"{bt['prob_loss']:.0%}. {bt['measure']}.")
    _risk_neutral_check()


def _risk_neutral_check():
    from qtap.research.validation import risk_neutral_mc_price
    with st.expander("Risk-neutral Monte Carlo pricing check (not a return forecast)"):
        c = st.columns(5)
        S = c[0].number_input("Spot", 100.0, 1e6, 22000.0, key="rn_s")
        K = c[1].number_input("Strike", 100.0, 1e6, 22000.0, key="rn_k")
        days = c[2].number_input("Days", 1, 730, 30, key="rn_d")
        vol = c[3].number_input("Volatility", 0.01, 2.0, 0.15, key="rn_v")
        typ = c[4].selectbox("Type", ["CALL", "PUT"], key="rn_t")
        out = risk_neutral_mc_price(typ, S, K, days / 365, vol, n_paths=100_000)
        st.write(f"MC price {out['mc_price']:.2f} ± {out['std_error']:.2f} vs Black-Scholes "
                 f"{out['black_scholes']:.2f}. {out['measure']}.")


def render_portfolio(dark=False):
    st.header("Portfolio analytics")
    st.caption("Allocation, sizing overlays and risk monitoring on trailing windows (no look-ahead). Figures are "
               "estimates, not exchange or broker margin requirements.")
    tickers = services.snapshot_tickers()
    insts = st.multiselect("Instruments", tickers, ["TCS.NS", "HDFCBANK.NS", "ITC.NS", "RELIANCE.NS", "SUNPHARMA.NS",
                                                    "LT.NS"], key="pa_insts")
    c1, c2, c3, c4 = st.columns(4)
    method = c1.selectbox("Allocator", ["risk_parity", "hrp", "min_variance", "inverse_vol", "equal_weight",
                                        "max_sharpe"], key="pa_m")
    rebalance = c2.selectbox("Rebalance", ["monthly", "quarterly", "weekly"], key="pa_r")
    vt = c3.slider("Vol target (%; 0 = off)", 0, 30, 10, key="pa_vt")
    kelly = c4.slider("Kelly fraction (0 = off)", 0.0, 1.0, 0.25, 0.05, key="pa_k")
    if len(insts) < 2:
        st.info("Pick at least two instruments.")
        return
    try:
        p = services.portfolio_analytics(insts, method, 252, rebalance, vt / 100 or None, kelly or None)
    except services.ServiceError as exc:
        st.error(str(exc))
        return
    conc = p["concentration"]
    k = st.columns(4)
    k[0].metric("Effective number of positions", f"{conc['effective_n']:.1f}")
    k[1].metric("Largest weight", f"{conc['max_weight']:.0%}")
    k[2].metric("Top-3 share", f"{conc['top3_share']:.0%}")
    k[3].metric("Gross / net exposure", f"{p['gross_exposure']:.0%} / {p['net_exposure']:.0%}")
    st.plotly_chart(charts.lines(p["equity"], "Growth of 1 (net of costs)", None, dark, log=True),
                    use_container_width=True, theme="streamlit")
    st.dataframe(metrics_frame(p["metrics"]), use_container_width=True)
    a, b = st.columns(2)
    with a:
        st.plotly_chart(charts.bars(p["latest_weights"], "Latest weights", True, dark, 0), use_container_width=True,
                        theme="streamlit")
        st.plotly_chart(charts.bars(p["sector_exposure"], "Sector exposure", True, dark, 2), use_container_width=True,
                        theme="streamlit")
    with b:
        st.plotly_chart(charts.bars(p["risk_contributions"], "Share of portfolio variance", True, dark, 1),
                        use_container_width=True, theme="streamlit")
        st.plotly_chart(charts.correlation_heatmap(pd.DataFrame(p["correlation"]), dark), use_container_width=True,
                        theme="streamlit")
    st.markdown("**Rebalance frequency** (same allocator)")
    st.dataframe(metrics_frame(p["rebalance_comparison"]), use_container_width=True)
    st.markdown("**Largest drawdown episodes**")
    st.dataframe(pd.DataFrame(p["drawdown_episodes"]), use_container_width=True, hide_index=True)
    st.caption(p["note"])
