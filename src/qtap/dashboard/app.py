"""Streamlit research dashboard.

Run:  streamlit run src/qtap/dashboard/app.py

Calls the same service layer and orchestrator as the REST API in-process, so
no separate backend needs to be running. Research on historical data only:
there is no order entry anywhere in this app.
"""

import numpy as np
import pandas as pd
import streamlit as st

from qtap import services
from qtap.ai import orchestrator
from qtap.ai.agents import AGENTS
from qtap.ai.llm import LLMError
from qtap.ai.tools import run_tool
from qtap.config import BENCHMARK
from qtap.dashboard import (charts, equity_lab, fundamentals_page, ma_lab, monte_carlo_page, options_page,
                             research_pages)
from qtap.settings import get_settings

st.set_page_config(page_title="AI Trading Analytics Platform", page_icon="📈", layout="wide")


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:  # older Streamlit
        return False


DARK = is_dark()
PCT = "{:.2%}"


def plot(fig):
    st.plotly_chart(fig, use_container_width=True, theme="streamlit")


def fmt_pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{d}f}%"


def fmt_num(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


METRIC_ORDER = ["CAGR", "Volatility", "Sharpe", "Sortino", "Max Drawdown", "Calmar", "VaR 95% (1d)",
                "CVaR 95% (1d)", "Beta", "Info Ratio", "Ann. Turnover", "Ann. Cost Drag", "n_trades", "win_rate",
                "avg_win", "avg_loss", "profit_factor", "avg_bars_held", "Hit Rate", "Skew", "Excess Kurtosis"]


def metrics_table(metrics: dict[str, dict]) -> pd.DataFrame:
    """Columns = series, rows = metric, formatted for display."""
    order = list(dict.fromkeys(k for m in metrics.values() for k in METRIC_ORDER + list(m) if k in m))
    df = pd.DataFrame(metrics).reindex(order).rename(columns={"buy_and_hold": "Buy & hold"})
    pct_rows = {"CAGR", "Volatility", "Max Drawdown", "Hit Rate",
                *(f"{m} 95% ({h})" for m in ("VaR", "CVaR") for h in ("1d", "1w", "1m", "1 bar")),
                "Ann. Cost Drag", "win_rate", "avg_win", "avg_loss"}
    out = df.copy().astype(object)
    for idx in df.index:
        for col in df.columns:
            v = df.loc[idx, col]
            if v is None or (isinstance(v, float) and np.isnan(v)):
                out.loc[idx, col] = "-"
            elif idx in pct_rows:
                out.loc[idx, col] = fmt_pct(v, 2)
            elif idx == "n_trades":
                out.loc[idx, col] = f"{int(v)}"
            else:
                out.loc[idx, col] = fmt_num(v)
    return out


@st.cache_data(show_spinner=False)
def instruments():
    data = services.list_instruments()
    return data["snapshot"]["tickers"], data["datasets"]


def instrument_picker(label="Instrument", key=None, default="RELIANCE.NS"):
    tickers, datasets = instruments()
    options = tickers + [d["instrument"] for d in datasets]
    names = {d["instrument"]: f"{d['name']} (uploaded)" for d in datasets}
    return st.selectbox(label, options, index=options.index(default) if default in options else 0,
                        format_func=lambda o: names.get(o, o), key=key)


def guarded(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (services.ServiceError, ValueError) as exc:
        st.error(str(exc))
        st.stop()


# ====================================================================== pages
def page_market():
    st.header("Market overview")
    c1, c2 = st.columns([2, 1])
    with c1:
        inst = instrument_picker()
    with c2:
        years = st.select_slider("Chart window", options=[1, 2, 3, 5, 10], value=2, format_func=lambda y: f"{y}y")
    ov = guarded(services.get_market_overview, inst)

    k = st.columns(5)
    k[0].metric("Last close", fmt_num(ov["last_close"]), fmt_pct(ov["return_1m"]) + " 1m", help=f"As of {ov['as_of']}")
    k[1].metric("1y return", fmt_pct(ov["return_1y"]))
    k[2].metric("RSI (14)", fmt_num(ov["rsi_14"], 1))
    k[3].metric("Volatility 21d (ann.)", fmt_pct(ov["volatility_21d_ann"]), f"regime: {ov['volatility_regime']}",
                delta_color="off", delta_arrow="off")
    k[4].metric("Max drawdown 1y", fmt_pct(ov["max_drawdown_1y"]))
    st.caption(f"Rule-based trend label: **{ov['trend_label']}** · long-term regime: {ov['long_term_regime']} · "
               "descriptive indicator rules, not a validated prediction.")

    hist = services.get_price_history(inst)
    hist = hist.loc[hist.index[-1] - pd.DateOffset(years=years):]
    plot(charts.price_with_indicators(hist, f"{inst}: price, SMA 50/200 and Bollinger band", DARK))
    a, b = st.columns(2)
    with a:
        plot(charts.rsi_panel(hist, DARK))
    with b:
        plot(charts.macd_panel(hist, DARK))

    moves = services.get_unusual_moves(inst)
    st.subheader(f"Unusual moves ({moves['total_flagged']} flagged since {moves['window_start']})")
    st.caption(moves["method"])
    if moves["most_recent"]:
        df = pd.DataFrame(moves["most_recent"]).iloc[::-1]
        st.dataframe(df.style.format({"return": PCT, "return_z": "{:.1f}", "volume_ratio": "{:.1f}x"}),
                     use_container_width=True, hide_index=True)


@st.cache_data(show_spinner="Running backtests...")
def cached_comparison(inst, commission, slippage):
    return services.run_strategy_comparison(inst, commission_bps=commission, slippage_bps=slippage,
                                            include_series=True)


def page_strategies():
    st.header("Equity Strategy Lab")
    st.caption("Pick a strategy from the library, configure it, see its signals on the chart and backtest it. "
               "Signals are decided at each close; fills follow the chosen execution model. Costs are charged on "
               "turnover. Historical data only; no order execution.")
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        inst = instrument_picker(key="strat_inst")
    with c2:
        commission = st.number_input("Commission (bps)", 0.0, 100.0, 3.0, 0.5)
    with c3:
        slippage = st.number_input("Slippage (bps)", 0.0, 100.0, 5.0, 0.5)

    tab_lab, tab_ma, tab_ix, tab_cmp, tab_one, tab_oos = st.tabs(
        ["Strategy Lab", "Moving averages", "NIFTY vs BANKNIFTY", "Compare strategies", "Single backtest",
         "Out-of-sample validation"])

    with tab_lab:
        equity_lab.render(inst, commission, slippage, DARK)

    with tab_ix:
        equity_lab.index_comparison(DARK)

    with tab_ma:
        ma_lab.render(inst, commission, slippage, DARK)

    with tab_cmp:
        res = guarded(cached_comparison, inst, commission, slippage)
        series = {("Buy & hold" if k == "buy_and_hold" else k): v for k, v in res["series"].items()}
        slots = {n: i for i, n in enumerate(series)}
        plot(charts.lines(series, "Growth of 1 (common window, net of costs)", None, DARK, log=True, slots=slots))
        st.dataframe(metrics_table(res["strategies"]), use_container_width=True)
        st.caption(res["caveat"])

    with tab_one:
        strategies = services.list_strategies()
        c1, c2 = st.columns([1, 2])
        with c1:
            name = st.selectbox("Strategy", list(strategies), format_func=lambda s: strategies[s]["label"])
            st.caption(strategies[name]["doc"])
            params = {}
            for p, default in strategies[name]["defaults"].items():
                if isinstance(default, bool):
                    params[p] = st.checkbox(p, default, key=f"{name}_{p}")
                elif isinstance(default, str):
                    params[p] = st.selectbox(p, ["sma", "ema"], index=["sma", "ema"].index(default),
                                             key=f"{name}_{p}")
                elif isinstance(default, int):
                    params[p] = int(st.number_input(p, value=default, step=1, key=f"{name}_{p}"))
                else:
                    params[p] = float(st.number_input(p, value=float(default), key=f"{name}_{p}"))
            sizing = st.radio("Position sizing", ["full", "fixed_fraction", "vol_target"], horizontal=True)
        res = guarded(services.run_strategy_backtest, inst, name, params, sizing,
                      commission_bps=commission, slippage_bps=slippage, include_series=True)
        with c2:
            plot(charts.lines({"Strategy": res["series"]["equity"], "Buy & hold": res["series"]["buy_and_hold"]},
                              "Growth of 1", None, DARK, log=True, slots={"Strategy": 0, "Buy & hold": 1}))
            plot(charts.drawdown(res["series"]["drawdown"], "Strategy drawdown", DARK))
        st.dataframe(metrics_table({"Strategy": res["metrics"], "Buy & hold": res["buy_and_hold_metrics"]}),
                     use_container_width=True)
        if res.get("trades"):
            st.subheader(f"Trade log ({len(res['trades'])} trades)")
            st.dataframe(pd.DataFrame(res["trades"]).iloc[::-1].style.format({"return": PCT, "avg_exposure": "{:.2f}"}),
                         use_container_width=True, hide_index=True)

    with tab_oos:
        st.write("SMA crossover (state-based): parameters are chosen on the training window only, then reported "
                 "on the untouched test window.")
        c1, c2, c3 = st.columns(3)
        fast = c1.multiselect("fast SMA candidates", [5, 10, 20, 50, 100], [10, 20, 50])
        slow = c2.multiselect("slow SMA candidates", [50, 100, 150, 200, 250], [100, 150, 200])
        frac = c3.slider("Training fraction", 0.5, 0.85, 0.7, 0.05)
        if fast and slow and st.button("Run validation", type="primary"):
            r = guarded(services.run_oos_validation, inst, "ma_crossover", {"fast": fast, "slow": slow}, frac,
                        include_series=True)
            k = st.columns(4)
            k[0].metric("Chosen params", f"{r['chosen_params']['fast']}/{r['chosen_params']['slow']}")
            k[1].metric("Train Sharpe", fmt_num(r["train_score"]))
            k[2].metric("Test Sharpe", fmt_num(r["test_score"]), fmt_num(-r["score_degradation"]) + " vs train")
            k[3].metric("Test rank", f"{r['test_rank']} / {r['n_candidates']}")
            st.dataframe(metrics_table({"Train": r["train_metrics"], "Test": r["test_metrics"],
                                        "Buy & hold (test)": r["buy_and_hold_test_metrics"]}), use_container_width=True)
            cand = pd.DataFrame([{**c["params"], "train Sharpe": c["train"], "test Sharpe": c["test"]}
                                 for c in r["candidates"]])
            st.dataframe(cand.style.format({"train Sharpe": "{:.2f}", "test Sharpe": "{:.2f}"}), hide_index=True)


@st.cache_data(show_spinner="Optimising portfolio...")
def cached_portfolio(insts, method, lookback):
    return services.get_portfolio_risk(list(insts), method, lookback=lookback, include_series=True)


def page_risk():
    st.header("Risk analytics")
    tab_single, tab_port = st.tabs(["Single instrument", "Portfolio"])
    with tab_single:
        inst = instrument_picker(key="risk_inst")
        r = guarded(services.get_risk_metrics, inst, include_series=True)
        m = r["metrics"]
        k = st.columns(5)
        k[0].metric("CAGR", fmt_pct(m["CAGR"]))
        k[1].metric("Volatility", fmt_pct(m["Volatility"]))
        k[2].metric("Sharpe", fmt_num(m["Sharpe"]))
        k[3].metric("Max drawdown", fmt_pct(m["Max Drawdown"]))
        k[4].metric("VaR 95% 1d (hist.)", fmt_pct(r["var_95_1d"]["historical"], 2))
        a, b = st.columns(2)
        with a:
            plot(charts.drawdown(r["series"]["drawdown"], "Drawdown", DARK))
        with b:
            plot(charts.lines({"21-day volatility (ann.)": r["series"]["rolling_vol_21d"]}, "Rolling volatility",
                              None, DARK, percent=True, height=240))
        var = pd.DataFrame({"95%": r["var_95_1d"], "99%": r["var_99_1d"]}).T
        st.subheader("Value at Risk (1-day, loss as % of value)")
        st.dataframe(var.style.format(PCT), use_container_width=True)
        st.dataframe(metrics_table({inst: m}), use_container_width=True)
        st.caption(f"{r['conventions']}. Window {r['window_start']} to {r['window_end']}.")

    with tab_port:
        tickers, _ = instruments()
        insts = st.multiselect("Instruments", tickers, ["TCS.NS", "HDFCBANK.NS", "ITC.NS", "RELIANCE.NS", "SUNPHARMA.NS"])
        c1, c2 = st.columns(2)
        method = c1.selectbox("Allocator", ["equal_weight", "inverse_vol", "min_variance", "risk_parity", "hrp",
                                            "max_sharpe"])
        lookback = c2.select_slider("Covariance lookback (days)", [126, 252, 504], 252)
        if len(insts) < 2:
            st.info("Pick at least two instruments.")
            return
        p = guarded(cached_portfolio, tuple(insts), method, lookback)
        k = st.columns(4)
        k[0].metric("Ex-ante volatility", fmt_pct(p["ex_ante_volatility_ann"]))
        k[1].metric("Diversification ratio", fmt_num(p["diversification_ratio"]))
        k[2].metric("Avg pairwise correlation", fmt_num(p["average_pairwise_correlation"]))
        k[3].metric("Backtest Sharpe", fmt_num(p["historical_backtest"]["metrics"]["Sharpe"]))
        a, b = st.columns(2)
        with a:
            plot(charts.bars(p["weights"], "Current weights", True, DARK, 0))
        with b:
            plot(charts.bars(p["risk_contributions"], "Share of portfolio variance", True, DARK, 1))
        plot(charts.lines({f"{method} portfolio": p["series"]["equity"]}, "Growth of 1 (monthly rebalance, net of costs)",
                          None, DARK, log=True))
        st.subheader("Return correlation (trailing window)")
        plot(charts.correlation_heatmap(pd.DataFrame(p["correlation"]), DARK))
        st.dataframe(metrics_table({method: p["historical_backtest"]["metrics"]}), use_container_width=True)


def page_statistics():
    st.header("Statistical research")
    tab_stat, tab_dist, tab_reg, tab_coint, tab_corr = st.tabs(
        ["Stationarity", "Distribution", "Market regression", "Cointegration", "Correlation"])
    with tab_stat:
        inst = instrument_picker(key="stat_inst")
        for series in ("log_price", "log_returns"):
            r = guarded(services.run_stationarity, inst, series)
            st.subheader(f"{series.replace('_', ' ')}: {r['verdict']}")
            c = st.columns(2)
            c[0].metric("ADF p-value (H0: unit root)", fmt_num(r["adf"]["p_value"], 4))
            c[1].metric("KPSS p-value (H0: stationary)", fmt_num(r["kpss"]["p_value"], 4))
            st.write(r["interpretation"])
    with tab_dist:
        inst = instrument_picker(key="dist_inst")
        d = guarded(services.run_distribution, inst)
        rets = services.get_price_history(inst, indicators=False)["Close"].pct_change().dropna()
        plot(charts.return_histogram(rets, DARK))
        c = st.columns(4)
        c[0].metric("Skew", fmt_num(d["skew"]))
        c[1].metric("Excess kurtosis", fmt_num(d["excess_kurtosis"]))
        c[2].metric("Days beyond 3σ", fmt_pct(d["share_beyond_3sd"], 2), f"normal: {fmt_pct(d['normal_share_beyond_3sd'], 2)}",
                    delta_color="off", delta_arrow="off")
        c[3].metric("Jarque-Bera p", fmt_num(d["jarque_bera"]["p_value"], 4))
        st.write(d["interpretation"])
        t = guarded(services.run_mean_return_test, inst)
        st.write(f"**Mean return t-test:** {t['interpretation']}")
    with tab_reg:
        inst = instrument_picker(key="reg_inst")
        if inst == BENCHMARK:
            st.info("Pick an instrument other than the benchmark.")
        else:
            r = guarded(services.run_market_regression, inst)
            a = services.get_price_history(inst, indicators=False)["Close"].pct_change()
            b = services.get_price_history(BENCHMARK, indicators=False)["Close"].pct_change()
            xy = pd.concat([b, a], axis=1, sort=True).dropna()
            plot(charts.regression_scatter(xy.iloc[:, 0], xy.iloc[:, 1], r["coefficients"]["const"]["coef"], r["beta"], DARK))
            st.dataframe(pd.DataFrame(r["coefficients"]).T.style.format("{:.4f}", subset=["coef", "std_err", "t_stat", "p_value"]),
                         use_container_width=True)
            st.write(r["interpretation"] + f" Annualised alpha {fmt_pct(r['alpha_annualised'])}.")
    with tab_coint:
        tickers, _ = instruments()
        c1, c2 = st.columns(2)
        y = c1.selectbox("Y", tickers, tickers.index("TCS.NS"))
        x = c2.selectbox("X", tickers, tickers.index("INFY.NS"))
        start = st.date_input("From", pd.Timestamp("2021-01-01"))
        if y != x:
            r = guarded(services.run_cointegration, y, x, start=str(start))
            c = st.columns(3)
            c[0].metric("p-value", fmt_num(r["p_value"], 4))
            c[1].metric("Hedge ratio", fmt_num(r["hedge_ratio"], 3))
            c[2].metric("Half-life (days)", fmt_num(r["half_life_days"], 1))
            st.write(r["interpretation"])
    with tab_corr:
        tickers, _ = instruments()
        insts = st.multiselect("Instruments", tickers, ["TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS", "ITC.NS"],
                               key="corr_insts")
        method = st.radio("Method", ["pearson", "spearman"], horizontal=True)
        if len(insts) >= 2:
            r = guarded(services.run_correlation, insts, method)
            plot(charts.correlation_heatmap(pd.DataFrame(r["correlation"]), DARK))
            st.write(r["interpretation"])


def _flag_icon(sev):
    return {"high": "🔴", "medium": "🟠", "low": "🟡"}.get(sev, "⚪")


def page_workflow():
    st.header("AI research workflow")
    st.write("Runs the five agents in sequence (market, quant, backtest, risk, reporting) through validated "
             "tools. Every number in the report is computed by Python. With an LLM provider configured, the "
             "reporting agent adds an executive summary whose numbers are checked against the tool outputs.")
    c1, c2 = st.columns([2, 1])
    with c1:
        inst = instrument_picker(key="wf_inst")
    with c2:
        narrative = st.toggle("AI narrative", value=get_settings().llm_configured,
                              disabled=not get_settings().llm_configured,
                              help=get_settings().llm_status if not get_settings().llm_configured else None)
    if st.button("Run research workflow", type="primary"):
        with st.spinner("Agents working..."):
            st.session_state["wf"] = orchestrator.run_research_workflow(inst, narrative=narrative)
    r = st.session_state.get("wf")
    if not r:
        return
    if r["status"] != "completed":
        st.error(r.get("error"))
        return
    if r["risk_flags"]:
        st.subheader("Risk flags")
        for f in r["risk_flags"]:
            st.markdown(f"{_flag_icon(f['severity'])} **{f['severity'].upper()} · {f['area']}**: {f['message']}")
    if r.get("narrative") and r["narrative"].get("error"):
        st.warning(f"Narrative unavailable: {r['narrative']['error']}")
    with st.expander("Full report", expanded=True):
        st.markdown(r["report_markdown"])
    st.download_button("Download report (.md)", r["report_markdown"], file_name=f"research_{r['instrument']}.md")
    with st.expander("Execution trace"):
        st.dataframe(pd.DataFrame(r["trace"]["steps"])[["kind", "agent", "name", "status", "duration_ms", "summary", "error"]],
                     use_container_width=True, hide_index=True)


def page_assistant():
    st.header("Research assistant")
    settings = get_settings()
    if not settings.llm_configured:
        st.info(f"{settings.llm_status} Every other page, including the deterministic research workflow, works "
                "without it.")
    agent_keys = st.multiselect("Agents (empty = automatic routing)", list(AGENTS),
                                format_func=lambda k: AGENTS[k].title)
    history = st.session_state.setdefault("chat", [])
    for m in history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("meta"):
                st.caption(m["meta"])
    question = st.chat_input("Ask about an instrument, a strategy, a test result...",
                             disabled=not settings.llm_configured)
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Calling tools..."):
                    r = orchestrator.ask(question, [{"role": m["role"], "content": m["content"]} for m in history],
                                         agent_keys=agent_keys or None)
            except LLMError as exc:
                st.error(str(exc))
                return
            st.markdown(r["answer"])
            g = r["grounding"]
            meta = (f"Agents: {', '.join(AGENTS[k].title for k in r['agents'])} · tools: "
                    f"{', '.join(r['tools_used']) or 'none'} · ")
            meta += ("all figures matched tool outputs" if g["grounded"] else
                     f"⚠ unverified figures: {', '.join(g['ungrounded_numbers'])}")
            st.caption(meta)
            if r["approvals"]:
                st.warning(f"{len(r['approvals'])} action(s) await human approval below.")
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": r["answer"], "meta": meta}]
    approvals_panel()


def approvals_panel():
    pending = orchestrator.list_approvals("pending")
    st.subheader(f"Approvals ({len(pending)} pending)")
    st.caption("Consequential actions (universe-wide scans, saving reports) run only after a human approves them.")
    for a in pending:
        with st.container(border=True):
            st.markdown(f"**{a['tool_name']}** requested {a['created_at'][:19]}")
            st.json(a["arguments"], expanded=False)
            c1, c2 = st.columns(2)
            if c1.button("Approve and run", key=f"ok_{a['id']}", type="primary"):
                with st.spinner("Running..."):
                    out = orchestrator.decide_approval(a["id"], True, decided_by="dashboard")
                st.session_state["last_approval"] = out
                st.rerun()
            if c2.button("Reject", key=f"no_{a['id']}"):
                orchestrator.decide_approval(a["id"], False, decided_by="dashboard")
                st.rerun()
    if st.session_state.get("last_approval"):
        out = st.session_state["last_approval"]
        st.success(f"{out['tool_name']}: {out['status']}")
        st.json(out["result"], expanded=False)


def page_data():
    st.header("Datasets and knowledge base")
    a, b = st.columns(2)
    with a:
        st.subheader("Upload OHLCV data")
        st.caption("CSV with Date and Close (or Adj Close); Open/High/Low/Volume optional. Minimum 60 rows.")
        f = st.file_uploader("CSV file", type=["csv"])
        name = st.text_input("Dataset name")
        if f and st.button("Validate and register"):
            try:
                rec = services.register_dataset(f.getvalue(), f.name, name or None)
            except (services.ServiceError, ValueError) as exc:
                st.error(str(exc))
            else:
                instruments.clear()
                st.success(f"Registered as `{rec['instrument']}`: {rec['rows']} rows, "
                           f"{rec['start_date']} to {rec['end_date']}")
                st.json(rec["validation_report"], expanded=False)
        ds = services.list_datasets()
        if ds:
            st.dataframe(pd.DataFrame(ds)[["name", "instrument", "rows", "start_date", "end_date"]], hide_index=True)
    with b:
        st.subheader("Research documents (RAG)")
        st.caption("Markdown or text files are indexed into the FAISS knowledge base the assistant searches.")
        doc = st.file_uploader("Document", type=["md", "txt"])
        if doc and st.button("Add to knowledge base"):
            from qtap.ai.rag import add_document
            try:
                st.success(add_document(doc.getvalue(), doc.name))
            except ValueError as exc:
                st.error(str(exc))
        q = st.text_input("Search the knowledge base")
        if q:
            res = run_tool("search_knowledge", {"query": q, "k": 5})
            if res.status != "ok":
                st.error(res.error)
            for h in (res.output or {}).get("results", []):
                with st.expander(f"{h['source']} · {h['heading']} (score {h['score']:.2f})"):
                    st.markdown(h["text"])
    runs = orchestrator.list_runs(20)
    if runs:
        st.subheader("Recent agent runs")
        st.dataframe(pd.DataFrame(runs), hide_index=True, use_container_width=True)


PAGES = {
    "Market Overview": page_market,
    "Equity Strategy Lab": page_strategies,
    "Options Strategy Lab": lambda: options_page.render(DARK),
    "Strategy Comparison": lambda: research_pages.render_compare(DARK),
    "Backtesting & Research": lambda: research_pages.render_research(DARK),
    "Monte Carlo Simulation Lab": lambda: monte_carlo_page.render(DARK),
    "Risk Analytics": page_risk,
    "Portfolio Analytics": lambda: research_pages.render_portfolio(DARK),
    "AI Research Assistant": page_assistant,
    # further tools
    "Statistical Research": page_statistics,
    "AI Research Workflow": page_workflow,
    "Datasets & Knowledge": page_data,
    "Fundamental Analysis": lambda: fundamentals_page.render(DARK),
}
PRIMARY = 9

with st.sidebar:
    st.title("AI Trading Analytics")
    page = st.radio("Navigate", list(PAGES), label_visibility="collapsed",
                    captions=[""] * (PRIMARY - 1) + ["More tools below"] + [""] * (len(PAGES) - PRIMARY))
    st.divider()
    s = get_settings()
    llm_state = "✅ " + s.llm_status if s.llm_configured else (
        "🔒 disabled on public deployment" if s.ai_public_access_blocked and not s.llm_config_error
        else "⚪ not configured")
    st.caption(f"LLM: {llm_state}")
    st.caption("Research on historical data. Not investment advice. No order execution.")

PAGES[page]()
