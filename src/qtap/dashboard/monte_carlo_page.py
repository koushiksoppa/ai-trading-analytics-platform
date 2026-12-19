"""Monte Carlo Simulation Lab page: resample a strategy's historical returns into many equity paths."""

import json

import pandas as pd
import streamlit as st

from qtap import services
from qtap.dashboard import charts
from qtap.dashboard.components import data_banner, metrics_frame, schema_form
from qtap.research import montecarlo as mc

TIMEFRAMES = {"daily": "Daily bars", "weekly": "Weekly bars", "monthly": "Monthly bars"}
PATH_CHOICES = [250, 500, 1000, 2000, 5000, 10000]
HORIZON_YEARS = [0.5, 1, 2, 3, 5, 10]


@st.cache_data(max_entries=6, show_spinner=False)
def _run(instrument, key, params_json, timeframe, start, end, method, n_paths, horizon_bars, block, seed, capital):
    # every argument is part of the cache key, so a different configuration never reuses a result
    return services.monte_carlo_lab(instrument, key, json.loads(params_json), timeframe, start, end, method, n_paths,
                                    horizon_bars, block, seed, capital)


def _compact(v: float) -> str:
    """1,172,074 -> 1.17M, 930,565 -> 931K: three significant figures so KPI cards fit narrow screens."""
    for div, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(v) >= div:
            return f"{v / div:.3g}{unit}"
    return f"{v:,.0f}"


def _kpis(r: dict):
    k = r["kpis"]
    row1, row2 = st.columns(4), st.columns(4)
    row1[0].metric("Paths", f"{k['paths']:,}", border=True, help="Number of simulated paths.")
    row1[1].metric("P(loss)", f"{k['prob_loss']:.1%}", border=True,
                   help="Probability of loss: share of paths that end below the starting capital.")
    row1[2].metric("Median end value", _compact(k["median_terminal"]), border=True,
                   help=f"Median terminal wealth: {k['median_terminal']:,.0f}")
    row1[3].metric("P5 end value", _compact(k["p5_terminal"]), border=True,
                   help=f"5th percentile terminal wealth: {k['p5_terminal']:,.0f}. Only 5% of paths end lower.")
    row2[0].metric("Median CAGR", f"{k['median_cagr']:.2%}", border=True)
    row2[1].metric("Median max DD", f"{k['median_max_drawdown']:.1%}", border=True)
    row2[2].metric("Tail max DD", f"{k['tail_max_drawdown']:.1%}", border=True,
                   help="95th percentile (tail) max drawdown: 5% of paths suffer a deeper fall than this.")
    row2[3].metric("Horizon", f"{r['config']['horizon_years']:g} yrs", f"{r['config']['horizon_bars']} bars",
                   delta_color="off", delta_arrow="off", border=True)


def _results(r: dict, dark: bool):
    cfg, hist = r["config"], r["history"]
    st.warning(f"**{r['disclaimer']}**", icon="⚠️")
    data_banner(r["data_source"], f"{r['strategy_name']} on {r['instrument']}: {hist['returns']:,} "
                f"{r['timeframe']} returns from {hist['start']} to {hist['end']}, resampled with the "
                f"**{cfg['method_name'].lower()}**.")
    _kpis(r)
    capital = cfg["initial_capital"]
    st.plotly_chart(charts.monte_carlo_fan(r["fan"], r["periods_per_year"], capital, dark,
                                           f"Equity fan: {cfg['n_paths']:,} {cfg['method_name'].lower()} paths"),
                    width="stretch", theme="streamlit", key="mc_fan")
    st.caption(f"Shaded bands hold the middle 50% and 90% of paths at each step; the bold line is the median. "
               f"Grey lines are {len(r['fan']['samples'])} actual simulated paths picked at evenly spaced "
               f"terminal-wealth ranks (from worst to best), so the spread is visible without drawing every path.")
    d = r["distributions"]
    a, b = st.columns(2)
    with a:
        st.plotly_chart(charts.distribution_histogram(
            d["terminal_wealth"], f"Terminal wealth (P(loss) = {r['kpis']['prob_loss']:.1%})", "Ending value", dark,
            reference=capital, reference_label="Starting capital"), width="stretch", theme="streamlit",
            key="mc_terminal")
    with b:
        st.plotly_chart(charts.distribution_histogram(
            d["max_drawdown"], "Maximum drawdown per path", "Max drawdown (peak to trough)", dark, percent=True,
            slot=7), width="stretch", theme="streamlit", key="mc_mdd")
    a, b = st.columns(2)
    with a:
        st.plotly_chart(charts.distribution_histogram(
            d["cagr"], "CAGR per path", "Annualised growth rate", dark, percent=True, reference=0.0,
            reference_label="0%", slot=2), width="stretch", theme="streamlit", key="mc_cagr")
    with b:
        st.markdown("**Distribution percentiles**")
        table = pd.DataFrame(r["summary"]).rename(index=lambda p: f"{p[1:]}th percentile")
        st.dataframe(pd.DataFrame({c: [f"{v:,.0f}" if c == "Terminal wealth" else f"{v:.2%}" for v in table[c]]
                                   for c in table}, index=table.index), width="stretch")
        st.markdown("**Historical backtest (the returns being resampled)**")
        st.dataframe(metrics_frame({r["strategy_name"]: {m: hist["metrics"].get(m) for m in (
            "Total Return", "CAGR", "Volatility", "Max Drawdown", "Sharpe", "Exposure", "Trades")}}),
            width="stretch")
    for note in r["notes"]:
        st.caption(note)
    _downloads(r)


def paths_csv(r: dict) -> bytes:
    """One row per simulated path, with the run configuration repeated on every row."""
    cfg, d = r["config"], r["distributions"]
    paths = pd.DataFrame({"path": range(1, cfg["n_paths"] + 1), "terminal_wealth": d["terminal_wealth"],
                          "total_return": [w / cfg["initial_capital"] - 1 for w in d["terminal_wealth"]],
                          "cagr": d["cagr"], "max_drawdown": d["max_drawdown"]})
    header = {"instrument": r["instrument"], "strategy": r["strategy"], "method": cfg["method"],
              "n_paths": cfg["n_paths"], "horizon_bars": cfg["horizon_bars"], "block": cfg["block"],
              "seed": cfg["seed"], "initial_capital": cfg["initial_capital"],
              "history": f"{r['history']['start']} to {r['history']['end']}"}
    for k, v in header.items():
        paths[k] = v
    return paths.to_csv(index=False).encode()


def summary_csv(r: dict) -> bytes:
    """5/25/50/75/95th percentiles of terminal wealth, total return, CAGR and max drawdown."""
    return pd.DataFrame(r["summary"]).to_csv(index_label="percentile").encode()


def _downloads(r: dict):
    cfg = r["config"]
    stem = f"{r['strategy']}_{cfg['method']}_seed{cfg['seed']}"
    c1, c2 = st.columns(2)
    c1.download_button("Download per-path results (CSV)", paths_csv(r), f"monte_carlo_paths_{stem}.csv",
                       "text/csv", key="mc_dl_paths")
    c2.download_button("Download percentile summary (CSV)", summary_csv(r), f"monte_carlo_summary_{stem}.csv",
                       "text/csv", key="mc_dl_summary")


def render(dark=False):
    st.header("Monte Carlo Simulation Lab")
    st.caption("Take a strategy's genuine historical returns from the backtest engine, resample them into thousands "
               "of alternative orderings, and see the range of outcomes the same return history could have "
               "produced.")
    catalog = services.equity_strategy_catalog()
    tickers = services.snapshot_tickers()
    keys = [services.BUY_AND_HOLD] + list(catalog)
    names = {services.BUY_AND_HOLD: "Buy & hold (no strategy rules)", **{k: v["name"] for k, v in catalog.items()}}

    c1, c2, c3 = st.columns(3)
    inst = c1.selectbox("Instrument", tickers, index=tickers.index("^NSEI"), key="mc_inst")
    key = c2.selectbox("Strategy", keys, index=keys.index("ma_rules"), format_func=names.get, key="mc_key")
    timeframe = c3.selectbox("Timeframe", list(TIMEFRAMES), format_func=TIMEFRAMES.get, key="mc_tf")
    c1, c2, c3 = st.columns(3)
    start = c1.date_input("History from", pd.Timestamp("2015-01-01"), key="mc_start")
    end = c2.date_input("History to", pd.Timestamp("2026-12-15"), key="mc_end")
    capital = c3.number_input("Starting capital", 10_000.0, 1e10, 1_000_000.0, 100_000.0, format="%.0f",
                              key="mc_capital")
    params = {}
    if key != services.BUY_AND_HOLD:
        with st.expander("Strategy parameters (library defaults)", expanded=False):
            params = schema_form(catalog[key]["params"], f"mc_{key}")

    st.markdown("**Simulation**")
    method = st.radio("Method", list(mc.METHODS), format_func=mc.METHODS.get, horizontal=True, key="mc_method")
    c1, c2, c3, c4 = st.columns(4)
    n_paths = c1.select_slider("Number of paths", PATH_CHOICES, value=1000, key="mc_paths")
    years = c2.select_slider("Horizon (years)", HORIZON_YEARS, value=3, key="mc_years")
    block = int(c3.number_input("Block size (bars)", 1, 250, 20, 1, key="mc_block",
                                disabled=method != "block_bootstrap",
                                help="Mean length of the blocks of consecutive returns (block bootstrap only)."))
    seed = int(c4.number_input("Random seed", 0, 2**31 - 1, 42, 1, key="mc_seed",
                               help="Same seed and settings give the same paths."))
    st.caption(mc.METHOD_NOTES[method])
    horizon = max(1, round(years * services.TIMEFRAMES[timeframe][1]))

    config = (inst, key, json.dumps(params, sort_keys=True, default=str), timeframe, str(start), str(end), method,
              int(n_paths), int(horizon), block if method == "block_bootstrap" else 1, seed, float(capital))
    if st.button("Run simulation", type="primary", key="mc_run", width="stretch"):
        if start >= end:
            st.error("'History from' must be before 'History to'.")
            return
        with st.spinner(f"Simulating {n_paths:,} paths of {horizon:,} bars..."):
            try:
                st.session_state["mc_result"] = (config, _run(*config))
            except (ValueError, services.ServiceError) as exc:
                st.session_state.pop("mc_result", None)
                st.error(str(exc))
                return
    stored = st.session_state.get("mc_result")
    if stored is None:
        st.info(f"Choose a strategy and settings, then press **Run simulation**. {mc.DISCLAIMER}")
        return
    if stored[0] != config:
        st.info("Settings changed since the last run. Press **Run simulation** to update the results below.",
                icon="🔄")
    _results(stored[1], dark)
