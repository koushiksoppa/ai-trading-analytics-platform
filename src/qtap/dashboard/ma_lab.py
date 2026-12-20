"""Strategy Lab: moving-average configuration panel.

Configurable SMA/EMA crossover (independent fast and slow types and periods) and a
single-MA price rule, backtested with the standard engine, costs and 1-bar
execution lag. A comparison table runs several configurations on identical data,
period, costs and capital. All calculations live in ``qtap.services``; this
module only collects inputs and displays results.
"""

import math

import pandas as pd
import streamlit as st

from qtap import services
from qtap.dashboard import charts

MA_TYPE_LABELS = {"sma": "SMA (simple)", "ema": "EMA (exponential)"}
TIMEFRAME_LABELS = {"daily": "Daily", "weekly": "Weekly (Friday close)", "monthly": "Monthly (month-end close)"}
DEFAULT_COMPARISON = pd.DataFrame([
    {"fast_type": "sma", "fast_period": 14, "slow_type": "sma", "slow_period": 26},
    {"fast_type": "sma", "fast_period": 13, "slow_type": "sma", "slow_period": 26},
    {"fast_type": "ema", "fast_period": 9, "slow_type": "ema", "slow_period": 21},
    {"fast_type": "ema", "fast_period": 12, "slow_type": "ema", "slow_period": 26},
])
PCT_KEYS = {"Total Return", "CAGR", "Volatility", "Max Drawdown", "win_rate"}
SHOWN = ["Total Return", "CAGR", "Volatility", "Sharpe", "Sortino", "Max Drawdown", "Calmar", "VaR", "CVaR",
         "win_rate", "n_trades"]
NAMES = {"win_rate": "Win rate", "n_trades": "Trades"}


def _pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.{d}f}%"


def _num(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:,.{d}f}"


def _table(metrics: dict[str, dict]) -> pd.DataFrame:
    rows = {}
    keys = []
    for key in SHOWN:
        if key in ("VaR", "CVaR"):   # one-bar risk: the label carries the bar, e.g. "VaR 95% (1w)"
            keys += sorted({k for m in metrics.values() for k in m if k.startswith(f"{key} 95% (")})
        else:
            keys.append(key)
    for key in keys:
        if not any(key in m for m in metrics.values()):
            continue
        rows[NAMES.get(key, key)] = {
            name: ("-" if m.get(key) is None else _pct(m[key], 2) if key in PCT_KEYS or "VaR 95%" in key
                   else f"{int(m[key])}" if key == "n_trades" else _num(m[key]))
            for name, m in metrics.items()}
    return pd.DataFrame(rows).T


def _crossover_inputs():
    c1, c2, c3, c4 = st.columns(4)
    fast_type = c1.selectbox("Fast MA type", list(MA_TYPE_LABELS), format_func=MA_TYPE_LABELS.get, key="ma_fast_type")
    fast = c2.number_input("Fast MA period", min_value=1, max_value=1000, value=14, step=1, key="ma_fast_period")
    slow_type = c3.selectbox("Slow MA type", list(MA_TYPE_LABELS), format_func=MA_TYPE_LABELS.get, key="ma_slow_type")
    slow = c4.number_input("Slow MA period", min_value=1, max_value=1000, value=26, step=1, key="ma_slow_period")
    if fast >= slow:
        st.error(f"The fast period ({fast}) must be smaller than the slow period ({slow}) for a crossover strategy. "
                 "Lower the fast period or raise the slow period.")
        return None
    st.caption("BUY when the fast MA crosses above the slow MA; SELL when it crosses below. A cross compares the "
               "current bar with the previous bar only. No position is taken before the first cross.")
    return {"kind": "crossover", "fast_type": fast_type, "fast_period": int(fast),
            "slow_type": slow_type, "slow_period": int(slow)}


def _single_inputs():
    c1, c2 = st.columns(2)
    ma_type = c1.selectbox("MA type", list(MA_TYPE_LABELS), format_func=MA_TYPE_LABELS.get, key="ma_single_type")
    period = c2.number_input("MA period", min_value=1, max_value=1000, value=50, step=1, key="ma_single_period")
    st.caption("Rule: at each bar's close, be long if the price is above the moving average and out of the market "
               "(or short, if long/short is chosen) if it is at or below it. The decision executes on the next bar.")
    return {"kind": "single", "ma_type": ma_type, "period": int(period)}


def render(instrument: str, commission: float, slippage: float, dark: bool = False):
    st.caption("Configure moving averages freely: any SMA/EMA combination and any positive integer periods.")
    kind = st.radio("Strategy type", ["MA crossover (SMA/EMA)", "Single moving average"], horizontal=True, key="ma_kind")
    cfg = _crossover_inputs() if kind == "MA crossover (SMA/EMA)" else _single_inputs()

    c1, c2, c3 = st.columns(3)
    timeframe = c1.selectbox("Timeframe", list(TIMEFRAME_LABELS), format_func=TIMEFRAME_LABELS.get, key="ma_tf")
    source = c2.selectbox("Price source for the averages", list(services.PRICE_SOURCES),
                          format_func=services.PRICE_SOURCES.get, key="ma_src",
                          help="Trades are always valued at the close; this only changes what the averages track.")
    side = c3.radio("Positions", ["Long only", "Long / short"], horizontal=True, key="ma_side",
                    help="Long only: SELL exits to cash. Long/short: SELL reverses to a short position.")
    c1, c2, c3 = st.columns(3)
    start = c1.date_input("Start date", pd.Timestamp("2015-01-01"), key="ma_start")
    end = c2.date_input("End date", pd.Timestamp("2026-12-15"), key="ma_end")
    capital = c3.number_input("Initial capital (₹)", 10_000, 1_000_000_000, 1_000_000, 10_000, key="ma_capital")
    if start >= end:
        st.error("The start date must be before the end date.")
        return
    common = dict(timeframe=timeframe, price_source=source, start=str(start), end=str(end),
                  initial_capital=float(capital), commission_bps=commission, slippage_bps=slippage)

    if cfg is not None:
        cfg["long_only"] = side == "Long only"
        try:
            r = services.run_ma_backtest(instrument, cfg, **common)
        except services.ServiceError as exc:
            st.error(str(exc))
        else:
            _show_single(r, dark)

    st.divider()
    _comparison(instrument, side == "Long only", common, dark)


def _show_single(r: dict, dark: bool):
    m, b = r["metrics"], r["benchmark"]["metrics"]
    st.subheader(f"{r['label']} on {r['instrument']}")
    st.caption(f"{TIMEFRAME_LABELS[r['timeframe']]} bars, averages on {services.PRICE_SOURCES[r['price_source']]}, "
               f"{r['window_start']} to {r['window_end']}, {r['costs_bps_per_unit_turnover']:.0f} bps per unit "
               f"turnover, {r['execution']}. Final equity ₹{r['final_equity']:,.0f} from ₹{r['initial_capital']:,.0f}.")
    s = r["series"]
    st.plotly_chart(charts.lines({r["label"]: s["equity"], r["benchmark"]["name"]: s["benchmark_equity"]},
                                 "Equity curve vs buy & hold (₹, net of costs)", None, dark, log=True,
                                 slots={r["label"]: 0, r["benchmark"]["name"]: 1}),
                    use_container_width=True, theme="streamlit")
    trades = pd.DataFrame(r.get("trades") or [])
    returns = pd.to_numeric(trades.get("return", pd.Series(dtype=float)), errors="coerce").dropna()
    wins = int((returns > 0).sum())
    losses = int((returns <= 0).sum())
    k = st.columns(6)
    k[0].metric("Win rate", _pct(m.get("win_rate"), 1), f"{wins} winning trades")
    k[1].metric("Wins / losses", f"{wins} / {losses}")
    k[2].metric("Profit factor", _num(m.get("profit_factor")))
    k[3].metric("Max drawdown", _pct(m["Max Drawdown"]), f"B&H {_pct(b['Max Drawdown'])}", delta_color="off",
                delta_arrow="off")
    k[4].metric("Total return", _pct(m["Total Return"]), f"B&H {_pct(b['Total Return'])}", delta_color="off",
                delta_arrow="off")
    k[5].metric("Closed trades", f"{len(trades)}")
    st.plotly_chart(charts.ma_signal_chart(s["price"], s["moving_averages"], r["signals"],
                                           f"{r['instrument']}: price, moving averages and signals",
                                           services.PRICE_SOURCES[r["price_source"]], dark),
                    use_container_width=True, theme="streamlit")
    st.plotly_chart(charts.drawdown(s["drawdown"], "Strategy drawdown", dark), use_container_width=True,
                    theme="streamlit")
    st.dataframe(_table({r["label"]: m, r["benchmark"]["name"]: b}), use_container_width=True)
    st.subheader(f"Trade history ({len(trades)} closed trades)")
    st.caption("Each row is a completed position. Returns include position sizing and estimated transaction costs; "
               "signals execute with the selected one bar lag.")
    if not trades.empty:
        st.dataframe(trades.iloc[::-1].style.format({"return": "{:.2%}", "avg_exposure": "{:.2f}"}),
                     hide_index=True, use_container_width=True)
    else:
        st.info("No completed trades in this date range.")
    with st.expander(f"Signal history ({len(r['signals'])} signals)"):
        if r["signals"]:
            st.dataframe(pd.DataFrame(r["signals"]).iloc[::-1], hide_index=True, use_container_width=True)
        else:
            st.info("No crossover signals in this date range.")


def _comparison(instrument: str, long_only: bool, common: dict, dark: bool):
    st.subheader("Compare crossover configurations")
    st.caption("Edit, add or remove rows. Every configuration uses the same instrument, timeframe, price source, "
               "dates, costs and initial capital, and is evaluated from the first bar where all averages exist.")
    edited = st.data_editor(
        DEFAULT_COMPARISON, num_rows="dynamic", hide_index=True, use_container_width=True, key="ma_compare_table",
        column_config={
            "fast_type": st.column_config.SelectboxColumn("Fast type", options=["sma", "ema"], required=True),
            "fast_period": st.column_config.NumberColumn("Fast period", min_value=1, step=1, required=True),
            "slow_type": st.column_config.SelectboxColumn("Slow type", options=["sma", "ema"], required=True),
            "slow_period": st.column_config.NumberColumn("Slow period", min_value=1, step=1, required=True),
        })
    if not st.button("Compare configurations", key="ma_compare_run"):
        return
    rows = edited.dropna(how="all")
    configs, problems = [], []
    for i, row in enumerate(rows.itertuples(index=False), 1):
        if any(pd.isna(v) for v in row):
            problems.append(f"row {i} is incomplete")
            continue
        configs.append({"kind": "crossover", "fast_type": row.fast_type, "fast_period": row.fast_period,
                        "slow_type": row.slow_type, "slow_period": row.slow_period, "long_only": long_only})
    if problems or not configs:
        st.error("; ".join(problems) or "Add at least one configuration.")
        return
    try:
        c = services.run_ma_comparison(instrument, configs, **common)
    except services.ServiceError as exc:
        st.error(str(exc))
        return
    names = list(c["series"])
    st.plotly_chart(charts.lines(c["series"], "Equity curves on the common window (₹, net of costs)", None, dark,
                                 log=True, slots={n: i for i, n in enumerate(names)}),
                    use_container_width=True, theme="streamlit")
    st.dataframe(_table(c["metrics"]), use_container_width=True)
    st.caption(f"Common window {c['window_start']} to {c['window_end']}; {c['common_window_rule']}. "
               f"Best Sharpe: {c['ranking_by_sharpe'][0]}. In-sample comparison: choosing the best of several "
               "configurations on the same history overstates what it would earn out of sample.")
