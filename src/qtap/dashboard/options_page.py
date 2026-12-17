"""Index Options page (NIFTY / BANKNIFTY): strategy builder, option chain & IV, backtest.

Display only: every number comes from ``qtap.options.service``, and pricing and
strategy logic live in ``qtap.options``. Every view states whether it shows
HISTORICAL (user-supplied market data) or SIMULATED (model) prices, and a
missing BANKNIFTY series is explained, never replaced with NIFTY data.
"""

import math

import pandas as pd
import streamlit as st

from qtap import services
from qtap.dashboard import charts
from qtap.options import service as opt
from qtap.options.backtest import OptionsBacktestConfig
from qtap.options.costs import CostModel
from qtap.options.data import HISTORICAL, SIMULATED, OptionDataError, load_option_chain_csv
from qtap.options.strategies import DEFAULT_PARAMS, STRATEGY_LABELS

SOURCES = {SIMULATED: "Simulated (model prices)", HISTORICAL: "Historical CSV (your market data)"}
VOL_SOURCES = {"user": "your input", "atm_implied_vol": "ATM implied vol",
               "not_needed_at_expiry": "not used on expiry day"}
WEEKDAYS = {"Any day": None, "Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4}
CSV_EXAMPLE = """timestamp,underlying,expiry,strike,option_type,open,high,low,close,volume,open_interest,implied_volatility,underlying_price
2024-01-10,NIFTY,2024-01-25,21500,CE,118.0,131.5,110.2,120.5,152340,1843200,14.2,21618.7
2024-01-10,NIFTY,2024-01-25,21500,PE,35.0,41.0,28.4,30.0,98110,2210400,15.1,21618.7"""


def rupees(x):
    if x is None:
        return "n/a"
    if isinstance(x, float) and math.isinf(x):
        return "Unlimited"
    return f"-₹{-x:,.0f}" if x < 0 else f"₹{x:,.0f}"


def pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.{d}f}%"


def num(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:,.{d}f}"


def data_source_banner(source: str, detail: str = ""):
    if source == SIMULATED:
        st.warning(f"**SIMULATED DATA.** Option prices are Black-Scholes model prices computed from the historical "
                   f"index and trailing realised volatility. They are not NSE quotes and do not represent "
                   f"executable trades. {detail}", icon="⚠️")
    else:
        st.info(f"**HISTORICAL DATA** from your uploaded option-chain CSV. {detail}", icon="📄")


# ====================================================================== data source
@st.cache_data(show_spinner="Validating option-chain file...")
def _parse_csv(content: bytes):
    return load_option_chain_csv(content)


@st.cache_resource(show_spinner="Building simulated option chain...")
def _simulated_chain(underlying, index_instrument, start, vol_multiplier):
    return opt.make_chain(underlying, SIMULATED, index_instrument=index_instrument, start=start,
                          vol_multiplier=vol_multiplier)


@st.cache_resource(show_spinner="Indexing historical option chain...")
def _historical_chain(underlying, _df, file_key):
    return opt.make_chain(underlying, HISTORICAL, chain_df=_df)


def _historical_source(underlying):
    f = st.file_uploader("Option-chain CSV", type=["csv"], key="opt_csv",
                         help="One row per contract per timestamp. See the format below.")
    with st.expander("CSV format and example"):
        st.markdown("Required: `timestamp, underlying, expiry, strike, option_type (CE/PE or CALL/PUT), close, "
                    "underlying_price`. Optional: `open, high, low, volume, open_interest, implied_volatility, "
                    "bid, ask`. Implied volatility may be decimal or percent.")
        st.code(CSV_EXAMPLE, language="csv")
    if f is None:
        st.info("Upload historical NIFTY or BANKNIFTY option-chain data to analyse real market prices. "
                "No historical option-chain data ships with the platform.")
        return None, None
    try:
        df, report = _parse_csv(f.getvalue())
    except OptionDataError as exc:
        st.error(f"The file could not be used: {exc}")
        return None, None
    with st.expander(f"Validation report: {report['rows']:,} valid rows of {report['input_rows']:,}"):
        st.json(report, expanded=False)
    if underlying not in report["underlyings"]:
        st.warning(f"The uploaded file contains no **{underlying}** rows (it has: "
                   f"{', '.join(report['underlyings'])}). {underlying} historical data is unavailable, and other "
                   "underlyings' data is not substituted. Upload a file that includes "
                   f"{underlying}, or switch the underlying.")
        return None, None
    try:
        chain = _historical_chain(underlying, df, f"{f.name}:{f.size}")
    except OptionDataError as exc:
        st.error(str(exc))
        return None, None
    return chain, f"File: {f.name}."


def _simulated_source(underlying, info):
    c1, c2 = st.columns(2)
    start = c1.date_input("Simulation start", pd.Timestamp("2022-01-01"), key="opt_sim_start")
    vol_mult = c2.slider("Implied vol = realised vol x", 0.6, 1.6, 1.0, 0.05, key="opt_vol_mult",
                         help="Scales the trailing 21-day realised volatility used as the flat model volatility.")
    index_instrument = None
    if not info["simulation_available"]:
        datasets = [d for d in services.list_datasets()]
        if not datasets:
            st.info(f"**{underlying} simulation is unavailable.** The bundled data snapshot has no {underlying} "
                    f"index series, and NIFTY data is not substituted. Upload {underlying} daily index closes "
                    "on the *Datasets & knowledge* page, then select them here, or switch to a historical "
                    "option-chain CSV.")
            return None, None
        names = {d["instrument"]: f"{d['name']} ({d['start_date']} to {d['end_date']})" for d in datasets}
        index_instrument = st.selectbox(f"{underlying} index series (uploaded dataset)", list(names),
                                        format_func=names.get, key="opt_index_ds",
                                        help=f"Must contain {underlying} index closes. It is not verified.")
    try:
        chain = _simulated_chain(underlying, index_instrument, str(start), vol_mult)
    except (OptionDataError, services.ServiceError, ValueError) as exc:
        st.error(f"Could not build the simulated chain: {exc}")
        return None, None
    src = index_instrument or info["index_symbol"]
    return chain, f"Underlying series: {src}; volatility multiplier {vol_mult:.2f}."


# ====================================================================== page
def render(dark: bool = False):
    st.header("Index options")
    st.caption("NIFTY and BANKNIFTY European index options: strategy analysis, option chain and backtesting. "
               "Research on historical or simulated data only, with no order execution.")
    meta = opt.underlyings()
    c1, c2 = st.columns(2)
    order = sorted(meta, key=lambda u: (u != "NIFTY", u))      # NIFTY first: it has a bundled index series
    underlying = c1.radio("Underlying", order, horizontal=True, key="opt_underlying")
    source = c2.radio("Data source", list(SOURCES), format_func=SOURCES.get, horizontal=True, key="opt_source")
    info = meta[underlying]
    st.caption(f"Contract rule today: lot size {info['lot_size_today']}, strike step {info['strike_step']:g}, "
               f"{'weekly and monthly' if info['weekly_expiry_today'] else 'monthly'} expiries. "
               + ("" if info["rule_verified"] else "⚠️ Contract specifications are unverified defaults: check "
                  "them against current NSE circulars (src/qtap/options/contract_specs.json)."))

    chain, detail = _historical_source(underlying) if source == HISTORICAL else _simulated_source(underlying, info)
    if chain is None:
        return
    data_source_banner(chain.data_source, detail)

    ts_index = chain.timestamps()
    if len(ts_index) == 0:
        st.error("The chain has no observations.")
        return
    c1, c2 = st.columns(2)
    picked = c1.date_input("Analysis date", ts_index[-1].date(), min_value=ts_index[0].date(),
                           max_value=ts_index[-1].date(), key="opt_date")
    ts = ts_index[ts_index <= pd.Timestamp(picked)][-1] if (ts_index <= pd.Timestamp(picked)).any() else ts_index[0]
    expiries = chain.expiries(ts)
    if not expiries:
        st.warning(f"No expiries are listed on {ts.date()}. Pick another date.")
        return
    live = [i for i, e in enumerate(expiries) if pd.Timestamp(e) > ts.normalize()]
    expiry = c2.selectbox("Expiry", expiries, index=live[0] if live else 0, format_func=lambda e: f"{e:%d %b %Y} ({(pd.Timestamp(e) - ts.normalize()).days}d)",
                          key="opt_expiry")
    if ts.date() != picked:
        st.caption(f"No observation on {picked}; using the previous one, {ts.date()}.")

    tab_builder, tab_chain, tab_bt = st.tabs(["Strategy builder", "Option chain & IV", "Backtest"])
    with tab_builder:
        _builder(chain, ts, expiry, dark)
    with tab_chain:
        _chain_view(chain, ts, expiry, dark)
    with tab_bt:
        _backtest(chain, dark)


def _builder(chain, ts, expiry, dark):
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    strategy = c1.selectbox("Strategy", list(STRATEGY_LABELS), format_func=STRATEGY_LABELS.get, key="opt_strategy")
    o, w = DEFAULT_PARAMS[strategy]
    offset = c2.number_input("Offset (strike steps)", 0, 40, o, key=f"opt_off_{strategy}",
                             help="Distance of the legs from the ATM strike.")
    width = c3.number_input("Width (strike steps)", 0, 40, w, key=f"opt_w_{strategy}",
                            disabled=strategy not in ("bull_call_spread", "bear_put_spread", "iron_condor"))
    lots = c4.number_input("Lots", 1, 100, 1, key="opt_lots")
    override = st.toggle("Override volatility for Greeks and pre-expiry curves", key="opt_sig_override")
    sigma = st.slider("Volatility", 0.05, 1.0, 0.15, 0.01, key="opt_sigma") if override else None
    try:
        a = opt.strategy_from_chain(chain, ts, expiry, strategy, offset, width, int(lots), sigma)
    except (OptionDataError, ValueError) as exc:
        st.error(str(exc))
        return
    an = a["analysis"]
    st.caption(f"Spot {a['spot']:,.2f} · ATM strike {a['atm_strike']:,.0f} · {a['days_to_expiry']} days to expiry · "
               f"volatility {pct(a['sigma'])} ({VOL_SOURCES.get(a['sigma_source'], a['sigma_source'])}) · "
               f"premiums from {'SIMULATED model prices' if a['data_source'] == SIMULATED else 'HISTORICAL data'}")
    k = st.columns(4)
    k[0].metric(f"Net premium ({an['net_premium_type']})", rupees(abs(an["net_premium_rupees"])))
    k[1].metric("Max profit", "Unlimited" if an["max_profit_unlimited"] else rupees(an["max_profit_rupees"]))
    k[2].metric("Max loss", "Unlimited" if an["max_loss_unlimited"] else rupees(an["max_loss_rupees"]))
    k[3].metric("Breakevens", ", ".join(f"{b:,.0f}" for b in an["breakevens"]) or "none")
    margin = an["margin"]
    (st.caption if margin["status"] == "premium_only" else st.warning)(f"Margin: {margin['note']}")

    st.plotly_chart(charts.payoff_chart(a["payoff"], an["breakevens"], a["spot"], dark),
                    use_container_width=True, theme="streamlit")

    st.subheader("Greeks (position, in rupees)")
    g = a["net_greeks_rupees"]
    k = st.columns(5)
    k[0].metric("Delta", num(g["delta"], 1), help="₹ change per 1-point move in the index")
    k[1].metric("Gamma", num(g["gamma"], 3), help="Change in rupee delta per 1-point move")
    k[2].metric("Theta / day", rupees(g["theta_per_day"]), help="Calendar-day time decay, all else equal")
    k[3].metric("Vega / 1% vol", rupees(g["vega_1pct"]))
    k[4].metric("Rho / 1% rate", rupees(g["rho_1pct"]))
    legs = pd.DataFrame(a["leg_greeks"]).rename(columns={"theta_per_day": "theta/day", "vega_1pct": "vega/1%",
                                                         "rho_1pct": "rho/1%"})
    st.dataframe(legs.style.format({c: "{:.4f}" for c in ("delta", "gamma", "theta/day", "vega/1%", "rho/1%")}
                                   | {"premium": "{:.2f}", "strike": "{:,.0f}"}),
                 hide_index=True, use_container_width=True)
    st.caption("Leg Greeks are per unit of the underlying (points) times lots. Net Greeks above are multiplied by "
               f"the lot size ({a['lot_size']}). {a['note']}")
    if a["days_to_expiry"] > 0:
        st.plotly_chart(charts.theta_decay_chart(a["theta_decay"], dark),
            use_container_width=True, theme="streamlit")
    else:
        st.info("This is the expiry day: no time value remains, so there is no theta decay to show.")


def _chain_view(chain, ts, expiry, dark):
    try:
        snap = opt.chain_snapshot(chain, ts, expiry)
    except OptionDataError as exc:
        st.error(str(exc))
        return
    rows = snap["rows"]
    if not rows:
        st.info("No strikes listed for this date and expiry.")
        return
    spot = snap["spot"]
    strikes = [r["strike"] for r in rows]
    nearest = min(strikes, key=lambda s: abs(s - spot))
    pick = st.selectbox("Strike", strikes, index=strikes.index(nearest), key="opt_strike",
                        format_func=lambda s: f"{s:,.0f}  (call {next(r for r in rows if r['strike'] == s).get('call_moneyness', '-')}"
                                              f", put {next(r for r in rows if r['strike'] == s).get('put_moneyness', '-')})")
    row = next(r for r in rows if r["strike"] == pick)
    k = st.columns(4)
    k[0].metric("Call price", num(row["call_price"]), row.get("call_moneyness"), delta_color="off", delta_arrow="off")
    k[1].metric("Put price", num(row["put_price"]), row.get("put_moneyness"), delta_color="off", delta_arrow="off")
    k[2].metric("Call IV", pct(row["call_iv"]))
    k[3].metric("Put IV", pct(row["put_iv"]))

    if any(r.get("call_iv") is not None or r.get("put_iv") is not None for r in rows):
        st.plotly_chart(charts.iv_smile_chart(rows, spot, dark), use_container_width=True, theme="streamlit")
        st.caption(snap["iv_note"])
    else:
        st.info("Implied volatility is unavailable for this date and expiry (expiry day, or prices outside "
                "no-arbitrage bounds).")
    table = pd.DataFrame(rows)
    cols = [c for c in ("call_moneyness", "call_delta", "call_iv", "call_price", "strike", "put_price", "put_iv",
                        "put_delta", "put_moneyness") if c in table]
    st.dataframe(table[cols].style.format({"strike": "{:,.0f}", "call_price": "{:.2f}", "put_price": "{:.2f}",
                                           "call_iv": "{:.1%}", "put_iv": "{:.1%}", "call_delta": "{:.3f}",
                                           "put_delta": "{:.3f}"}, na_rep="-"),
                 hide_index=True, use_container_width=True, height=360)
    st.caption(f"{snap['data_source']} data · {snap['underlying']} · {ts.date()} · expiry {snap['expiry']} · "
               f"spot {spot:,.2f}. Missing cells mean no quote in the data.")


def _backtest(chain, dark):
    with st.form("opt_bt_form"):
        c1, c2, c3 = st.columns(3)
        strategy = c1.selectbox("Strategy", list(STRATEGY_LABELS), format_func=STRATEGY_LABELS.get, key="bt_strat")
        o, w = DEFAULT_PARAMS[strategy]
        offset = c2.number_input("Offset (steps)", 0, 40, o, key="bt_off")
        width = c3.number_input("Width (steps, spreads)", 0, 40, max(w, 1), key="bt_w")
        c1, c2, c3 = st.columns(3)
        expiry_kind = c1.selectbox("Expiry", ["nearest", "monthly"], key="bt_kind")
        min_dte = c2.number_input("Min days to expiry at entry", 0, 60, 2, key="bt_mindte")
        weekday = c3.selectbox("Entry day", list(WEEKDAYS), key="bt_wd")
        c1, c2, c3 = st.columns(3)
        exit_dte = c1.number_input("Exit N days before expiry (0 = settle)", 0, 30, 0, key="bt_exit")
        stop = c2.number_input("Stop loss, % of entry premium (0 = off)", 0, 500, 0, key="bt_stop")
        target = c3.number_input("Profit target, % of entry premium (0 = off)", 0, 500, 0, key="bt_target")
        c1, c2, c3 = st.columns(3)
        sizing = c1.selectbox("Sizing", ["fixed", "risk_pct"], key="bt_sizing",
                              format_func={"fixed": "Fixed lots", "risk_pct": "% of equity at max loss"}.get)
        lots = c2.number_input("Lots (fixed sizing)", 1, 100, 1, key="bt_lots")
        risk = c3.number_input("Risk per trade % (risk sizing)", 0.1, 20.0, 2.0, 0.1, key="bt_risk")
        capital = st.number_input("Initial capital (₹)", 50_000, 100_000_000, 1_000_000, 50_000, key="bt_cap")
        with st.expander("Costs and fills (illustrative defaults, verify current rates)"):
            d = CostModel()
            c1, c2, c3 = st.columns(3)
            brokerage = c1.number_input("Brokerage per order (₹)", 0.0, 500.0, d.brokerage_per_order, key="bt_brk")
            spread = c2.number_input("Assumed bid-ask spread (% of price)", 0.0, 20.0, d.spread_pct, 0.1, key="bt_spr")
            slip = c3.number_input("Slippage (ticks per fill)", 0, 20, d.slippage_ticks, key="bt_slip")
        run = st.form_submit_button("Run backtest", type="primary")

    if run:
        cfg = OptionsBacktestConfig(
            strategy=strategy, offset=int(offset), width=int(width), expiry_kind=expiry_kind,
            min_days_to_expiry=int(min_dte), exit_days_before_expiry=int(exit_dte),
            stop_loss_pct=float(stop) or None, profit_target_pct=float(target) or None, sizing=sizing,
            lots=int(lots), risk_pct=float(risk), initial_capital=float(capital), entry_weekday=WEEKDAYS[weekday],
            costs=CostModel(brokerage_per_order=brokerage, spread_pct=spread, slippage_ticks=int(slip)))
        try:
            with st.spinner("Backtesting..."):
                st.session_state["opt_bt"] = opt.run_backtest(chain, cfg)
        except (ValueError, OptionDataError) as exc:
            st.error(f"Backtest failed: {exc}")
            st.session_state.pop("opt_bt", None)
    res = st.session_state.get("opt_bt")
    if not res:
        st.info("Configure the strategy and run a backtest. Decisions on each bar execute at the next bar's prices.")
        return
    s, perf = res["stats"], res["performance"]
    if s["underlying"] != chain.underlying or s["data_source"] != chain.data_source:
        st.info("The underlying or data source changed. Run the backtest again.")
        return
    data_source_banner(s["data_source"], f"{s['strategy']} on {s['underlying']}, {s['start'][:10]} to {s['end'][:10]}.")
    k = st.columns(4)
    k[0].metric("Total return", pct(s["total_return"]))
    k[1].metric("Win rate", pct(s["win_rate"], 0))
    k[2].metric("Profit factor", num(s["profit_factor"]))
    k[3].metric("Max drawdown", pct(perf.get("Max Drawdown")))
    k = st.columns(4)
    k[0].metric("Trades", s["n_trades"])
    k[1].metric("Skipped entries", s["n_skipped_entries"])
    k[2].metric("Total charges", rupees(s["total_charges"]))
    k[3].metric("Sharpe (daily equity)", num(perf.get("Sharpe")))
    if s["n_trades"] == 0:
        st.warning("No trades were completed. Check the skipped-entry reasons below.")
    eq = res["series"]["equity"]
    st.plotly_chart(charts.lines({"Equity": eq}, "Equity curve (₹)", None, dark, height=320),
                    use_container_width=True, theme="streamlit")
    if res["series"]["drawdown"]["values"]:
        st.plotly_chart(charts.drawdown(res["series"]["drawdown"], "Underwater (drawdown from peak)", dark),
                        use_container_width=True, theme="streamlit")
    st.subheader("Trade history")
    if res["trades"]:
        trades = pd.DataFrame(res["trades"])
        cols = [c for c in ("entry_time", "exit_time", "exit_reason", "expiry", "legs", "lots",
                            "entry_premium_rupees", "gross_pnl", "charges", "net_pnl", "stale_marks",
                            "settlement_price", "data_source") if c in trades]
        st.dataframe(trades[cols].iloc[::-1].style.format(
            {"entry_premium_rupees": "₹{:,.0f}", "gross_pnl": "₹{:,.0f}", "charges": "₹{:,.0f}",
             "net_pnl": "₹{:,.0f}", "settlement_price": "{:,.2f}"}, na_rep="-"),
            hide_index=True, use_container_width=True, height=360)
    else:
        st.info("No trades.")
    if res["skipped"]:
        with st.expander(f"Skipped entries ({len(res['skipped'])})"):
            st.dataframe(pd.DataFrame(res["skipped"]), hide_index=True, use_container_width=True)
    with st.expander("Assumptions"):
        for a in res["assumptions"]:
            st.markdown(f"- {a}")
        if res.get("simulation"):
            st.json(res["simulation"], expanded=False)
