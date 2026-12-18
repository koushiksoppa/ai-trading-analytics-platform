"""Index options: pricing, Greeks, IV, contracts, strategies, costs, data validation, backtesting.

The option chains used here are synthetic, built in-test from Black-Scholes on a
random-walk underlying. They test mechanics only and are not market data.
"""

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from qtap.options import pricing
from qtap.options.backtest import OptionsBacktestConfig, OptionsBacktester
from qtap.options.contracts import ContractRegistry, moneyness, normalise_option_type
from qtap.options.costs import ZERO_COST, CostModel
from qtap.options.data import (HISTORICAL, SIMULATED, HistoricalChain, OptionDataError, SimulatedChain,
                               load_option_chain_csv)
from qtap.options.strategies import Leg, OptionStrategy, build_strategy, strategy_strikes

TEST_SPECS = {
    "underlyings": {
        "NIFTY": {"index_symbol": "^NSEI", "strike_step": 50, "rules": [
            {"effective_from": "2015-01-01", "lot_size": 75, "weekly_expiry": False, "expiry_weekday": "THU"},
            {"effective_from": "2020-01-01", "lot_size": 50, "weekly_expiry": True, "expiry_weekday": "THU"},
            {"effective_from": "2025-01-01", "lot_size": 65, "weekly_expiry": True, "expiry_weekday": "TUE"}]},
        "BANKNIFTY": {"index_symbol": None, "strike_step": 100, "rules": [
            {"effective_from": "2015-01-01", "lot_size": 30, "weekly_expiry": False, "expiry_weekday": "THU"}]},
    },
    "holidays": ["2024-03-28"],
}


@pytest.fixture
def reg():
    return ContractRegistry(specs=TEST_SPECS)


# ====================================================================== pricing
def test_black_scholes_reference_value_and_parity():
    c = pricing.price("CALL", 100, 100, 1.0, 0.2, 0.05, 0.0)
    p = pricing.price("PUT", 100, 100, 1.0, 0.2, 0.05, 0.0)
    assert c == pytest.approx(10.4506, abs=1e-4)          # textbook value
    assert p == pytest.approx(5.5735, abs=1e-4)
    rng = np.random.default_rng(0)
    for S, K, T, v, r, q in zip(rng.uniform(50, 150, 20), rng.uniform(50, 150, 20), rng.uniform(0.01, 2, 20),
                                rng.uniform(0.05, 0.8, 20), rng.uniform(0, 0.1, 20), rng.uniform(0, 0.05, 20)):
        lhs = pricing.price("CALL", S, K, T, v, r, q) - pricing.price("PUT", S, K, T, v, r, q)
        assert lhs == pytest.approx(S * math.exp(-q * T) - K * math.exp(-r * T), abs=1e-9)


@pytest.mark.parametrize("otype", ["CALL", "PUT"])
@pytest.mark.parametrize("K", [80.0, 100.0, 125.0])
def test_greeks_match_finite_differences(otype, K):
    S, T, v, r, q, h = 100.0, 0.5, 0.25, 0.06, 0.01, 1e-4
    g = pricing.greeks(otype, S, K, T, v, r, q)
    f = lambda **kw: pricing.price(otype, **{"S": S, "K": K, "T": T, "sigma": v, "r": r, "q": q, **kw})  # noqa: E731
    assert g["delta"] == pytest.approx((f(S=S + h) - f(S=S - h)) / (2 * h), abs=1e-6)
    assert g["gamma"] == pytest.approx((f(S=S + 1e-2) - 2 * f() + f(S=S - 1e-2)) / 1e-4, rel=1e-3)
    assert g["vega"] == pytest.approx((f(sigma=v + h) - f(sigma=v - h)) / (2 * h), rel=1e-6)
    assert g["rho"] == pytest.approx((f(r=r + h) - f(r=r - h)) / (2 * h), rel=1e-6)
    assert g["theta"] == pytest.approx(-(f(T=T + h) - f(T=T - h)) / (2 * h), rel=1e-5)
    assert g["theta_per_day"] == pytest.approx(g["theta"] / 365)


def test_degenerate_cases():
    assert pricing.price("CALL", 105, 100, 0.0, 0.2) == 5.0             # expiry -> intrinsic
    assert pricing.price("PUT", 105, 100, 0.0, 0.2) == 0.0
    assert pricing.price("CALL", 105, 100, 0.5, 0.0, r=0.05) == pytest.approx(105 - 100 * math.exp(-0.025))
    g = pricing.greeks("CALL", 105, 100, 0.0, 0.2)
    assert g["delta"] == 1.0 and g["gamma"] == 0 and g["vega"] == 0 and g["theta"] == 0
    assert pricing.greeks("PUT", 105, 100, 0.0, 0.2)["delta"] == 0.0
    g0 = pricing.greeks("CALL", 105, 100, 0.5, 0.0, r=0.05)
    assert g0["theta"] == pytest.approx(-0.05 * 100 * math.exp(-0.025))   # = -dV/dT
    for bad in [dict(S=-1), dict(K=0), dict(T=-0.1), dict(sigma=-0.2), dict(S=float("nan"))]:
        with pytest.raises(ValueError):
            pricing.price("CALL", **{"S": 100, "K": 100, "T": 0.5, "sigma": 0.2, **bad})
    with pytest.raises(ValueError):
        pricing.price("STRADDLE", 100, 100, 0.5, 0.2)


@pytest.mark.parametrize("otype", ["CALL", "PUT"])
@pytest.mark.parametrize("K, vol", [(70, 0.15), (100, 0.4), (130, 0.9), (100, 0.05)])
def test_implied_volatility_round_trip(otype, K, vol):
    p = pricing.price(otype, 100, K, 0.25, vol, 0.065)
    assert pricing.implied_volatility(otype, p, 100, K, 0.25, 0.065) == pytest.approx(vol, abs=1e-6)


def test_implied_volatility_rejects_arbitrage_and_expiry():
    with pytest.raises(pricing.ImpliedVolError, match="lower bound"):
        pricing.implied_volatility("CALL", 4.0, 110, 100, 0.25, 0.0)       # below intrinsic 10
    with pytest.raises(pricing.ImpliedVolError, match="upper bound"):
        pricing.implied_volatility("CALL", 120.0, 110, 100, 0.25, 0.0)     # above spot
    with pytest.raises(pricing.ImpliedVolError, match="expiry"):
        pricing.implied_volatility("CALL", 5.0, 100, 100, 0.0)


def test_time_to_expiry():
    assert pricing.time_to_expiry("2024-01-25", "2024-01-25") == 0.0           # daily bar on expiry day
    assert pricing.time_to_expiry("2024-01-24", "2024-01-25") == pytest.approx(1 / 365)
    assert pricing.time_to_expiry("2024-01-25 09:30", "2024-01-25") == pytest.approx(6 / 24 / 365)
    assert pricing.time_to_expiry("2024-01-26", "2024-01-25") == 0.0           # never negative


# ====================================================================== contracts
def test_contract_rules_are_date_aware(reg):
    assert reg.rule("NIFTY", "2019-06-01").lot_size == 75
    assert reg.rule("nifty", "2022-06-01").lot_size == 50
    assert reg.rule("NIFTY", "2025-06-01").lot_size == 65
    with pytest.raises(ValueError):
        reg.rule("NIFTY", "2010-01-01")
    with pytest.raises(ValueError):
        reg.rule("FINNIFTY", "2022-01-01")


def test_expiry_calendar_monthly_weekly_and_holidays(reg):
    assert reg.monthly_expiry("NIFTY", 2024, 1) == date(2024, 1, 25)            # last Thursday
    assert reg.monthly_expiry("NIFTY", 2024, 3) == date(2024, 3, 27)            # 28th is a holiday
    assert reg.monthly_expiry("NIFTY", 2025, 1) == date(2025, 1, 28)            # rule switched to Tuesday
    weekly = reg.expiries("NIFTY", "2024-01-01", "2024-01-31")
    assert weekly == [date(2024, 1, 4), date(2024, 1, 11), date(2024, 1, 18), date(2024, 1, 25)]
    assert reg.expiries("BANKNIFTY", "2024-01-01", "2024-01-31") == [date(2024, 1, 25)]  # monthly only
    assert reg.next_expiry("NIFTY", "2024-01-10", min_days=3) == date(2024, 1, 18)
    assert reg.next_expiry("NIFTY", "2024-01-10", kind="monthly") == date(2024, 1, 25)


def test_moneyness_and_option_type_normalisation():
    assert moneyness("CE", 22000, 22100) == "ITM" and moneyness("PE", 22000, 22100) == "OTM"
    assert moneyness("CALL", 22100, 22120, atm_band=25) == "ATM"
    assert normalise_option_type("pe") == "PUT"
    with pytest.raises(ValueError):
        normalise_option_type("X")


def test_default_contract_file_loads_and_flags_unverified():
    from qtap.options.contracts import default_registry
    r = default_registry()
    assert {"NIFTY", "BANKNIFTY"} <= set(r.underlyings)
    assert r.rule("NIFTY", "2024-01-01").verified is False


# ====================================================================== strategies
def _brute(strategy, hi=400):
    grid = np.linspace(0, hi, 400_001)
    return strategy.payoff(grid)


def test_long_call_and_put():
    a = OptionStrategy("lc", [Leg("CALL", 100, 1, 5.0)], lot_size=50).analyze()
    assert a["max_loss_points"] == -5 and a["max_profit_unlimited"] and a["breakevens"] == [105.0]
    assert a["max_loss_rupees"] == -250 and a["margin"]["status"] == "premium_only"
    p = OptionStrategy("lp", [Leg("PUT", 100, 1, 4.0)]).analyze()
    assert p["max_profit_points"] == 96 and p["max_loss_points"] == -4 and p["breakevens"] == [96.0]


def test_vertical_spreads():
    bull = OptionStrategy("b", [Leg("CALL", 100, 1, 6), Leg("CALL", 110, -1, 2)]).analyze()
    assert (bull["max_profit_points"], bull["max_loss_points"], bull["breakevens"]) == (6, -4, [104.0])
    assert bull["net_premium_type"] == "debit" and bull["margin"]["status"] == "unavailable"
    bear = OptionStrategy("p", [Leg("PUT", 100, 1, 6), Leg("PUT", 90, -1, 2)]).analyze()
    assert (bear["max_profit_points"], bear["max_loss_points"], bear["breakevens"]) == (6, -4, [96.0])


def test_iron_condor_straddle_strangle():
    ic = OptionStrategy("ic", [Leg("PUT", 90, 1, 1), Leg("PUT", 95, -1, 3), Leg("CALL", 105, -1, 3),
                               Leg("CALL", 110, 1, 1)]).analyze()
    assert ic["net_premium_points"] == 4 and ic["max_profit_points"] == 4 and ic["max_loss_points"] == -1
    assert ic["breakevens"] == [91.0, 109.0]
    st = OptionStrategy("s", [Leg("CALL", 100, 1, 5), Leg("PUT", 100, 1, 4)]).analyze()
    assert st["breakevens"] == [91.0, 109.0] and st["max_loss_points"] == -9 and st["max_profit_unlimited"]
    sg = OptionStrategy("g", [Leg("PUT", 95, 1, 2), Leg("CALL", 105, 1, 2)]).analyze()
    assert sg["breakevens"] == [91.0, 109.0] and sg["max_loss_points"] == -4


def test_naked_short_call_has_unlimited_loss():
    a = OptionStrategy("sc", [Leg("CALL", 100, -1, 5)]).analyze()
    assert a["max_loss_unlimited"] and a["max_profit_points"] == 5 and a["margin"]["status"] == "unavailable"


def test_exact_analysis_matches_brute_force_grid():
    rng = np.random.default_rng(1)
    for _ in range(25):
        legs = [Leg(rng.choice(["CALL", "PUT"]), float(rng.integers(5, 30) * 5), int(rng.choice([1, -1])),
                    float(rng.uniform(0, 10)), int(rng.integers(1, 3))) for _ in range(int(rng.integers(1, 5)))]
        s = OptionStrategy("r", legs)
        a, pay = s.analyze(), _brute(s)
        if not a["max_profit_unlimited"]:
            assert a["max_profit_points"] == pytest.approx(pay.max(), abs=1e-6)
        if not a["max_loss_unlimited"]:
            assert a["max_loss_points"] == pytest.approx(pay.min(), abs=1e-6)
        for b in a["breakevens"]:
            assert abs(float(s.payoff(b))) < 1e-6


def test_strategy_templates_and_validation():
    assert strategy_strikes("iron_condor", 22000, 50, offset=4, width=2) == [
        ("PUT", 1, 21700), ("PUT", -1, 21800), ("CALL", -1, 22200), ("CALL", 1, 22300)]
    assert strategy_strikes("bear_put_spread", 22000, 50) == [("PUT", 1, 22000), ("PUT", -1, 21800)]
    with pytest.raises(ValueError):
        strategy_strikes("bull_call_spread", 22000, 50, width=0)
    with pytest.raises(ValueError):
        strategy_strikes("butterfly", 22000, 50)
    s = build_strategy("long_straddle", [("CALL", 1, 100, 5), ("PUT", 1, 100, 4)], lot_size=75, lots=2)
    assert s.analyze()["max_loss_rupees"] == -9 * 75 * 2


# ====================================================================== costs
def test_fill_model():
    c = CostModel(spread_pct=1.0, slippage_ticks=1)
    assert c.fill_price(1, 100.0) == pytest.approx(100.55)      # +0.5 half-spread +0.05 slippage
    assert c.fill_price(-1, 100.0) == pytest.approx(99.45)
    assert c.fill_price(1, 100.0, bid=99.0, ask=101.0) == pytest.approx(101.05)
    assert c.fill_price(-1, 100.0, bid=99.0, ask=101.0) == pytest.approx(98.95)
    assert c.fill_price(-1, 0.05) == 0.0                          # never negative
    assert ZERO_COST.fill_price(1, 123.45) == 123.45 and ZERO_COST.fill_price(-1, 123.45) == 123.45


def test_statutory_charges():
    c = CostModel()
    buy, sell = c.order_charges(1, 100.0, 75), c.order_charges(-1, 100.0, 75)
    assert buy["stt"] == 0 and sell["stt"] == pytest.approx(7500 * 0.1 / 100)
    assert buy["stamp"] == pytest.approx(7500 * 0.003 / 100) and sell["stamp"] == 0
    assert buy["gst"] == pytest.approx((20 + 7500 * 0.03503 / 100 + 7500 * 0.0001 / 100) * 0.18)
    assert c.settlement_charges(1, 50, 75) == pytest.approx(50 * 75 * 0.125 / 100)
    assert c.settlement_charges(-1, 50, 75) == 0 and c.settlement_charges(1, 0, 75) == 0


# ====================================================================== data validation
def _csv(rows):
    return pd.DataFrame(rows).to_csv(index=False)


BASE = {"date": "2024-01-10", "symbol": "NIFTY", "expiry": "2024-01-25", "strike_price": 21500,
        "type": "CE", "ltp": 120.5, "spot": 21600, "oi": 1000, "iv": 14.2}


def test_loader_normalises_and_validates():
    rows = [BASE, {**BASE, "type": "PE", "ltp": 30.0},
            {**BASE, "date": "2024-01-09"},                              # out of order
            {**BASE, "ltp": 121.0},                                      # duplicate key -> keep last
            {**BASE, "strike_price": -5},                                # invalid strike
            {**BASE, "expiry": "2024-01-05"},                            # expiry before timestamp
            {**BASE, "symbol": "SENSEX"},                                # unknown underlying
            {**BASE, "type": "XX"},                                      # invalid option type
            {**BASE, "ltp": None},                                       # missing close
            {**BASE, "strike_price": 21525}]                             # off the 50-point grid (warning)
    df, rep = load_option_chain_csv(_csv(rows))
    assert rep["data_source"] == HISTORICAL and set(df["data_source"]) == {HISTORICAL}
    assert rep["dropped"] == {"invalid_strike": 1, "expiry_before_timestamp": 1, "unknown_underlying": 1,
                              "invalid_option_type": 1, "missing_or_nonpositive_close": 1, "duplicate_rows": 1}
    assert rep["input_sorted"] is False and df["timestamp"].is_monotonic_increasing
    assert rep["warnings"]["strikes_off_configured_grid"] == 1
    assert rep["warnings"]["implied_volatility_converted_from_percent"] is True
    kept = df[(df.strike == 21500) & (df.option_type == "CALL") & (df.timestamp == "2024-01-10")]
    assert kept["close"].item() == 121.0 and kept["implied_volatility"].item() == pytest.approx(0.142)


def test_loader_rejects_unusable_files():
    with pytest.raises(OptionDataError, match="missing required columns"):
        load_option_chain_csv(_csv([{k: v for k, v in BASE.items() if k != "spot"}]))
    with pytest.raises(OptionDataError, match="no valid rows"):
        load_option_chain_csv(_csv([{**BASE, "strike_price": 0}]))


# ====================================================================== backtesting
def synthetic_chain_df(n_days=90, seed=3, sigma=0.15, missing=()):
    """Synthetic option chain (BS prices on a random walk). Mechanics only, not market data."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-01-01", periods=n_days)
    spot = pd.Series(22000 * np.exp(np.cumsum(rng.normal(0, 0.008, n_days))), days)
    thursdays = [d for d in pd.date_range("2024-01-01", periods=n_days + 40) if d.weekday() == 3]
    rows = []
    for d in days:
        s = spot[d]
        for e in [t for t in thursdays if t >= d][:2]:
            T = pricing.time_to_expiry(d, e)
            atm = round(s / 50) * 50
            for k in np.arange(atm - 1000, atm + 1001, 50):
                for t in ("CALL", "PUT"):
                    if (d, e, float(k), t) in missing:
                        continue
                    p = pricing.price(t, s, k, T, sigma, 0.065)
                    rows.append({"timestamp": d, "underlying": "NIFTY", "expiry": e, "strike": float(k),
                                 "option_type": t, "close": max(round(p / 0.05) * 0.05, 0.05), "underlying_price": s})
    df = pd.DataFrame(rows)
    df["data_source"] = HISTORICAL
    return df, spot


@pytest.fixture(scope="module")
def chain_df():
    return synthetic_chain_df()


def test_long_call_pnl_accounting_without_costs(chain_df):
    df, spot = chain_df
    cfg = OptionsBacktestConfig(strategy="long_call", costs=ZERO_COST, min_days_to_expiry=3)
    res = OptionsBacktester(HistoricalChain(df, "NIFTY"), cfg).run()
    trades = res["trades"]
    closed = trades[trades.exit_reason == "expiry_settlement"]
    assert len(closed) >= 8
    for t in closed.itertuples():
        settle = spot[t.expiry]
        strike = float(t.legs.split()[1])
        entry = float(t.legs.split("@")[1].split("->")[0])
        assert t.net_pnl == pytest.approx((max(settle - strike, 0) - entry) * t.lot_size * t.lots, abs=1e-6)
    open_pnl = res["equity"].iloc[-1] - cfg.initial_capital - trades.net_pnl.fillna(0).sum()
    assert trades.exit_reason.iloc[-1] == "open_at_end_of_data" or abs(open_pnl) < 1e-6


def test_multi_leg_settlement_matches_payoff_function(chain_df):
    df, spot = chain_df
    res = OptionsBacktester(HistoricalChain(df, "NIFTY"),
                            OptionsBacktestConfig(strategy="iron_condor", costs=ZERO_COST, offset=4, width=2)).run()
    for t in res["trades"][res["trades"].exit_reason == "expiry_settlement"].itertuples():
        legs = []
        for part in t.legs.split("; "):
            sign_type, strike_fill = part.split(" ", 1)
            strike, fills = strike_fill.split(" @")
            legs.append(Leg("CALL" if sign_type[1] == "C" else "PUT", float(strike), 1 if sign_type[0] == "+" else -1,
                            float(fills.split("->")[0])))
        expected = float(OptionStrategy("ic", legs).payoff(spot[t.expiry])) * t.lot_size * t.lots
        assert t.gross_pnl == pytest.approx(expected, abs=1e-6)


def test_costs_reduce_pnl_consistently(chain_df):
    df, _ = chain_df
    chain = HistoricalChain(df, "NIFTY")
    free = OptionsBacktester(chain, OptionsBacktestConfig(strategy="long_straddle", costs=ZERO_COST)).run()
    paid = OptionsBacktester(chain, OptionsBacktestConfig(strategy="long_straddle")).run()
    t = paid["trades"].dropna(subset=["net_pnl"])
    assert (t.charges > 0).all() and np.allclose(t.net_pnl, t.gross_pnl - t.charges)
    assert paid["equity"].iloc[-1] < free["equity"].iloc[-1]


def test_entries_execute_on_next_bar_quotes(chain_df):
    df, _ = chain_df
    chain = HistoricalChain(df, "NIFTY")
    res = OptionsBacktester(chain, OptionsBacktestConfig(strategy="long_call", costs=ZERO_COST)).run()
    ts = chain.timestamps()
    first = res["trades"].iloc[0]
    # the first decision is on the first bar, so execution happens on the second bar
    assert first.entry_time == ts[1]
    strike = float(first.legs.split()[1])
    quote = chain.quote(ts[1], first.expiry, strike, "CALL")["price"]
    assert float(first.legs.split("@")[1].split("->")[0]) == pytest.approx(quote)


def test_no_lookahead_future_prices_do_not_change_past_trades(chain_df):
    df, _ = chain_df
    cutoff = pd.Timestamp("2024-03-01")
    tampered = df.copy()
    late = tampered.timestamp >= cutoff
    tampered.loc[late, "close"] *= 3          # wildly different future option prices
    tampered.loc[late, "underlying_price"] *= 1.2
    cfg = OptionsBacktestConfig(strategy="bull_call_spread", costs=ZERO_COST)
    a = OptionsBacktester(HistoricalChain(df, "NIFTY"), cfg).run()["trades"]
    b = OptionsBacktester(HistoricalChain(tampered, "NIFTY"), cfg).run()["trades"]
    done_a = a[(a.exit_time < cutoff)]
    done_b = b[(b.exit_time < cutoff)]
    pd.testing.assert_frame_equal(done_a.reset_index(drop=True), done_b.reset_index(drop=True), check_dtype=False)
    assert len(done_a) >= 5


def test_missing_quotes_are_handled_honestly():
    base, _ = synthetic_chain_df(n_days=30)
    chain = HistoricalChain(base, "NIFTY")
    ts = chain.timestamps()
    first_exp = chain.expiries(ts[0])[0]
    spot0 = chain.underlying_price(ts[0])
    atm = min(chain.strikes(ts[0], first_exp), key=lambda k: abs(k - spot0))
    # remove the ATM call at the execution bar -> the entry must be skipped, not filled at a made-up price
    gap, _ = synthetic_chain_df(n_days=30, missing={(ts[1], pd.Timestamp(first_exp), atm, "CALL")})
    res = OptionsBacktester(HistoricalChain(gap, "NIFTY"),
                            OptionsBacktestConfig(strategy="long_call", min_days_to_expiry=0)).run()
    assert "missing quote for a leg at execution bar" in set(res["skipped"].reason)
    assert res["trades"].iloc[0].entry_time > ts[1]

    # remove a mark during the holding period -> stale mark counted, trade still settles
    trade = OptionsBacktester(chain, OptionsBacktestConfig(strategy="long_call")).run()["trades"].iloc[0]
    k = float(trade.legs.split()[1])
    hole = [t for t in ts if trade.entry_time < t < trade.exit_time][0]
    gap2, _ = synthetic_chain_df(n_days=30, missing={(hole, trade.expiry, k, "CALL")})
    t2 = OptionsBacktester(HistoricalChain(gap2, "NIFTY"), OptionsBacktestConfig(strategy="long_call")).run()["trades"].iloc[0]
    assert t2.stale_marks == 1 and t2.exit_reason == "expiry_settlement"


def test_stop_loss_and_risk_sizing(chain_df):
    df, _ = chain_df
    chain = HistoricalChain(df, "NIFTY")
    res = OptionsBacktester(chain, OptionsBacktestConfig(strategy="long_straddle", stop_loss_pct=20)).run()
    stops = res["trades"][res["trades"].exit_reason == "stop_loss"]
    assert len(stops) > 0 and (stops.exit_time <= stops.expiry).all()
    assert (stops.exit_time > stops.entry_time).all()
    sized = OptionsBacktester(chain, OptionsBacktestConfig(strategy="bull_call_spread", sizing="risk_pct",
                                                           risk_pct=5, initial_capital=1_000_000)).run()
    t = sized["trades"].iloc[0]
    assert t.lots == int(1_000_000 * 0.05 // -(t.max_loss_rupees / t.lots))
    with pytest.raises(ValueError):
        OptionsBacktester(chain, OptionsBacktestConfig(strategy="calendar_spread"))


def test_simulated_chain_is_labelled_and_backtests():
    rng = np.random.default_rng(9)
    idx = pd.bdate_range("2023-01-02", periods=160)
    close = pd.Series(18000 * np.exp(np.cumsum(rng.normal(0, 0.01, 160))), idx)
    chain = SimulatedChain(close, "NIFTY")
    q = chain.quote(idx[40], chain.expiries(idx[40])[0], chain.strikes(idx[40], chain.expiries(idx[40])[0])[10], "CALL")
    assert q["data_source"] == SIMULATED and q["iv"] >= 0.08
    res = OptionsBacktester(chain, OptionsBacktestConfig(strategy="long_strangle")).run()
    assert res["stats"]["data_source"] == SIMULATED
    assert set(res["trades"].data_source) == {SIMULATED}
    assert any("not NSE quotes" in a for a in res["assumptions"])
    # realised vol uses closes up to t only: changing a later close leaves earlier sigma unchanged
    bumped = close.copy()
    bumped.iloc[100] *= 1.5
    assert SimulatedChain(bumped, "NIFTY").sigma.iloc[:100].equals(chain.sigma.iloc[:100])


# ====================================================================== service + dashboard
def test_service_strategy_analysis_and_chain_snapshot(chain_df):
    from qtap.options import service
    a = service.strategy_analysis("NIFTY", "iron_condor", 22000, "2024-02-01", "2024-01-25", 0.14)
    assert a["analysis"]["breakevens"] and a["premium_source"] == "model"
    assert a["theta_decay"]["days_to_expiry"][-1] == 0 and len(a["payoff"]["curves"]) == 3
    df, _ = chain_df
    chain = HistoricalChain(df, "NIFTY")
    ts = chain.timestamps()[5]
    snap = service.chain_snapshot(chain, ts, chain.expiries(ts)[0])
    ivs = [r["call_iv"] for r in snap["rows"] if r["call_iv"] is not None]
    assert snap["data_source"] == HISTORICAL and np.median(ivs) == pytest.approx(0.15, abs=0.02)


def test_service_simulated_nifty_backtest_on_snapshot():
    from qtap.options import service
    chain = service.make_chain("NIFTY", SIMULATED, start="2025-01-01")
    out = service.run_backtest(chain, OptionsBacktestConfig(strategy="long_call"))
    assert out["stats"]["data_source"] == SIMULATED and out["series"]["equity"]["values"]


def test_missing_index_series_is_explained_not_substituted(monkeypatch):
    """With no BANKNIFTY index series configured, simulation fails with an explanation."""
    from qtap.options import service
    specs = ContractRegistry(specs={**TEST_SPECS})            # BANKNIFTY index_symbol is None here
    monkeypatch.setattr(service, "default_registry", lambda: specs)
    with pytest.raises(OptionDataError, match="no index price series"):
        service.make_chain("BANKNIFTY", SIMULATED)


def test_banknifty_simulation_uses_its_own_index_series():
    from qtap.options import service
    from qtap.data.loader import load_panel
    chain = service.make_chain("BANKNIFTY", SIMULATED, start="2025-01-01")
    ts = chain.timestamps()[-1]
    bank = load_panel("close")["^NSEBANK"].dropna()
    nifty = load_panel("close")["^NSEI"].dropna()
    assert chain.underlying_price(ts) == pytest.approx(bank.loc[ts])
    assert chain.underlying_price(ts) != pytest.approx(nifty.loc[ts])          # never NIFTY
    assert chain.data_source == SIMULATED
    out = service.run_backtest(chain, OptionsBacktestConfig(strategy="long_straddle"))
    assert out["stats"]["underlying"] == "BANKNIFTY" and out["stats"]["data_source"] == SIMULATED


def test_to_jsonable_converts_numpy_arrays():
    from qtap import services
    assert services.to_jsonable({"a": np.array([1.5, np.nan])}) == {"a": [1.5, None]}


def test_strategy_from_chain_on_expiry_day_and_regular_day(chain_df):
    from qtap.options import service
    df, _ = chain_df
    chain = HistoricalChain(df, "NIFTY")
    expiry_day = next(t for t in chain.timestamps() if t.date() in chain.expiries(t))
    a = service.strategy_from_chain(chain, expiry_day, expiry_day.date(), "long_straddle")
    assert a["sigma_source"] == "not_needed_at_expiry" and a["days_to_expiry"] == 0
    assert isinstance(a["payoff"]["spot"], list) and a["data_source"] == HISTORICAL
    ts = next(t for t in chain.timestamps()[2:] if t.date() not in chain.expiries(t))
    b = service.strategy_from_chain(chain, ts, chain.expiries(ts)[0], "bull_call_spread")
    assert b["sigma_source"] == "atm_implied_vol" and b["sigma"] == pytest.approx(0.15, abs=0.02)
    assert b["premium_source"] == "market"
    with pytest.raises(OptionDataError, match="not listed"):
        service.strategy_from_chain(chain, ts, chain.expiries(ts)[0], "long_strangle", offset=40)
