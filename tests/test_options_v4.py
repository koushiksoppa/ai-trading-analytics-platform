"""Options v4: 33 templates, underlying/ratio/multi-expiry legs, risk flags, backtester extensions,
intraday session handling and research templates. Intraday chains here are synthetic fixtures."""

import math

import numpy as np
import pandas as pd
import pytest

from qtap.options import pricing
from qtap.options.backtest import OptionsBacktestConfig, OptionsBacktester
from qtap.options.data import HistoricalChain
from qtap.options.strategies import (STRATEGY_LABELS, STRATEGY_TEMPLATES, Leg, OptionStrategy, build_strategy,
                                     requirements, risk_warnings, strategy_legs, strategy_strikes)
from qtap.options.templates import TEMPLATES, build_config, catalog

SPOT, STEP, SIGMA, T = 22000.0, 50.0, 0.15, 21 / 365


def priced(name, spot=SPOT, offset=None, width=None):
    """Template priced with Black-Scholes (single expiry) at a fixed spot/vol."""
    legs = []
    for l in strategy_legs(name, spot, STEP, offset, width):
        if l["type"] == "FUTURE":
            legs.append(("FUTURE", l["side"], spot, 0.0, l["ratio"], l["slot"]))
        else:
            Tl = T * 2 if l["slot"] == "back" else T
            legs.append((l["type"], l["side"], l["strike"], round(pricing.price(l["type"], spot, l["strike"], Tl, SIGMA),
                                                                   2), l["ratio"], l["slot"]))
    return build_strategy(name, legs, 75)


SINGLE = [n for n in STRATEGY_TEMPLATES if not requirements(n)["multi_expiry"]]
MULTI = [n for n in STRATEGY_TEMPLATES if requirements(n)["multi_expiry"]]


def test_all_requested_strategies_exist():
    requested = {"long_call", "long_put", "bull_call_spread", "bear_put_spread", "bull_put_spread", "bear_call_spread",
                 "call_ratio_backspread", "put_ratio_backspread", "short_straddle", "short_strangle", "iron_condor",
                 "iron_butterfly", "long_iron_butterfly", "jade_lizard", "short_box", "long_straddle",
                 "long_strangle", "call_calendar", "put_calendar", "diagonal_spread", "call_butterfly",
                 "put_butterfly", "call_broken_wing_butterfly", "put_broken_wing_butterfly", "call_ratio_spread",
                 "put_ratio_spread", "double_calendar", "covered_call", "cash_secured_put", "protective_put",
                 "collar", "wheel_put_phase", "wheel_call_phase"}
    assert requested == set(STRATEGY_TEMPLATES) == set(STRATEGY_LABELS)


@pytest.mark.parametrize("name", SINGLE)
def test_exact_analysis_matches_brute_force(name):
    s = priced(name)
    a = s.analyze()
    # include every strike: the payoff's extremes sit on its kinks
    grid = np.union1d(np.linspace(0, SPOT * 3, 600_001), [l.strike for l in s.legs])
    pay = s.payoff(grid)
    if not a["max_profit_unlimited"]:
        assert a["max_profit_points"] == pytest.approx(pay.max(), abs=1e-4)
    else:
        assert pay[-1] > pay[len(pay) // 2]
    if not a["max_loss_unlimited"]:
        assert a["max_loss_points"] == pytest.approx(pay.min(), abs=1e-4)
    for b in a["breakevens"]:
        assert abs(float(s.payoff(b))) < 1e-6


def test_structural_identities():
    box = priced("short_box", width=4)
    pay = box.payoff(np.linspace(15000, 30000, 7))
    assert np.allclose(pay, pay[0])                                  # a box has a fixed payoff
    assert pay[0] == pytest.approx(box.net_premium - 8 * STEP)        # short box: credit now, repay K2-K1
    fly = priced("iron_butterfly", width=4)
    straddle_plus_wings = (priced("short_straddle").payoff(np.linspace(20000, 24000, 9))
                           + priced("long_strangle", offset=4).payoff(np.linspace(20000, 24000, 9)))
    assert np.allclose(fly.payoff(np.linspace(20000, 24000, 9)), straddle_plus_wings, atol=1e-6)
    assert priced("long_iron_butterfly", width=4).analyze()["max_loss_points"] == \
        pytest.approx(-priced("iron_butterfly", width=4).analyze()["max_profit_points"])


def test_jade_lizard_upside_risk_depends_on_credit():
    jl = priced("jade_lizard", offset=4, width=4)
    a = jl.analyze()
    width_pts = 4 * STEP
    upside_loss = jl.payoff(SPOT * 2)
    assert upside_loss == pytest.approx(jl.net_premium - width_pts)
    # the classic jade-lizard condition: credit >= call-spread width means no loss on the upside
    assert (upside_loss >= 0) == (jl.net_premium >= width_pts)
    rich = build_strategy("jade_lizard", [("PUT", -1, 21800.0, 150.0), ("CALL", -1, 22200.0, 120.0),
                                          ("CALL", 1, 22400.0, 20.0)], 75)
    assert rich.payoff(40000.0) >= 0 and rich.net_premium >= 200
    assert not a["max_loss_unlimited"] and a["max_loss_points"] < 0      # downside (short put) risk


def test_underlying_leg_strategies():
    cc = priced("covered_call", offset=4)
    call = [l for l in cc.legs if l.option_type == "CALL"][0]
    a = cc.analyze()
    assert a["max_profit_points"] == pytest.approx(call.strike - SPOT + call.premium)
    assert a["max_loss_points"] == pytest.approx(-SPOT + call.premium)          # underlying to zero
    assert a["margin"]["status"] == "unavailable" and "ETF" in a["margin"]["note"]
    pp = priced("protective_put", offset=4)
    put = [l for l in pp.legs if l.option_type == "PUT"][0]
    assert pp.analyze()["max_loss_points"] == pytest.approx(put.strike - SPOT - put.premium)
    assert pp.analyze()["max_profit_unlimited"]
    col = priced("collar", offset=4, width=2)
    assert not col.analyze()["max_profit_unlimited"] and not col.analyze()["max_loss_unlimited"]
    with pytest.raises(ValueError):
        Leg("FUTURE", SPOT, 1, 0.0).model_value(SPOT, T, SIGMA)


@pytest.mark.parametrize("name", MULTI)
def test_multi_expiry_is_model_based(name):
    s = priced(name)
    with pytest.raises(ValueError, match="multi-expiry"):
        s.analyze()
    a = s.analyze_multi_expiry(T, SIGMA, SPOT)
    assert a["model_dependent"] and "estimates" in a["model_note"]
    # with no time left on the back legs the profile collapses to all-intrinsic value
    grid = np.linspace(20000, 24000, 5)
    assert np.allclose(s.value_at(grid, 0.0, 0.0, SIGMA), s.payoff(grid))


def test_calendar_value_at_front_expiry_is_back_leg_bs_value():
    s = priced("call_calendar")
    front, back = s.legs
    S = np.array([21500.0, 22000.0, 22500.0])
    expected = (-1 * (np.maximum(S - front.strike, 0) - front.premium)
                + (pricing.price_grid("CALL", S, back.strike, T, SIGMA) - back.premium))
    assert np.allclose(s.value_at(S, 0.0, T, SIGMA), expected)


def test_requirements_strikes_and_warnings():
    assert requirements("covered_call")["underlying_leg"] and requirements("call_calendar")["multi_expiry"]
    assert requirements("call_ratio_backspread")["ratio"] and requirements("cash_secured_put")["cash_secured"]
    assert not any(requirements("long_straddle").values())
    with pytest.raises(ValueError, match="strategy_legs"):
        strategy_strikes("call_ratio_spread", SPOT, STEP)
    legs = strategy_legs("call_ratio_backspread", SPOT, STEP)
    assert [(l["side"], l["ratio"]) for l in legs] == [(-1, 1), (1, 2)]
    w = " ".join(risk_warnings("short_straddle", priced("short_straddle").analyze()))
    assert "not capped" in w and "margin" in w and "pin risk" in w
    assert "cash-settled" in " ".join(risk_warnings("cash_secured_put"))
    assert "borrowing" in " ".join(risk_warnings("short_box"))
    assert "assignment" in " ".join(risk_warnings("wheel_put_phase"))


# ------------------------------------------------------------------ backtester
def daily_chain(n_days=70, seed=5, missing_back=()):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-01-01", periods=n_days)
    spot = pd.Series(22000 * np.exp(np.cumsum(rng.normal(0, 0.008, n_days))), days)
    thursdays = [d for d in pd.date_range("2024-01-01", periods=n_days + 60) if d.weekday() == 3]
    rows = []
    for d in days:
        s = spot[d]
        for e in [t for t in thursdays if t >= d][:4]:
            Tt = pricing.time_to_expiry(d, e)
            atm = round(s / 50) * 50
            for k in np.arange(atm - 800, atm + 801, 50):
                for t in ("CALL", "PUT"):
                    if (d, e) in missing_back:
                        continue
                    p = pricing.price(t, s, k, Tt, 0.15)
                    rows.append({"timestamp": d, "underlying": "NIFTY", "expiry": e, "strike": float(k),
                                 "option_type": t, "close": max(round(p / 0.05) * 0.05, 0.05), "underlying_price": s})
    return HistoricalChain(pd.DataFrame(rows), "NIFTY"), spot


def test_ratio_quantities_in_backtest():
    from qtap.options.costs import ZERO_COST
    chain, _ = daily_chain()
    r = OptionsBacktester(chain, OptionsBacktestConfig(strategy="call_ratio_backspread", costs=ZERO_COST)).run()
    t = r["trades"].iloc[0]
    assert " x2 " in t.legs or t.legs.count("x2") == 1
    assert r["stats"]["n_trades"] > 3


def test_multi_expiry_backtest_closes_back_legs_at_quote():
    chain, spot = daily_chain()
    r = OptionsBacktester(chain, OptionsBacktestConfig(strategy="call_calendar", min_days_to_expiry=3)).run()
    closed = r["trades"][r["trades"].exit_reason == "expiry_settlement"]
    assert len(closed) > 3 and "/B" in closed.iloc[0].legs
    assert not closed["back_leg_estimated"].any()
    assert any("back legs are closed at their quote" in a for a in r["assumptions"])


def test_underlying_strategies_are_not_backtested():
    chain, _ = daily_chain(20)
    with pytest.raises(ValueError, match="futures or ETF"):
        OptionsBacktester(chain, OptionsBacktestConfig(strategy="covered_call"))


def test_target_dte_picks_the_closest_expiry():
    chain, _ = daily_chain(30)
    bt = OptionsBacktester(chain, OptionsBacktestConfig(strategy="long_call", expiry_kind="target_dte", target_dte=20,
                                                        min_days_to_expiry=1))
    ts = chain.timestamps()[0]
    chosen = bt._pick_expiry(ts)
    dtes = [(pd.Timestamp(e) - ts).days for e in chain.expiries(ts)]
    assert (pd.Timestamp(chosen) - ts).days == min(dtes, key=lambda d: abs(d - 20))


def test_iv_rank_filter_uses_only_past_observations():
    chain, _ = daily_chain(70)
    cfg = OptionsBacktestConfig(strategy="long_straddle", iv_rank_max=50, iv_lookback=60)
    r = OptionsBacktester(chain, cfg).run()
    assert any("fewer than 20 past observations" in x for x in r["skipped"]["reason"])
    first_decision = r["skipped"]["decision_time"].iloc[0]
    assert first_decision == chain.timestamps()[0]          # no history yet -> skipped, never peeks ahead


def test_premium_filter_skips_small_credits():
    chain, _ = daily_chain(30)
    r = OptionsBacktester(chain, OptionsBacktestConfig(strategy="bull_put_spread", offset=10, width=1,
                                                       min_premium_points=500)).run()
    assert r["stats"]["n_trades"] == 0 and r["skipped"]["reason"].str.contains("premium filter").all()


def intraday_chain():
    """Two sessions of 5-minute bars (synthetic), the second day being an expiry."""
    rng = np.random.default_rng(9)
    rows, prices = [], []
    expiry = pd.Timestamp("2024-01-04")
    s = 22000.0
    for day in (pd.Timestamp("2024-01-03"), expiry):
        stamps = pd.date_range(day + pd.Timedelta(hours=9, minutes=10), day + pd.Timedelta(hours=15, minutes=35),
                               freq="5min")
        for ts in stamps:
            s *= np.exp(rng.normal(0, 0.0008))
            prices.append((ts, s))
            Tt = pricing.time_to_expiry(ts, expiry)
            for k in np.arange(21000, 23001, 50):           # a fixed listed strike set, as on the exchange
                for t in ("CALL", "PUT"):
                    p = pricing.price(t, s, k, Tt, 0.14)
                    rows.append({"timestamp": ts, "underlying": "NIFTY", "expiry": expiry, "strike": float(k),
                                 "option_type": t, "close": max(round(p / 0.05) * 0.05, 0.05),
                                 "underlying_price": s})
    return HistoricalChain(pd.DataFrame(rows), "NIFTY")


def test_intraday_template_session_timing_and_once_per_day():
    chain = intraday_chain()
    cfg = build_config("zero_dte_iron_condor", {"stop_loss_pct": None, "profit_target_pct": None})
    bt = OptionsBacktester(chain, cfg)
    assert bt.intraday
    r = bt.run()
    t = r["trades"]
    assert len(t) == 1                                        # one trade, on the expiry day only
    entry, exit_ = t.iloc[0].entry_time, t.iloc[0].exit_time
    assert entry.date() == pd.Timestamp("2024-01-04").date()
    assert entry.time() > pd.Timestamp("09:30").time()        # decided at 09:30, filled at the next bar
    assert t.iloc[0].exit_reason == "exit_time" and exit_.time() > pd.Timestamp("15:15").time()
    assert all(pd.Timestamp("09:15").time() <= ts.time() <= pd.Timestamp("15:30").time() for ts in r["equity"].index)


def test_intraday_settlement_at_1530_when_held():
    chain = intraday_chain()
    cfg = build_config("zero_dte_iron_condor", {"exit_time": None, "stop_loss_pct": None, "profit_target_pct": None})
    r = OptionsBacktester(chain, cfg).run()
    t = r["trades"].iloc[0]
    assert t.exit_reason == "expiry_settlement" and not t.settlement_estimated
    assert t.exit_time.time() == pd.Timestamp("15:30").time()


def test_intraday_templates_reject_daily_data():
    chain, _ = daily_chain(20)
    with pytest.raises(ValueError, match="intraday"):
        OptionsBacktester(chain, build_config("nine_twenty_short_straddle"))
    with pytest.raises(ValueError, match="outside the NSE session"):
        OptionsBacktester(intraday_chain(), build_config("nine_twenty_short_straddle", {"entry_time": "08:00"}))


def test_template_catalog():
    cat = catalog()
    assert len(cat) == len(TEMPLATES) >= 12
    groups = {c["group"] for c in cat}
    assert {"0DTE", "9:20 AM", "45 DTE", "Expiry day", "Volatility regime", "Calendar & volatility"} <= groups
    assert all(c["status"].startswith("Requires") for c in cat if c["requires_intraday"])
    with pytest.raises(ValueError, match="unknown template settings"):
        build_config("dte45_short_strangle", {"magic": 1})
    cfg = build_config("dte45_short_strangle", {"lots": 3})
    assert cfg.lots == 3 and cfg.target_dte == 45 and math.isclose(cfg.profit_target_pct, 50.0)
