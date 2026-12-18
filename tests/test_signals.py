"""Rule engine: indicators, conditions, state machine, strategies, runner, services, BANKNIFTY data."""

import json

import numpy as np
import pandas as pd
import pytest

from qtap import services
from qtap.signals import conditions as C
from qtap.signals import indicators as I
from qtap.signals.engine import RiskRule, simulate
from qtap.signals.runner import run_rule_backtest
from qtap.signals.strategies import EQUITY_STRATEGIES, generate, validate_params


@pytest.fixture
def bars():
    rng = np.random.default_rng(11)
    n = 600
    idx = pd.bdate_range("2020-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.012, n)))
    opn = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(close, opn) * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(close, opn) * (1 - np.abs(rng.normal(0, 0.004, n)))
    return pd.DataFrame({"Open": opn, "High": high, "Low": low, "Close": close,
                         "Volume": rng.integers(1e5, 2e5, n).astype(float)}, idx)


# ------------------------------------------------------------------ indicators & conditions
def test_cross_events_versus_state():
    idx = pd.RangeIndex(6)
    a = pd.Series([1, 2, 3, 2, 1, 2.0], idx)
    b = pd.Series([2, 2, 2, 2, 2, 2.0], idx)
    assert list(C.cross_above(a, b, idx)) == [False, False, True, False, False, False]
    assert list(C.cross_below(a, b, idx)) == [False, False, False, False, True, False]
    assert list(C.above(a, b, idx)) == [False, False, True, False, False, False]
    assert list(C.below(a, 2.0, idx)) == [True, False, False, False, True, False]
    assert not C.all_of([], idx).any()


def test_bollinger_and_zscore_formulas(bars):
    src = bars["Close"]
    bb = I.bollinger(src, 20, 2.5, "sma")
    i = 50
    window = src.iloc[i - 19:i + 1]
    assert bb["middle"].iloc[i] == pytest.approx(window.mean())
    assert bb["upper"].iloc[i] == pytest.approx(window.mean() + 2.5 * window.std())
    assert bb["zscore"].iloc[i] == pytest.approx((src.iloc[i] - window.mean()) / window.std())
    ema_bb = I.bollinger(src, 20, 2, "ema")
    assert not ema_bb["middle"].equals(bb["middle"])
    with pytest.raises(ValueError):
        I.bollinger(src, 20, 0)


def test_donchian_uses_only_prior_bars(bars):
    d = I.donchian(bars, 10)
    assert d["upper"].iloc[30] == pytest.approx(bars["High"].iloc[20:30].max())
    assert d["lower"].iloc[30] == pytest.approx(bars["Low"].iloc[20:30].min())


def test_vwap_requires_intraday_and_resets_each_session(bars):
    with pytest.raises(ValueError, match="intraday"):
        I.session_vwap(bars)
    ts = pd.date_range("2024-01-01 09:15", periods=6, freq="h").append(
        pd.date_range("2024-01-02 09:15", periods=6, freq="h"))
    intra = pd.DataFrame({"High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": 10.0}, ts)
    intra.iloc[6:, :3] = [201.0, 199.0, 200.0]
    v = I.session_vwap(intra)
    assert v.iloc[5] == pytest.approx(100) and v.iloc[6] == pytest.approx(200)   # reset on day 2


def test_price_sources(bars):
    assert I.price(bars, "hlc3").iloc[3] == pytest.approx(bars[["High", "Low", "Close"]].iloc[3].mean())
    with pytest.raises(ValueError):
        I.price(bars.drop(columns="Open"), "ohlc4")


# ------------------------------------------------------------------ state machine
def _series(vals, start="2024-01-01"):
    return pd.Series(vals, pd.bdate_range(start, periods=len(vals)), dtype=float)


def test_percent_stop_and_take_profit_on_close():
    close = _series([100, 100, 96, 94, 100, 100, 111, 112])
    entry = pd.Series([True, False, False, False, True, False, False, False], close.index)
    pos, ev = simulate(close, entry, None, mode="long_only", stop=RiskRule("percent", 5),
                       target=RiskRule("percent", 10))
    assert list(pos) == [1, 1, 1, 0, 1, 1, 0, 0]
    assert [e["reason"] for e in ev] == ["entry_signal", "stop_loss", "entry_signal", "take_profit"]


def test_atr_stop_uses_atr_at_entry():
    close = _series([100, 99, 97, 95])
    atr = _series([2, 2, 10, 10])
    pos, ev = simulate(close, pd.Series([True, False, False, False], close.index), None,
                       stop=RiskRule("atr", 2), atr=atr)
    assert list(pos) == [1, 1, 1, 0] and ev[-1]["reason"] == "stop_loss"   # 2 x ATR(entry)=4 -> stop at <= 96


def test_long_short_reversal_and_short_only():
    close = _series([10, 11, 12, 11, 10, 9])
    el = pd.Series([True, False, False, False, False, False], close.index)
    es = pd.Series([False, False, False, True, False, False], close.index)
    pos, ev = simulate(close, el, None, es, None, mode="long_short")
    assert list(pos) == [1, 1, 1, -1, -1, -1]
    assert [e["reason"] for e in ev] == ["entry_signal", "reversal", "entry_signal"]
    pos2, _ = simulate(close, el, None, es, None, mode="short_only")
    assert list(pos2) == [0, 0, 0, -1, -1, -1]
    pos3, _ = simulate(close, el, None, es, None, mode="long_only")
    assert list(pos3) == [1, 1, 1, 1, 1, 1]


def test_invalid_risk_rules():
    with pytest.raises(ValueError):
        RiskRule("percent", 0)
    with pytest.raises(ValueError):
        RiskRule("trailing", 5)


# ------------------------------------------------------------------ strategies
@pytest.mark.parametrize("key", list(EQUITY_STRATEGIES))
def test_every_strategy_runs_without_lookahead(bars, key):
    base = generate(key, bars, {}).position
    cut = bars.index[400]
    tampered = bars.copy()
    tampered.loc[cut:, ["Open", "High", "Low", "Close"]] *= np.linspace(0.6, 1.8, len(tampered.loc[cut:]))[:, None]
    after = generate(key, tampered, {}).position
    pd.testing.assert_series_equal(base.loc[:cut].iloc[:-1], after.loc[:cut].iloc[:-1])
    assert set(base.unique()) <= {-1.0, 0.0, 1.0}


def test_ma_rules_entry_requires_cross_and_filter(bars):
    p = validate_params("ma_rules", {})
    sig = generate("ma_rules", bars, p)
    src = bars["Close"]
    e9, e21, s200 = (I.price(bars) .ewm(span=9, adjust=False, min_periods=9).mean(),
                     src.ewm(span=21, adjust=False, min_periods=21).mean(),
                     src.rolling(200, min_periods=200).mean())
    for ev in [e for e in sig.events if e["reason"] == "entry_signal"]:
        d = ev["date"]
        i = src.index.get_loc(d)
        assert e9.iloc[i] > e21.iloc[i] and e9.iloc[i - 1] <= e21.iloc[i - 1]   # a real cross on this bar
        assert src.iloc[i] > s200.iloc[i]                                       # confirmation filter


def test_ma_rules_validation(bars):
    with pytest.raises(ValueError, match="not in the moving-average list"):
        generate("ma_rules", bars, {"entry": [{"op": "cross_above", "left": "EMA 5", "right": "EMA 21"}]})
    with pytest.raises(ValueError, match="crossover event"):
        generate("ma_rules", bars, {"entry": [{"op": "above", "left": "price", "right": "SMA 200"}]})
    state = generate("ma_rules", bars, {"entry": [{"op": "above", "left": "price", "right": "SMA 200"}],
                                        "allow_state_entry": True, "exit": []})
    assert state.position.sum() > 0
    with pytest.raises(ValueError, match="duplicate"):
        validate_params("ma_rules", {"mas": [{"type": "sma", "period": 20}, {"type": "SMA", "period": 20}]})
    with pytest.raises(ValueError, match="does not accept"):
        validate_params("ma_rules", {"fast": 9})


@pytest.mark.parametrize("rule", ["touch", "close_outside", "reentry"])
def test_bollinger_entry_rules(bars, rule):
    sig = generate("bollinger_reversion", bars, {"entry_rule": rule, "k": 2.0})
    bb = I.bollinger(bars["Close"], 20, 2.0)
    for ev in [e for e in sig.events if e["reason"] == "entry_signal" and e["side"] == "LONG"]:
        i = bars.index.get_loc(ev["date"])
        if rule == "touch":
            assert bars["Low"].iloc[i] <= bb["lower"].iloc[i]
        elif rule == "close_outside":
            assert bars["Close"].iloc[i] < bb["lower"].iloc[i]
        else:
            assert bars["Close"].iloc[i] >= bb["lower"].iloc[i] and bars["Close"].iloc[i - 1] < bb["lower"].iloc[i - 1]


def test_bollinger_std_choices_change_signals(bars):
    counts = {k: len(generate("bollinger_reversion", bars, {"k": k, "entry_rule": "close_outside"}).events)
              for k in (1.0, 1.5, 2.0, 2.5, 3.0)}
    assert counts[1.0] >= counts[2.0] >= counts[3.0]


def test_zscore_thresholds_and_stop_block(bars):
    with pytest.raises(ValueError, match="exit < entry < stop"):
        generate("zscore_reversion", bars, {"entry_z": 2, "exit_z": 2.5})
    sig = generate("zscore_reversion", bars, {"entry_z": 1.5, "exit_z": 0.3, "stop_z": 2.0, "mode": "long_short"})
    z = I.zscore(bars["Close"], 20)
    for ev in sig.events:
        if ev["reason"] == "entry_signal":
            assert abs(z.loc[ev["date"]]) >= 1.5


def test_indicator_parameter_validation(bars):
    with pytest.raises(ValueError):
        generate("rsi", bars, {"oversold": 60, "overbought": 40})
    with pytest.raises(ValueError):
        generate("macd", bars, {"fast": 30, "slow": 20})
    with pytest.raises(ValueError):
        generate("donchian_breakout", bars, {"entry_n": 10, "exit_n": 20})
    with pytest.raises(ValueError, match="between"):
        validate_params("bollinger_reversion", {"k": 50})


# ------------------------------------------------------------------ runner
def test_runner_sizing_costs_and_exit_reasons(bars):
    full, _ = run_rule_backtest(bars, "macd", {}, commission_bps=0, slippage_bps=0)
    half, _ = run_rule_backtest(bars, "macd", {}, commission_bps=0, slippage_bps=0,
                                sizing_kw={"position_pct": 50})
    # half the capital deployed: the first day is exactly half; weights then drift with the market
    assert half.returns.iloc[0] == pytest.approx(full.returns.iloc[0] * 0.5)
    assert half.extra["turnover_per_year"] == pytest.approx(full.extra["turnover_per_year"] * 0.5, rel=0.02)
    paid, _ = run_rule_backtest(bars, "macd", {})
    assert paid.returns.sum() < full.returns.sum()
    assert set(paid.trades["exit_reason"]) <= {"exit_signal", "stop_loss", "take_profit", "reversal", "open",
                                                "zscore_stop"}
    vt, _ = run_rule_backtest(bars, "trend_vol_target", {})
    assert vt.extra["sizing"] == "vol_target"
    with pytest.raises(ValueError):
        run_rule_backtest(bars, "macd", {}, sizing_kw={"position_pct": 150})


def test_runner_next_open_differs_but_keeps_signals(bars):
    a, sa = run_rule_backtest(bars, "donchian_breakout", {})
    b, sb = run_rule_backtest(bars, "donchian_breakout", {}, execution="next_open")
    assert sa.events == sb.events and not a.returns.equals(b.returns)


# ------------------------------------------------------------------ services & data
def test_service_payload_is_json_and_labelled():
    r = services.run_equity_strategy("^NSEBANK", "bollinger_reversion", {"k": 2.5}, start="2021-01-01")
    json.dumps(r)
    assert r["data_source"].startswith("HISTORICAL") and r["instrument"] == "^NSEBANK"
    assert {"ohlc", "overlays", "markers", "subpanels"} <= set(r["chart"])
    assert len(r["chart"]["ohlc"]["dates"]) == len(r["chart"]["ohlc"]["close"])
    assert {"Total Return", "CAGR", "Sharpe", "Sortino", "Max Drawdown", "Win Rate", "Profit Factor",
            "Trades"} <= set(r["metrics"])
    with pytest.raises(services.ServiceError):
        services.run_equity_strategy("^NSEI", "rsi", {"oversold": 80, "overbought": 20})


def test_weekly_and_catalog():
    r = services.run_equity_strategy("^NSEI", "momentum", {"lookback": 26}, timeframe="weekly")
    assert r["timeframe"] == "weekly"
    cat = services.equity_strategy_catalog()
    assert set(cat) == set(EQUITY_STRATEGIES) and all(cat[k]["params"] for k in cat)


def test_pairs_and_index_comparison():
    p = services.run_pairs_strategy("HDFCBANK.NS", "ICICIBANK.NS", start="2021-01-01")
    assert "cointegration" in p and p["metrics"]["Trades"] >= 0
    c = services.index_comparison(("^NSEI", "^NSEBANK", "NOPE.NS"))
    assert c["instruments"] == ["^NSEI", "^NSEBANK"] and c["missing"][0]["instrument"] == "NOPE.NS"
    with pytest.raises(services.ServiceError):
        services.index_comparison(("^NSEI", "NOPE.NS"))


def test_banknifty_snapshot_is_present_and_validated():
    from qtap.data.loader import load_panel, validate_index_frame
    close = load_panel("close")
    bank = close["^NSEBANK"].dropna()
    assert bank.index[0] == pd.Timestamp("2015-01-01") and len(bank) > 2900
    assert not bank.equals(close["^NSEI"].dropna())
    frame = pd.DataFrame({c: load_panel(c.lower())["^NSEBANK"] for c in ("Open", "High", "Low", "Close")}).dropna()
    validate_index_frame(frame)
    bad = frame.copy()
    bad.iloc[5, bad.columns.get_loc("High")] = bad.iloc[5]["Low"] - 1
    with pytest.raises(ValueError, match="High < Low"):
        validate_index_frame(bad)
