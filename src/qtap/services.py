"""Service layer shared by the REST API, the dashboard and the agent tools.

Each public function takes plain arguments, calls the deterministic quant
library and returns a JSON-safe dict (NaN/inf -> None, timestamps -> ISO
strings). Since all three front ends go through this module, a number shown in
the dashboard, returned by the API and quoted by the assistant is always
computed by the same code.

Instruments are either tickers from the bundled NSE snapshot or uploaded
datasets referenced as ``dataset:<id>``.
"""

import math
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from qtap.analytics import market, risk
from qtap.backtest import research as bt
from qtap.backtest.engine import rebalance_dates, run_backtest
from qtap.backtest.strategies import STRATEGIES
from qtap.config import BENCHMARK, INDICES, SECTORS, TRADING_DAYS, UNIVERSE
from qtap.data.loader import load_panel
from qtap.data.upload import parse_ohlcv_csv
from qtap.indicators.technical import add_all_indicators
from qtap.research import statistics as st

DATASET_PREFIX = "dataset:"


class ServiceError(ValueError):
    """Invalid request (unknown ticker, too little data...). Safe to show."""


# ------------------------------------------------------------------ JSON safety
def to_jsonable(obj, max_rows=None):
    """Recursively convert numpy/pandas objects to JSON-safe Python values."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(obj, (pd.Timestamp, date)):
        return obj.date().isoformat() if isinstance(obj, pd.Timestamp) else obj.isoformat()
    if isinstance(obj, pd.Series):
        s = obj.iloc[-max_rows:] if max_rows else obj
        return {str(to_jsonable(k)): to_jsonable(v) for k, v in s.items()}
    if isinstance(obj, pd.DataFrame):
        df = obj.iloc[-max_rows:] if max_rows else obj
        return {str(to_jsonable(c)): to_jsonable(df[c]) for c in df.columns}
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v, max_rows) for k, v in obj.items()}
    if isinstance(obj, (np.ndarray, pd.Index, pd.api.extensions.ExtensionArray)):
        # array-likes must become lists; falling through to str() would turn numbers into text
        return [to_jsonable(v, max_rows) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v, max_rows) for v in obj]
    if isinstance(obj, Path):
        return obj.as_posix()
    return str(obj)


def series_points(s: pd.Series) -> dict:
    """Compact series for charts: {'dates': [...], 'values': [...]}."""
    s = s.dropna()
    return {"dates": [d.date().isoformat() for d in s.index], "values": [to_jsonable(v) for v in s.values]}


def _metrics(summary: pd.Series) -> dict:
    return {k: to_jsonable(v) for k, v in summary.items()}


# ------------------------------------------------------------------ data access
@lru_cache(maxsize=8)
def _panel(field: str) -> pd.DataFrame:
    return load_panel(field)


def snapshot_tickers() -> list[str]:
    cols = set(_panel("close").columns)
    return [t for t in UNIVERSE + list(INDICES) if t in cols]


def list_instruments() -> dict:
    close = _panel("close")
    out = {
        "snapshot": {
            "tickers": snapshot_tickers(), "benchmark": BENCHMARK,
            "start_date": close.index[0].date().isoformat(), "end_date": close.index[-1].date().isoformat(),
            "sectors": {t: SECTORS.get(t, "Index") for t in snapshot_tickers()},
        },
        "datasets": [],
    }
    try:
        out["datasets"] = list_datasets()
    except Exception:  # database unavailable must not break read-only analytics
        pass
    return out


def _date_slice(frame, start=None, end=None):
    sliced = frame.loc[pd.Timestamp(start) if start else None: pd.Timestamp(end) if end else None]
    return sliced


def load_instrument(instrument: str, start=None, end=None, min_rows=60) -> pd.DataFrame:
    """OHLCV frame for a snapshot ticker or an uploaded dataset."""
    instrument = (instrument or "").strip()
    if instrument.startswith(DATASET_PREFIX):
        frame = _load_dataset_frame(instrument[len(DATASET_PREFIX):])
    else:
        ticker = instrument.upper()
        if ticker not in snapshot_tickers():
            raise ServiceError(f"unknown instrument {instrument!r}; use list_instruments to see what is available")
        frame = pd.DataFrame({f.capitalize(): _panel(f)[ticker] for f in ("open", "high", "low", "close", "volume")})
        frame = frame.dropna(subset=["Close"])
        instrument = ticker
    frame = _date_slice(frame, start, end)
    if len(frame) < min_rows:
        raise ServiceError(f"{instrument} has only {len(frame)} rows in the requested window (need {min_rows})")
    frame.attrs["instrument"] = instrument
    return frame


def _close(instrument, start=None, end=None, min_rows=60) -> pd.Series:
    frame = load_instrument(instrument, start, end, min_rows)
    return frame["Close"].rename(frame.attrs["instrument"])


# ------------------------------------------------------------------ market
def get_market_overview(instrument: str, end=None) -> dict:
    frame = load_instrument(instrument, end=end, min_rows=30)
    return to_jsonable(market.market_overview(frame, frame.attrs["instrument"]))


def get_unusual_moves(instrument: str, start=None, end=None, z_threshold=3.0, limit=15) -> dict:
    frame = load_instrument(instrument, start, end)
    moves = market.unusual_moves(frame, z_threshold=z_threshold)
    recent = moves.iloc[-limit:]
    return {
        "instrument": frame.attrs["instrument"], "window_start": frame.index[0].date().isoformat(),
        "window_end": frame.index[-1].date().isoformat(), "z_threshold": z_threshold,
        "total_flagged": int(len(moves)),
        "method": "return z-score vs trailing 63-day window (shifted, no look-ahead) or volume > 3x trailing median",
        "most_recent": [{"date": d.date().isoformat(), **{k: to_jsonable(v) for k, v in row.items()}}
                        for d, row in recent.iterrows()],
    }


def get_price_history(instrument: str, start=None, end=None, indicators=True) -> pd.DataFrame:
    """Frame for charts (not JSON-converted; used by the dashboard and API)."""
    frame = load_instrument(instrument, start, end, min_rows=2)
    return add_all_indicators(frame) if indicators else frame


# ------------------------------------------------------------------ risk
def get_risk_metrics(instrument: str, start=None, end=None, benchmark: str | None = BENCHMARK,
                     include_series=False) -> dict:
    close = _close(instrument, start, end)
    rets = close.pct_change().dropna()
    bench = None
    if benchmark and benchmark != close.name:
        bench = _close(benchmark, start, end).pct_change().dropna()
    summary = risk.performance_summary(rets, bench, close.name)
    logr = market.log_returns(close)
    out = {
        "instrument": close.name, "window_start": rets.index[0].date().isoformat(),
        "window_end": rets.index[-1].date().isoformat(), "n_obs": int(len(rets)),
        "benchmark": benchmark if bench is not None else None,
        "metrics": _metrics(summary),
        "var_95_1d": {m: to_jsonable(risk.value_at_risk(rets, 0.95, m))
                      for m in ("historical", "gaussian", "cornish-fisher")},
        "var_99_1d": {m: to_jsonable(risk.value_at_risk(rets, 0.99, m))
                      for m in ("historical", "gaussian", "cornish-fisher")},
        "cvar_99_1d": to_jsonable(risk.conditional_var(rets, 0.99)),
        "log_return_mean_annualised": to_jsonable(logr.mean() * TRADING_DAYS),
        "rolling_vol_21d_latest": to_jsonable(market.rolling_volatility(rets, 21).iloc[-1]),
        "rolling_vol_21d_range": [to_jsonable(market.rolling_volatility(rets, 21).min()),
                                  to_jsonable(market.rolling_volatility(rets, 21).max())],
        "conventions": "simple daily returns; annualised with 252 days; risk-free rate 6.5%; VaR/CVaR are positive loss fractions",
    }
    if include_series:
        out["series"] = {
            "drawdown": series_points(risk.drawdown_series(rets)),
            "rolling_vol_21d": series_points(market.rolling_volatility(rets, 21)),
            "returns": series_points(rets),
        }
    return out


def get_portfolio_risk(instruments: list[str], method="equal_weight", weights: dict | None = None,
                       lookback=252, start=None, end=None, include_series=False) -> dict:
    """Current allocation + risk decomposition, and a monthly-rebalanced history."""
    from qtap.portfolio.optimizers import ALLOCATORS, backtest_allocation, ledoit_wolf_cov, risk_contributions

    if len(set(instruments)) < 2:
        raise ServiceError("a portfolio needs at least 2 distinct instruments")
    close = pd.concat([_close(i, start, end) for i in dict.fromkeys(instruments)], axis=1, sort=True).dropna()
    if len(close) < lookback + 60:
        raise ServiceError(f"need at least {lookback + 60} common rows, got {len(close)}")
    window = close.pct_change().iloc[-lookback:].dropna()
    cov = ledoit_wolf_cov(window)

    if weights:
        w = pd.Series(weights, dtype=float).reindex(close.columns)
        if w.isna().any() or (w < 0).any() or w.sum() <= 0:
            raise ServiceError("weights must be non-negative and cover every instrument")
        w = w / w.sum()
        method = "custom"
        target = pd.DataFrame(np.tile(w.values, (len(close), 1)), close.index, close.columns)
        hist_rets = run_backtest(target, close, rebalance_mask=rebalance_dates(close.index, "ME"),
                                 name="custom").returns
    else:
        if method not in ALLOCATORS:
            raise ServiceError(f"method must be one of {sorted(ALLOCATORS)}")
        w = ALLOCATORS[method](window, cov)
        hist_rets = backtest_allocation(close, method, lookback).returns

    rc = pd.Series(risk_contributions(w, cov), cov.index)
    port_vol = float(np.sqrt(w.values @ cov.values @ w.values))
    out = {
        "method": method, "instruments": list(close.columns), "lookback_days": lookback,
        "as_of": close.index[-1].date().isoformat(),
        "weights": to_jsonable(w), "risk_contributions": to_jsonable(rc),
        "ex_ante_volatility_ann": port_vol,
        "diversification_ratio": float((w * np.sqrt(np.diag(cov))).sum() / port_vol),
        "historical_backtest": {
            "window_start": hist_rets.index[0].date().isoformat(),
            "rebalance": ("monthly back to the fixed weights" if method == "custom"
                          else "monthly, trailing-window re-optimisation"),
            "metrics": _metrics(risk.performance_summary(hist_rets, name=method)),
        },
        "average_pairwise_correlation": to_jsonable(
            window.corr().where(np.triu(np.ones((len(w), len(w)), bool), 1)).stack().dropna().mean()),
    }
    if include_series:
        out["series"] = {"equity": series_points(risk.equity_curve(hist_rets)),
                         "drawdown": series_points(risk.drawdown_series(hist_rets))}
        out["correlation"] = to_jsonable(window.corr())
    return out


# ------------------------------------------------------------------ statistics
def _series_for(instrument, series, start, end):
    close = _close(instrument, start, end)
    if series == "log_price":
        return np.log(close)
    if series == "log_returns":
        return market.log_returns(close)
    if series == "returns":
        return close.pct_change().dropna()
    raise ServiceError("series must be 'log_price', 'log_returns' or 'returns'")


def run_stationarity(instrument: str, series="log_price", start=None, end=None) -> dict:
    s = _series_for(instrument, series, start, end)
    return to_jsonable({"instrument": s.name, "series": series, **st.stationarity_report(s)})


def run_distribution(instrument: str, start=None, end=None) -> dict:
    r = _series_for(instrument, "returns", start, end)
    return to_jsonable({"instrument": r.name, **st.return_distribution(r)})


def run_mean_return_test(instrument: str, start=None, end=None) -> dict:
    r = _series_for(instrument, "returns", start, end)
    return to_jsonable({"instrument": r.name, **st.mean_return_test(r)})


def run_market_regression(instrument: str, benchmark=BENCHMARK, start=None, end=None) -> dict:
    y = _series_for(instrument, "returns", start, end)
    x = _series_for(benchmark, "returns", start, end).rename("market")
    if y.name == benchmark:
        raise ServiceError("instrument and benchmark are the same series")
    res = st.linear_regression(y, x)
    res.pop("residuals"), res.pop("fitted")
    c = res["coefficients"]
    res["alpha_annualised"] = c["const"]["coef"] * TRADING_DAYS
    res["beta"] = c["market"]["coef"]
    return to_jsonable({"instrument": y.name, "benchmark": benchmark, "model": "r_i = alpha + beta * r_m + e", **res})


def run_correlation(instruments: list[str], method="pearson", start=None, end=None, include_matrix=True) -> dict:
    if len(set(instruments)) < 2:
        raise ServiceError("need at least 2 distinct instruments")
    rets = pd.concat([_close(i, start, end).pct_change() for i in dict.fromkeys(instruments)], axis=1, sort=True)
    res = st.correlation_analysis(rets, method)
    if not include_matrix:
        res.pop("correlation"), res.pop("covariance_annualised")
    return to_jsonable(res)


def run_cointegration(instrument_y: str, instrument_x: str, start=None, end=None) -> dict:
    y, x = _close(instrument_y, start, end), _close(instrument_x, start, end)
    return to_jsonable({"y": y.name, "x": x.name, **st.cointegration_test(y, x)})


def scan_cointegrated_pairs(start=None, end=None, same_sector_only=True, max_pairs=10) -> dict:
    """Engle-Granger screen across the snapshot universe (expensive: hundreds of tests)."""
    from qtap.research.pairs import find_pairs

    close = _panel("close")[UNIVERSE].pipe(_date_slice, start, end).dropna(axis=1)
    if len(close) < 250:
        raise ServiceError("need at least 250 rows for a pairs scan")
    pairs = find_pairs(close, sectors=SECTORS if same_sector_only else None, min_return_corr=0.4)
    n = close.shape[1]
    return to_jsonable({
        "window_start": close.index[0].date().isoformat(), "window_end": close.index[-1].date().isoformat(),
        "same_sector_only": same_sector_only, "candidates_tested_upper_bound": n * (n - 1) // 2,
        "pairs": pairs.head(max_pairs).to_dict(orient="records"),
        "warning": "In-sample screen across many pairs: expect false discoveries. Validate out of sample before use.",
    })


# ------------------------------------------------------------------ backtesting
def list_strategies() -> dict:
    from qtap.backtest.strategies import STRATEGY_LABELS
    return {name: {"label": STRATEGY_LABELS.get(name, name), "defaults": bt.strategy_params(name),
                   "doc": (fn.__doc__ or "").strip().splitlines()[0]}
            for name, fn in STRATEGIES.items()}


def run_strategy_backtest(instrument: str, strategy: str, params: dict | None = None, sizing="full",
                          sizing_kw: dict | None = None, commission_bps=3.0, slippage_bps=5.0,
                          start=None, end=None, include_series=False, max_trades=20) -> dict:
    close = _close(instrument, start, end, min_rows=120)
    try:
        run = bt.run_strategy(close, strategy, params, sizing, sizing_kw,
                              commission_bps=commission_bps, slippage_bps=slippage_bps)
    except ValueError as exc:
        raise ServiceError(str(exc)) from exc
    res = run.result
    out = {
        "instrument": close.name, "strategy": strategy,
        "params": {**bt.strategy_params(strategy), **run.params}, "sizing": run.sizing,
        "costs_bps_per_unit_turnover": commission_bps + slippage_bps,
        "execution": "signal at close t, position held from t+1 (1-bar lag)",
        "window_start": res.returns.index[0].date().isoformat(), "window_end": res.returns.index[-1].date().isoformat(),
        "metrics": _metrics(run.summary()),
        "buy_and_hold_metrics": _metrics(risk.performance_summary(run.benchmark_returns, name="buy_and_hold")),
        "exposure_share_of_days": to_jsonable((res.weights.iloc[:, 0].abs() > 1e-9).mean()),
        "recent_trades": to_jsonable(run.trades.tail(max_trades).to_dict(orient="records")),
    }
    if include_series:
        out["series"] = {"equity": series_points(res.equity),
                         "buy_and_hold": series_points(risk.equity_curve(run.benchmark_returns)),
                         "drawdown": series_points(risk.drawdown_series(res.returns)),
                         "position": series_points(res.weights.iloc[:, 0])}
        out["trades"] = to_jsonable(run.trades.to_dict(orient="records"))
    return out


DEFAULT_COMPARISON = [
    {"strategy": "ma_crossover", "params": {"fast": 50, "slow": 200}, "name": "SMA crossover 50/200"},
    {"strategy": "tsmom", "params": {"lookback": 126, "long_only": True}, "name": "Time-series momentum"},
    {"strategy": "rsi_reversion", "params": {}, "name": "RSI mean reversion"},
    {"strategy": "bollinger_reversion", "params": {}, "name": "Bollinger mean reversion"},
]


def run_strategy_comparison(instrument: str, specs: list[dict] | None = None, start=None, end=None,
                            commission_bps=3.0, slippage_bps=5.0, include_series=False) -> dict:
    close = _close(instrument, start, end, min_rows=250)
    specs = specs or DEFAULT_COMPARISON
    try:
        table = bt.compare_strategies(close, specs, commission_bps=commission_bps, slippage_bps=slippage_bps)
    except ValueError as exc:
        raise ServiceError(str(exc)) from exc
    out = {
        "instrument": close.name, "costs_bps_per_unit_turnover": commission_bps + slippage_bps,
        "common_window_note": "all strategies evaluated from the date the slowest one goes live",
        "strategies": {col: _metrics(table[col]) for col in table.columns},
        "ranking_by_sharpe": [c for c in table.loc["Sharpe"].sort_values(ascending=False).index],
        "caveat": "In-sample comparison with fixed parameters; use validate_strategy_oos for an out-of-sample estimate.",
    }
    if include_series:
        curves = {}
        for s in specs:
            run = bt.run_strategy(close, s["strategy"], s.get("params"), s.get("sizing", "full"),
                                  name=s.get("name"), commission_bps=commission_bps, slippage_bps=slippage_bps)
            curves[run.result.name] = run.result.returns
        start_common = max(r.index[0] for r in curves.values())
        curves["buy_and_hold"] = close.pct_change().dropna()
        out["series"] = {k: series_points(risk.equity_curve(v.loc[start_common:])) for k, v in curves.items()}
    return out


def run_oos_validation(instrument: str, strategy: str, param_grid: dict, train_fraction=0.7,
                       objective="Sharpe", start=None, end=None, include_series=False) -> dict:
    close = _close(instrument, start, end, min_rows=500)
    try:
        res = bt.train_test_validation(close, strategy, param_grid, train_fraction, objective)
    except ValueError as exc:
        raise ServiceError(str(exc)) from exc
    degradation = res["train_score"] - res["test_score"]
    out = {
        "instrument": close.name, **{k: res[k] for k in ("strategy", "objective", "split_date", "n_candidates",
                                                         "chosen_params", "train_score", "test_score",
                                                         "best_possible_test_score", "test_rank")},
        "score_degradation": degradation,
        "train_metrics": _metrics(res["train_summary"]), "test_metrics": _metrics(res["test_summary"]),
        "buy_and_hold_test_metrics": _metrics(res["buy_and_hold_test"]),
        "candidates": [{"params": p, "train": to_jsonable(a), "test": to_jsonable(b)}
                       for p, a, b in res["candidates"].itertuples(index=False)],
        "method": "parameters chosen on the training window only; test window never used for selection",
    }
    if include_series:
        out["series"] = {"test_equity": series_points(risk.equity_curve(res["test_returns"]))}
    return to_jsonable(out)


EXECUTION_TEXT = {
    "signal_close": "signal at the close of bar t, filled at that close; returns from bar t+1 (no look-ahead)",
    "next_open": "signal at the close of bar t, filled at the open of bar t+1 (overnight move on the old position)",
}


# ------------------------------------------------------------------ moving-average lab
TIMEFRAMES = {"daily": (None, 252), "weekly": ("W-FRI", 52), "monthly": ("ME", 12)}
PRICE_SOURCES = {
    "close": "Close", "open": "Open", "high": "High", "low": "Low",
    "hl2": "(High + Low) / 2", "hlc3": "Typical (High + Low + Close) / 3", "ohlc4": "(Open + High + Low + Close) / 4",
}
_PRICE_COLUMNS = {"close": ["Close"], "open": ["Open"], "high": ["High"], "low": ["Low"], "hl2": ["High", "Low"],
                  "hlc3": ["High", "Low", "Close"], "ohlc4": ["Open", "High", "Low", "Close"]}


def load_bars(instrument: str, timeframe="daily", start=None, end=None, min_rows=30) -> pd.DataFrame:
    """OHLCV bars at a daily, weekly (Friday) or monthly (month-end) timeframe.

    Resampled bars only use the days inside each period, and a bar is labelled
    at its period end, so nothing from a later period leaks in.
    """
    if timeframe not in TIMEFRAMES:
        raise ServiceError(f"timeframe must be one of {sorted(TIMEFRAMES)}")
    frame = load_instrument(instrument, start, end, min_rows=2)
    name = frame.attrs["instrument"]
    rule = TIMEFRAMES[timeframe][0]
    if rule:
        agg = {c: f for c, f in (("Open", "first"), ("High", "max"), ("Low", "min"), ("Close", "last"),
                                 ("Volume", "sum")) if c in frame}
        frame = frame.resample(rule).agg(agg).dropna(subset=["Close"])
    if len(frame) < min_rows:
        raise ServiceError(f"{name} has only {len(frame)} {timeframe} bars in the requested window (need {min_rows})")
    frame.attrs["instrument"] = name
    return frame


def price_series(frame: pd.DataFrame, source="close") -> pd.Series:
    """The price the moving averages are computed on (trades are always valued at the close)."""
    if source not in _PRICE_COLUMNS:
        raise ServiceError(f"price source must be one of {sorted(_PRICE_COLUMNS)}")
    missing = [c for c in _PRICE_COLUMNS[source] if c not in frame or frame[c].isna().all()]
    if missing:
        raise ServiceError(f"price source '{source}' needs columns {missing}, which this instrument lacks")
    return frame[_PRICE_COLUMNS[source]].mean(axis=1)


def _ma_spec(cfg: dict) -> tuple[str, dict, str]:
    """Normalise one MA configuration into (strategy, params, label), validating periods and types."""
    from qtap.backtest.strategies import validate_ma_periods
    from qtap.indicators.technical import MA_TYPES, validate_period

    kind = cfg.get("kind", "crossover")
    long_only = bool(cfg.get("long_only", True))
    try:
        if kind == "crossover":
            ft, sl = str(cfg.get("fast_type", "sma")).lower(), str(cfg.get("slow_type", "sma")).lower()
            for t in (ft, sl):
                if t not in MA_TYPES:
                    raise ValueError(f"moving-average type must be SMA or EMA, got {t!r}")
            f, s = validate_ma_periods(cfg.get("fast_period"), cfg.get("slow_period"))
            params = {"fast": f, "slow": s, "fast_type": ft, "slow_type": sl, "long_only": long_only}
            return "ma_cross", params, f"{ft.upper()} {f} / {sl.upper()} {s}"
        if kind == "single":
            t = str(cfg.get("ma_type", "sma")).lower()
            if t not in MA_TYPES:
                raise ValueError(f"moving-average type must be SMA or EMA, got {t!r}")
            p = validate_period(cfg.get("period"), "period")
            return "price_ma", {"period": p, "ma_type": t, "long_only": long_only}, f"Price vs {t.upper()} {p}"
    except (TypeError, ValueError) as exc:
        raise ServiceError(str(exc)) from exc
    raise ServiceError("kind must be 'crossover' or 'single'")


def _ma_lines(signal_price, strategy, params) -> dict:
    from qtap.indicators.technical import moving_average

    if strategy == "ma_cross":
        return {f"{params['fast_type'].upper()} {params['fast']}":
                moving_average(signal_price, params["fast"], params["fast_type"]),
                f"{params['slow_type'].upper()} {params['slow']}":
                moving_average(signal_price, params["slow"], params["slow_type"])}
    return {f"{params['ma_type'].upper()} {params['period']}":
            moving_average(signal_price, params["period"], params["ma_type"])}


def _signal_events(signal: pd.Series) -> list[dict]:
    """BUY/SELL markers on the bar where the decision was made (executed on the next bar)."""
    change = signal.diff().fillna(signal)
    return [{"date": d.date().isoformat(), "action": "BUY" if v > 0 else "SELL", "position_after": float(signal[d])}
            for d, v in change[change != 0].items()]


def run_ma_backtest(instrument: str, config: dict, timeframe="daily", price_source="close", start=None, end=None,
                    initial_capital=1_000_000.0, commission_bps=3.0, slippage_bps=5.0, include_series=True,
                    execution="signal_close") -> dict:
    """Backtest one moving-average configuration with the standard engine and cost model."""
    strategy, params, label = _ma_spec(config)
    bars = load_bars(instrument, timeframe, start, end)
    close, ppy = bars["Close"].rename(bars.attrs["instrument"]), TIMEFRAMES[timeframe][1]
    sig_price = price_series(bars, price_source)
    warmup = params.get("slow", params.get("period"))
    if len(close) <= warmup + 2:
        raise ServiceError(f"not enough {timeframe} bars ({len(close)}) for a {warmup}-period moving average")
    try:
        run = bt.run_strategy(close, strategy, params, commission_bps=commission_bps, slippage_bps=slippage_bps,
                              name=label, signal_price=sig_price, periods=ppy, execution=execution,
                              open_prices=bars.get("Open"))
    except ValueError as exc:
        raise ServiceError(str(exc)) from exc
    res = run.result
    m = _metrics(run.summary())
    bench = run.benchmark_returns
    out = {
        "instrument": close.name, "label": label, "strategy": strategy, "params": params, "timeframe": timeframe,
        "price_source": price_source, "initial_capital": initial_capital,
        "costs_bps_per_unit_turnover": commission_bps + slippage_bps,
        "execution": EXECUTION_TEXT[execution], "execution_model": execution,
        "deferred_fills": res.meta.get("deferred_fills", 0),
        "window_start": res.returns.index[0].date().isoformat(), "window_end": res.returns.index[-1].date().isoformat(),
        "metrics": m, "final_equity": initial_capital * (1 + m["Total Return"]),
        "benchmark": {"name": f"Buy & hold {close.name}",
                      "metrics": {**_metrics(risk.performance_summary(bench, name="buy_and_hold", periods=ppy)),
                                  "Total Return": to_jsonable((1 + bench).prod() - 1)}},
        "signals": _signal_events(run.signal),
        "trades": to_jsonable(run.trades.to_dict(orient="records")),
    }
    if include_series:
        out["series"] = {
            "equity": series_points(initial_capital * res.equity),
            "benchmark_equity": series_points(initial_capital * risk.equity_curve(bench)),
            "drawdown": series_points(risk.drawdown_series(res.returns)),
            "price": series_points(sig_price), "close": series_points(close),
            "moving_averages": {k: series_points(v) for k, v in _ma_lines(sig_price, strategy, params).items()},
        }
    return to_jsonable(out)


def run_ma_comparison(instrument: str, configs: list[dict], timeframe="daily", price_source="close", start=None,
                      end=None, initial_capital=1_000_000.0, commission_bps=3.0, slippage_bps=5.0,
                      include_series=True, execution="signal_close") -> dict:
    """Compare MA configurations on identical data, period, costs and capital.

    Every configuration is evaluated from the same start date: the first bar on
    which *all* of their moving averages exist. A position opened by an earlier
    crossover in a faster configuration is carried into the window, as it would be
    in practice. Trades are counted if they close inside the window.
    """
    if not 1 <= len(configs) <= 8:
        raise ServiceError("compare between 1 and 8 configurations")
    specs = [_ma_spec(c) for c in configs]
    labels = [label for _, _, label in specs]
    dupes = sorted({label for label in labels if labels.count(label) > 1})
    if dupes:
        raise ServiceError("duplicate configurations: " + ", ".join(dupes))
    bars = load_bars(instrument, timeframe, start, end)
    close, ppy = bars["Close"].rename(bars.attrs["instrument"]), TIMEFRAMES[timeframe][1]
    sig_price = price_series(bars, price_source)
    runs = []
    for strategy, params, label in specs:
        try:
            run = bt.run_strategy(close, strategy, params, commission_bps=commission_bps, slippage_bps=slippage_bps,
                                  name=label, signal_price=sig_price, periods=ppy, execution=execution,
                                  open_prices=bars.get("Open"))
        except ValueError as exc:
            raise ServiceError(f"{label}: {exc}") from exc
        runs.append((label, run, _ma_lines(sig_price, strategy, params)))
    starts = [max((line.first_valid_index() or close.index[-1]) for line in lines.values()) for _, _, lines in runs]
    common = max(starts)
    window = close.pct_change().loc[common:].iloc[1:]
    if len(window) < 10:
        raise ServiceError("the common evaluation window is too short; widen the date range or shorten the periods")
    table, curves = {}, {}
    for label, run, _ in runs:
        r = run.result.returns.reindex(window.index).fillna(0.0)
        trades = run.trades[run.trades["exit_date"] > common] if not run.trades.empty else run.trades
        tstats = bt.trade_statistics(trades)
        table[label] = {**_metrics(risk.performance_summary(r, window, label, periods=ppy)),
                        "Total Return": to_jsonable((1 + r).prod() - 1),
                        "n_trades": tstats["n_trades"], "win_rate": to_jsonable(tstats["win_rate"])}
        curves[label] = initial_capital * risk.equity_curve(r)
    bh = f"Buy & hold {close.name}"
    table[bh] = {**_metrics(risk.performance_summary(window, name=bh, periods=ppy)),
                 "Total Return": to_jsonable((1 + window).prod() - 1)}
    curves[bh] = initial_capital * risk.equity_curve(window)
    out = {"instrument": close.name, "timeframe": timeframe, "price_source": price_source,
           "initial_capital": initial_capital, "costs_bps_per_unit_turnover": commission_bps + slippage_bps,
           "execution": EXECUTION_TEXT[execution], "execution_model": execution,
           "window_start": window.index[0].date().isoformat(), "window_end": window.index[-1].date().isoformat(),
           "common_window_rule": "all configurations start on the first bar where every moving average exists",
           "metrics": table,
           "ranking_by_sharpe": sorted(labels, key=lambda label: -(table[label]["Sharpe"]
                                                                    if table[label]["Sharpe"] is not None else -1e9))}
    if include_series:
        out["series"] = {k: series_points(v) for k, v in curves.items()}
    return to_jsonable(out)


# ------------------------------------------------------------------ equity & technical strategy lab
EQUITY_DATA_SOURCE = "HISTORICAL (Yahoo Finance daily snapshot)"


def equity_strategy_catalog() -> dict:
    """Rule strategies with their parameter schemas (for forms and API clients)."""
    from qtap.signals.strategies import EQUITY_STRATEGIES

    return {k: {"name": s.name, "sizing_default": s.sizing_default,
                "params": [{"name": p.name, "label": p.label, "kind": p.kind, "default": p.default, "min": p.min,
                            "max": p.max, "choices": list(p.choices), "help": p.help} for p in s.params]}
            for k, s in EQUITY_STRATEGIES.items()}


def result_payload(res, include_series=True, bars: pd.DataFrame | None = None, sig=None) -> dict:
    """JSON-safe view of a StandardResult (+ chart data when bars/signals are given)."""
    from qtap.backtest.results import compute_metrics, monthly_returns

    bench = res.benchmark_returns
    out = {
        "name": res.name, "instrument": res.instrument, "data_source": res.data_source,
        "timeframe": res.timeframe, "execution_model": res.execution,
        "execution": EXECUTION_TEXT.get(res.execution, res.execution), "costs": res.costs,
        "capital": res.capital, "notes": res.notes, "extra": res.extra,
        "window_start": res.returns.index[0].date().isoformat() if len(res.returns) else None,
        "window_end": res.returns.index[-1].date().isoformat() if len(res.returns) else None,
        "metrics": compute_metrics(res.returns, res.trades, res.periods),
        "benchmark": None if bench is None else {
            "name": res.benchmark_name, "metrics": compute_metrics(bench.fillna(0), None, res.periods)},
        "trades": res.trades.to_dict(orient="records"),
    }
    if include_series:
        out["series"] = {"equity": series_points(res.equity), "drawdown": series_points(res.drawdown)}
        if bench is not None:
            out["series"]["benchmark_equity"] = series_points(res.capital * (1 + bench.fillna(0)).cumprod())
        mr = monthly_returns(res.returns)
        out["monthly_returns"] = {"years": [int(y) for y in mr.index],
                                  "columns": [str(c) for c in mr.columns], "values": mr.to_numpy().tolist()}
    if bars is not None and sig is not None:
        out["chart"] = {
            "ohlc": {"dates": [d.isoformat() for d in bars.index],
                     **{c.lower(): bars[c].tolist() for c in ("Open", "High", "Low", "Close") if c in bars}},
            "overlays": {k: series_points(v) for k, v in sig.indicators.items()},
            "subpanels": {k: {"series": {n: series_points(s) for n, s in v["series"].items()},
                              "bars": series_points(v["bars"]) if v.get("bars") is not None else None,
                              "levels": v.get("levels", []), "range": v.get("range"), "percent": v.get("percent")}
                          for k, v in sig.subpanels.items()},
            "markers": [{"date": e["date"].isoformat(), "action": e["action"], "side": e["side"],
                         "reason": e["reason"], "price": e["price"]} for e in sig.events],
        }
    return to_jsonable(out)


def run_equity_strategy(instrument: str, key: str, params: dict | None = None, timeframe="daily", start=None,
                        end=None, sizing=None, sizing_kw=None, initial_capital=1_000_000.0, commission_bps=3.0,
                        slippage_bps=5.0, execution="signal_close", include_series=True) -> dict:
    """Backtest one rule strategy on one instrument (snapshot ticker, index or dataset)."""
    from qtap.signals.runner import run_rule_backtest

    bars = load_bars(instrument, timeframe, start, end, min_rows=30)
    try:
        res, sig = run_rule_backtest(bars, key, params, instrument=bars.attrs["instrument"], sizing=sizing,
                                     sizing_kw=sizing_kw, capital=initial_capital, commission_bps=commission_bps,
                                     slippage_bps=slippage_bps, execution=execution,
                                     periods=TIMEFRAMES[timeframe][1], timeframe=timeframe,
                                     data_source=EQUITY_DATA_SOURCE)
    except (ValueError, KeyError) as exc:
        raise ServiceError(str(exc).strip("'\"")) from exc
    return result_payload(res, include_series, bars if include_series else None, sig if include_series else None)


def run_pairs_strategy(instrument_y: str, instrument_x: str, start=None, end=None, entry_z=2.0, exit_z=0.5,
                       stop_z=4.0, z_window=60, beta_window=120, initial_capital=1_000_000.0, commission_bps=3.0,
                       slippage_bps=5.0, include_series=True) -> dict:
    """Spread (pairs) trade via the existing cointegration engine; adds a cointegration test for context."""
    from qtap.backtest.research import extract_trades
    from qtap.backtest.results import StandardResult
    from qtap.research.pairs import backtest_pair

    if instrument_y == instrument_x:
        raise ServiceError("choose two different instruments")
    if not 0 <= exit_z < entry_z < stop_z:
        raise ServiceError("z thresholds must satisfy 0 <= exit < entry < stop")
    y, x = _close(instrument_y, start, end, 250), _close(instrument_x, start, end, 250)
    close = pd.concat([y, x], axis=1, sort=True).dropna()
    res = backtest_pair(close, close.columns[0], close.columns[1], entry_z, exit_z, stop_z, z_window, beta_window,
                        commission_bps=commission_bps, slippage_bps=slippage_bps)
    trades = extract_trades(res)
    trades["pnl"] = trades["return"] * initial_capital
    std = StandardResult(f"Pairs {close.columns[0]} / {close.columns[1]}", res.returns, trades,
                         f"{close.columns[0]} vs {close.columns[1]}", EQUITY_DATA_SOURCE, capital=initial_capital,
                         costs=f"{commission_bps + slippage_bps:g} bps per unit turnover",
                         notes=["Rolling hedge ratio and z-score; dollar-neutral spread with gross exposure 1.",
                                "A pair that was cointegrated in the past may stop being so."])
    out = result_payload(std, include_series)
    out["cointegration"] = to_jsonable(st.cointegration_test(close.iloc[:, 0], close.iloc[:, 1]))
    if include_series:
        out["spread_zscore"] = series_points(res.meta["zscore"])
    return out


def index_comparison(instruments=("^NSEI", "^NSEBANK"), start=None, end=None, timeframe="daily") -> dict:
    """Side-by-side view of two or more indices: rebased prices, returns, correlation, risk.

    Only instruments that exist in the data are used; a missing one is reported,
    never replaced by another series.
    """
    available, missing, frames = [], [], {}
    for i in instruments:
        try:
            frames[i] = load_bars(i, timeframe, start, end)["Close"]
            available.append(i)
        except ServiceError as exc:
            missing.append({"instrument": i, "reason": str(exc)})
    if len(available) < 2:
        raise ServiceError("need data for at least two instruments: " + "; ".join(m["reason"] for m in missing))
    close = pd.concat(frames, axis=1, sort=True).dropna()
    rets = close.pct_change().dropna()
    ppy = TIMEFRAMES[timeframe][1]
    return to_jsonable({
        "instruments": available, "missing": missing, "timeframe": timeframe,
        "window_start": close.index[0].date().isoformat(), "window_end": close.index[-1].date().isoformat(),
        "common_bars": int(len(close)),
        "rebased": {c: series_points(close[c] / close[c].iloc[0] * 100) for c in close},
        "metrics": {c: _metrics(risk.performance_summary(rets[c], name=c, periods=ppy)) for c in rets},
        "correlation": float(rets.corr().iloc[0, 1]),
        "rolling_correlation_63": series_points(rets.iloc[:, 0].rolling(63).corr(rets.iloc[:, 1])),
        "beta_second_on_first": float(risk.beta(rets.iloc[:, 1], rets.iloc[:, 0])),
        "note": "Only dates where every instrument traded are used.",
    })


# ------------------------------------------------------------------ comparison, validation, portfolio analytics
def _equity_result(spec: dict, capital: float):
    from qtap.signals.runner import run_rule_backtest

    tf = spec.get("timeframe", "daily")
    bars = load_bars(spec["instrument"], tf, spec.get("start"), spec.get("end"), min_rows=30)
    res, _ = run_rule_backtest(bars, spec["strategy"], spec.get("params") or {}, instrument=bars.attrs["instrument"],
                               sizing=spec.get("sizing"), sizing_kw=spec.get("sizing_kw"), capital=capital,
                               commission_bps=spec.get("commission_bps", 3.0),
                               slippage_bps=spec.get("slippage_bps", 5.0),
                               execution=spec.get("execution", "signal_close"), periods=TIMEFRAMES[tf][1],
                               timeframe=tf, name=spec.get("name"), data_source=EQUITY_DATA_SOURCE)
    return res


def _options_result(spec: dict, capital: float):
    from dataclasses import fields as dc_fields

    from qtap.compare import options_to_standard
    from qtap.options import service as opt
    from qtap.options.backtest import OptionsBacktestConfig, OptionsBacktester
    from qtap.options.templates import build_config

    chain = opt.make_chain(spec["underlying"], spec.get("source", "SIMULATED"), start=spec.get("start"),
                           end=spec.get("end"))
    overrides = {k: v for k, v in (spec.get("config") or {}).items()}
    overrides["initial_capital"] = capital
    if spec.get("template"):
        cfg = build_config(spec["template"], overrides)
    else:
        allowed = {f.name for f in dc_fields(OptionsBacktestConfig)} - {"costs"}
        unknown = set(overrides) - allowed - {"strategy"}
        if unknown:
            raise ServiceError(f"unknown options settings {sorted(unknown)}")
        cfg = OptionsBacktestConfig(strategy=spec["strategy"], **{k: v for k, v in overrides.items()
                                                                   if k != "strategy"})
    res = OptionsBacktester(chain, cfg).run()
    return options_to_standard(res, spec.get("name") or f"{spec['underlying']} {res['stats']['strategy']}", capital)


def _pairs_result(spec: dict, capital: float):
    from qtap.backtest.research import extract_trades
    from qtap.backtest.results import StandardResult
    from qtap.research.pairs import backtest_pair

    y, x = _close(spec["instrument_y"], spec.get("start"), spec.get("end"), 250), \
        _close(spec["instrument_x"], spec.get("start"), spec.get("end"), 250)
    close = pd.concat([y, x], axis=1, sort=True).dropna()
    r = backtest_pair(close, close.columns[0], close.columns[1], spec.get("entry_z", 2.0), spec.get("exit_z", 0.5),
                      spec.get("stop_z", 4.0))
    tr = extract_trades(r)
    tr["pnl"] = tr["return"] * capital
    return StandardResult(spec.get("name") or f"Pairs {close.columns[0]}/{close.columns[1]}", r.returns, tr,
                          f"{close.columns[0]} vs {close.columns[1]}", EQUITY_DATA_SOURCE, capital=capital,
                          costs="8 bps per unit turnover")


def compare_strategies_payload(specs: list[dict], capital=1_000_000.0, common_window=True) -> dict:
    """Run and compare several strategies (equity rules, pairs, options) on one window and capital.

    Each spec has ``kind`` in {'equity', 'pairs', 'options'} plus that kind's settings.
    """
    from qtap.compare import compare

    if not 1 <= len(specs) <= 8:
        raise ServiceError("compare between 1 and 8 strategies")
    builders = {"equity": _equity_result, "pairs": _pairs_result, "options": _options_result}
    results = []
    for i, spec in enumerate(specs, 1):
        kind = spec.get("kind")
        if kind not in builders:
            raise ServiceError(f"strategy {i}: kind must be one of {sorted(builders)}")
        try:
            results.append(builders[kind](spec, capital))
        except (ValueError, KeyError) as exc:
            raise ServiceError(f"strategy {i}: {str(exc).strip(chr(39))}") from exc
    try:
        c = compare(results, common_window)
    except ValueError as exc:
        raise ServiceError(str(exc)) from exc
    return to_jsonable({
        "window_start": c["window"][0], "window_end": c["window"][1], "capital": c["capital"],
        "metrics": c["metrics"], "disclosures": c["disclosures"], "assumptions": c["assumptions"],
        "equity": {k: series_points(v) for k, v in c["equity"].items()},
        "drawdown": {k: series_points(v) for k, v in c["drawdown"].items()},
        "monthly": {k: {"years": [int(y) for y in m.index], "columns": [str(x) for x in m.columns],
                        "values": m.to_numpy().tolist()} for k, m in c["monthly"].items()},
        "trade_distribution": c["trade_distribution"],
    })


def validation_report(instrument: str, key: str, base_params: dict | None, param_grid: dict, timeframe="daily",
                      start=None, end=None, objective="Sharpe", fractions=(0.5, 0.25, 0.25), monte_carlo_paths=500,
                      execution="signal_close") -> dict:
    """Research-validation suite for one rule strategy and a parameter grid."""
    from qtap.research import validation as V

    bars = load_bars(instrument, timeframe, start, end, min_rows=200)
    ppy = TIMEFRAMES[timeframe][1]
    kw = {"instrument": bars.attrs["instrument"], "periods": ppy, "timeframe": timeframe, "execution": execution}
    base = dict(base_params or {})
    try:
        split = V.three_way_split(bars, key, base, param_grid, fractions, objective, **kw)
        chosen = {**base, **split["chosen_params"]}
        from qtap.signals.runner import run_rule_backtest
        res, _ = run_rule_backtest(bars, key, chosen, **kw)
        stability = V.parameter_stability(bars, key, base, param_grid, objective, **kw)
        costs = V.cost_sensitivity(bars, key, chosen, **kw)
        slip = V.slippage_sensitivity(bars, key, chosen, **kw)
        wf = V.walk_forward_rules(bars, key, base, param_grid, train_bars=min(504, len(bars) // 2),
                                  test_bars=max(21, min(126, len(bars) // 8)), objective=objective, **kw)
        regimes = V.regime_analysis(res.returns, bars["Close"], ppy)
        closed = res.trades[res.trades["exit_reason"] != "open"]["return"] if len(res.trades) else pd.Series(dtype=float)
        boot = V.bootstrap_trades(closed) if len(closed) >= 5 else None
        mc = V.monte_carlo_returns(res.returns, n_paths=monte_carlo_paths, periods=ppy)
    except (ValueError, KeyError) as exc:
        raise ServiceError(str(exc).strip("'\"")) from exc
    return to_jsonable({
        "instrument": bars.attrs["instrument"], "strategy": key, "objective": objective, "timeframe": timeframe,
        "split": split, "stability": {**stability, "table": stability["table"].to_dict(orient="records")},
        "cost_sensitivity": costs.to_dict(), "slippage_sensitivity": slip.to_dict(),
        "walk_forward": {"metrics": wf["metrics"], "folds": wf["folds"], "equity": series_points(
            (1 + wf["returns"]).cumprod())},
        "regimes": regimes.to_dict(orient="index"), "bootstrap_trades": boot, "monte_carlo": mc,
        "warning": "Optimised historical performance is not a reliable prediction of future results.",
    })


BUY_AND_HOLD = "buy_hold"


def _strategy_returns(instrument, key, params, timeframe, start, end, initial_capital, commission_bps,
                      slippage_bps, execution):
    """(bars, returns, name, metrics, periods per year) of one strategy, as resampled by the Monte Carlo lab.

    The returns come from the regular backtest pipeline on real snapshot data (or the instrument's own
    close-to-close returns for ``key="buy_hold"``); leading flat warm-up bars are dropped and the
    metrics describe exactly the returns that are resampled.
    """
    from qtap.backtest.results import compute_metrics
    from qtap.signals.runner import run_rule_backtest

    bars = load_bars(instrument, timeframe, start, end, min_rows=30)
    ppy = TIMEFRAMES[timeframe][1]
    try:
        if key == BUY_AND_HOLD:
            rets, name, trades = bars["Close"].pct_change().dropna(), f"Buy & hold {bars.attrs['instrument']}", None
        else:
            res, _ = run_rule_backtest(bars, key, params, instrument=bars.attrs["instrument"],
                                       capital=initial_capital, commission_bps=commission_bps,
                                       slippage_bps=slippage_bps, execution=execution, periods=ppy,
                                       timeframe=timeframe, data_source=EQUITY_DATA_SOURCE)
            rets, name, trades = res.returns.dropna(), res.name, res.trades
        active = np.flatnonzero(rets.to_numpy() != 0)
        if not len(active):
            raise ValueError("the strategy never held a position in this period, so there are no returns to "
                             "resample - choose another strategy, parameters or a longer period")
        rets = rets.iloc[active[0]:]
        metrics = compute_metrics(rets, trades, ppy)
    except (ValueError, KeyError) as exc:
        raise ServiceError(str(exc).strip("'\"")) from exc
    return bars, rets, name, metrics, ppy


def monte_carlo_lab(instrument: str, key: str, params: dict | None = None, timeframe="daily", start=None, end=None,
                    method="block_bootstrap", n_paths=1000, horizon_bars: int | None = None, block=20, seed=0,
                    initial_capital=1_000_000.0, commission_bps=3.0, slippage_bps=5.0, execution="signal_close",
                    n_samples=40) -> dict:
    """Monte Carlo Simulation Lab: resample one strategy's historical returns into many equity paths.

    The returns come from the regular backtest pipeline on real snapshot data (or the
    instrument's own close-to-close returns for ``key="buy_hold"``). Leading flat bars
    before the strategy's first non-zero return (indicator warm-up) are dropped.
    """
    from qtap.research import montecarlo as mc

    bars, rets, name, metrics, ppy = _strategy_returns(instrument, key, params, timeframe, start, end,
                                                       initial_capital, commission_bps, slippage_bps, execution)
    try:
        horizon = int(horizon_bars or len(rets))
        sim = mc.simulate(rets, method, n_paths, horizon, block, seed, ppy, initial_capital, n_samples)
    except (ValueError, KeyError) as exc:
        raise ServiceError(str(exc).strip("'\"")) from exc
    return to_jsonable({
        "instrument": bars.attrs["instrument"], "strategy": key, "strategy_name": name, "timeframe": timeframe,
        "periods_per_year": ppy, "data_source": EQUITY_DATA_SOURCE,
        "execution": None if key == BUY_AND_HOLD else EXECUTION_TEXT.get(execution),
        "history": {"start": rets.index[0].date().isoformat(), "end": rets.index[-1].date().isoformat(),
                    "returns": int(len(rets)), "metrics": metrics},
        "config": {"method": method, "method_name": mc.METHODS[method], "n_paths": sim.n_paths,
                   "horizon_bars": sim.horizon, "horizon_years": sim.horizon / ppy, "block": sim.block,
                   "seed": sim.seed, "initial_capital": sim.initial_capital},
        "kpis": sim.kpis,
        "fan": {"step": list(range(sim.horizon + 1)),
                "percentiles": {f"p{p}": v for p, v in sim.percentiles.items()},
                "samples": sim.sample_paths, "sample_ranks": sim.sample_ranks},
        "distributions": {"terminal_wealth": sim.terminal * sim.initial_capital, "cagr": sim.cagr,
                          "max_drawdown": sim.max_drawdown},
        "summary": sim.distribution_percentiles().to_dict(),
        "notes": sim.notes,
        "measure": "real-world resampling of historical strategy returns - not a forecast",
        "disclaimer": mc.DISCLAIMER,
    })


def monte_carlo_fixed_endpoint(instrument: str, key: str, params: dict | None = None, timeframe="daily",
                               start=None, end=None, n_paths=1000, seed=0, initial_capital=1_000_000.0,
                               thresholds=(0.05, 0.10, 0.15, 0.20), commission_bps=3.0, slippage_bps=5.0,
                               execution="signal_close", n_samples=40) -> dict:
    """Fixed-endpoint shuffle analysis: every ordering of the complete history of one strategy's returns.

    Same returns as :func:`monte_carlo_lab`; the horizon is the history length, so every path ends at the
    same wealth and only path risk (drawdowns, time under water) is analysed.
    """
    from qtap.research import montecarlo as mc

    bars, rets, name, metrics, ppy = _strategy_returns(instrument, key, params, timeframe, start, end,
                                                       initial_capital, commission_bps, slippage_bps, execution)
    try:
        res = mc.fixed_endpoint_analysis(rets, n_paths, seed, ppy, initial_capital, thresholds, n_samples)
    except (ValueError, KeyError) as exc:
        raise ServiceError(str(exc).strip("'\"")) from exc

    def event(e):
        return {"label": e.label, "definition": e.definition, "count": e.count, "n": e.n,
                "probability": e.probability, "standard_error": e.standard_error, "ci_low": e.ci_low,
                "ci_high": e.ci_high}

    pct = lambda x: {f"p{p}": float(np.percentile(x, p)) for p in mc.PERCENTILES}  # noqa: E731
    return to_jsonable({
        "instrument": bars.attrs["instrument"], "strategy": key, "strategy_name": name, "timeframe": timeframe,
        "periods_per_year": ppy, "data_source": EQUITY_DATA_SOURCE,
        "history": {"start": rets.index[0].date().isoformat(), "end": rets.index[-1].date().isoformat(),
                    "returns": int(len(rets)), "metrics": metrics},
        "config": {"mode": "fixed_endpoint", "n_paths": res.n_paths, "horizon_bars": res.horizon, "seed": res.seed,
                   "initial_capital": res.initial_capital, "thresholds": list(res.thresholds)},
        "terminal": {"wealth": res.terminal_wealth, "multiple": res.terminal_multiple,
                     "max_rel_deviation": res.terminal_max_rel_deviation},
        "historical": res.historical, "historical_mdd_share_as_deep": res.historical_mdd_share_as_deep,
        "events": {"drawdown": [event(e) for e in res.drawdown_events], "below_start": event(res.below_start)},
        "distributions": {"max_drawdown": res.max_drawdown, "longest_underwater": res.longest_underwater,
                          "underwater_fraction": res.underwater_fraction, "min_wealth": res.min_wealth},
        "summary": {"max_drawdown": pct(res.max_drawdown), "longest_underwater": pct(res.longest_underwater),
                    "underwater_fraction": pct(res.underwater_fraction)},
        "fan": {"step": list(range(res.horizon + 1)), "percentiles": {f"p{p}": v for p, v in res.percentiles.items()},
                "samples": res.sample_paths, "sample_max_drawdown": res.sample_max_drawdown},
        "notes": res.notes, "disclaimer": mc.DISCLAIMER,
        "measure": "conditional path-ordering analysis of one history - not a forecast of future wealth",
    })


def portfolio_analytics(instruments: list[str], method="risk_parity", lookback=252, rebalance="monthly",
                        vol_target: float | None = None, kelly_fraction: float | None = None, start=None, end=None,
                        commission_bps=3.0, slippage_bps=5.0) -> dict:
    from qtap.portfolio import analytics as PA
    from qtap.portfolio.optimizers import ALLOCATORS, backtest_allocation, ledoit_wolf_cov, risk_contributions

    if len(set(instruments)) < 2:
        raise ServiceError("a portfolio needs at least 2 distinct instruments")
    if method not in ALLOCATORS:
        raise ServiceError(f"method must be one of {sorted(ALLOCATORS)}")
    if rebalance not in PA.REBALANCE:
        raise ServiceError(f"rebalance must be one of {sorted(PA.REBALANCE)}")
    close = pd.concat([_close(i, start, end) for i in dict.fromkeys(instruments)], axis=1, sort=True).dropna()
    if len(close) < lookback + 60:
        raise ServiceError(f"need at least {lookback + 60} common rows, got {len(close)}")
    cost_kw = {"commission_bps": commission_bps, "slippage_bps": slippage_bps}
    base = backtest_allocation(close, method, lookback, PA.REBALANCE[rebalance], **cost_kw)
    series = {method: base.returns}
    if vol_target:
        series[f"{method} + {vol_target:.0%} vol target"] = PA.vol_target_overlay(base.returns, vol_target)
    if kelly_fraction:
        kres, _ = PA.kelly_backtest(close, kelly_fraction, lookback, rebalance, **cost_kw)
        series[kres.name] = kres.returns
    start_common = max(s.dropna().index[0] for s in series.values())
    series = {k: v.loc[start_common:] for k, v in series.items()}
    latest_w = base.weights.iloc[-1]
    window = close.pct_change().iloc[-lookback:].dropna()
    cov = ledoit_wolf_cov(window)
    rc = pd.Series(risk_contributions(latest_w.reindex(cov.index).fillna(0).values, cov.values), cov.index)
    rebal = PA.rebalance_comparison(close, method, lookback, **cost_kw)
    return to_jsonable({
        "instruments": list(close.columns), "method": method, "rebalance": rebalance, "lookback": lookback,
        "window_start": close.index[0], "window_end": close.index[-1],
        "metrics": {k: _metrics(risk.performance_summary(v, name=k)) for k, v in series.items()},
        "equity": {k: series_points((1 + v).cumprod()) for k, v in series.items()},
        "latest_weights": latest_w, "risk_contributions": rc,
        "concentration": PA.concentration(latest_w), "sector_exposure": PA.sector_exposure(latest_w, SECTORS),
        "gross_exposure": float(latest_w.abs().sum()), "net_exposure": float(latest_w.sum()),
        "drawdown_episodes": PA.drawdown_episodes(base.returns).to_dict(orient="records"),
        "rebalance_comparison": {k: _metrics(risk.performance_summary(v.returns, name=k)) for k, v in rebal.items()},
        "correlation": window.corr(),
        "note": "Weights use trailing windows only. Kelly sizing is highly sensitive to estimated returns and is "
                "shown as a capped fraction. No figure is an exchange or broker margin requirement.",
    })


# ------------------------------------------------------------------ datasets
def register_dataset(content: bytes, filename: str, name: str | None = None) -> dict:
    from qtap.db import DatasetRecord, session_scope
    from qtap.settings import get_settings

    settings = get_settings()
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise ServiceError(f"file larger than {settings.max_upload_mb} MB")
    frame, report = parse_ohlcv_csv(content)

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    with session_scope() as s:
        rec = DatasetRecord(
            name=(name or Path(filename).stem)[:120], original_filename=Path(filename).name[:255], path="",
            rows=report["rows"], start_date=report["start_date"], end_date=report["end_date"],
            columns=report["columns"], validation_report=report,
        )
        s.add(rec)
        s.flush()
        # server-chosen file name: the user-supplied name never touches the filesystem
        path = upload_dir / f"{rec.id}.csv"
        frame.to_csv(path, index_label="Date")
        rec.path = path.as_posix()
        return _dataset_dict(rec)


def _dataset_dict(rec) -> dict:
    return {"id": rec.id, "instrument": f"{DATASET_PREFIX}{rec.id}", "name": rec.name,
            "original_filename": rec.original_filename, "rows": rec.rows,
            "start_date": rec.start_date, "end_date": rec.end_date, "columns": rec.columns,
            "validation_report": rec.validation_report,
            "created_at": rec.created_at.isoformat() if rec.created_at else None}


def list_datasets() -> list[dict]:
    from qtap.db import DatasetRecord, session_scope

    with session_scope() as s:
        return [_dataset_dict(r) for r in s.query(DatasetRecord).order_by(DatasetRecord.created_at.desc())]


def _load_dataset_frame(dataset_id: str) -> pd.DataFrame:
    from qtap.db import DatasetRecord, session_scope

    with session_scope() as s:
        rec = s.get(DatasetRecord, dataset_id)
        if rec is None:
            raise ServiceError(f"no dataset with id {dataset_id!r}")
        path = rec.path
    return pd.read_csv(path, index_col=0, parse_dates=True).sort_index()


# ------------------------------------------------------------------ company fundamentals (DalalOS, private)
FUNDAMENTALS_HISTORY_LIMITS = (4, 8, 12, 20)
SHAREHOLDING_HISTORY = 13  # quarters: enough for a three-year comparison


def fundamentals_access() -> dict:
    """Whether DalalOS data may be loaded here. Never contains the key.

    ``status`` is ``ready``, ``blocked`` (public deployment / hosted key: data stays private) or
    ``not_configured``.
    """
    from qtap.settings import get_settings

    s = get_settings()
    if s.dalalos_public_access_blocked:
        return {"status": "blocked", "message": (
            "Fundamental Analysis is private and local only. DalalOS data is not shown on public deployments "
            "until its usage permissions are confirmed.")}
    if s.dalalos_config_error:
        return {"status": "not_configured", "message": s.dalalos_config_error}
    return {"status": "ready", "message": "DalalOS is configured."}


FUNDAMENTALS_SEARCH_LIMITS = (10, 20, 50)
RECENT_FILING_MONTHS = 12   # a latest financial period older than this (vs the data's as-of date) is "no recent filing"


def search_fundamental_companies(query: str, limit: int = 10):
    """Search the full DalalOS company universe (name, NSE symbol, BSE code or ISIN). One GET, cached.

    Independent of the backtesting universe (``UNIVERSE`` / ``snapshot_tickers``). Returns a ``CompanySearch``.
    """
    from qtap.fundamentals import exceptions as FE

    access = fundamentals_access()
    if access["status"] != "ready":
        raise ServiceError(access["message"])
    raw = (query or "").strip()
    if raw.startswith("^") or raw.lower().startswith(DATASET_PREFIX):
        raise ServiceError("Search NSE- or BSE-listed companies by name, symbol, BSE code or ISIN; indices and "
                           "uploaded datasets have no fundamentals.")
    if limit not in FUNDAMENTALS_SEARCH_LIMITS:
        raise ServiceError(f"results per search must be one of {FUNDAMENTALS_SEARCH_LIMITS}")
    try:
        client = make_fundamentals_client()
        with client:
            return client.search_companies(raw, limit)
    except FE.DalalOSError as exc:
        raise ServiceError(str(exc)) from None


def _months_between(earlier: date, later: date) -> int:
    return (later.year - earlier.year) * 12 + later.month - earlier.month


def fundamentals_coverage(result: dict) -> list[dict]:
    """What is available for a loaded company: [{"item", "status", "detail"}], status in available | unavailable |
    warning | not_loaded. Derived only from the responses already loaded (no request)."""
    out = []
    profile, fin, hold = result.get("profile"), result.get("financials"), result.get("holdings")
    errors = result.get("errors") or {}
    found = profile is not None or result.get("company") is not None
    out.append({"item": "Company found", "status": "available" if found else "unavailable",
                "detail": (profile.name if profile and profile.name else None) or errors.get("profile", "not found")})
    periods = [p.period_end for p in fin.periods if p.period_end] if fin is not None else []
    if fin is None:
        out.append({"item": "Financials", "status": "unavailable", "detail": errors.get("financials", "not loaded")})
    elif not periods:
        out.append({"item": "Financials", "status": "unavailable", "detail": "no filed financial statements returned"})
    else:
        out.append({"item": "Financials", "status": "available",
                    "detail": f"{len(periods)} periods, latest {max(periods).isoformat()}"})
        try:
            ref = date.fromisoformat(str(fin.meta.as_of)[:10]) if fin.meta.as_of else date.today()
        except ValueError:
            ref = date.today()
        gap = _months_between(max(periods), ref)
        out.append({"item": "Recent filing", "status": "warning" if gap > RECENT_FILING_MONTHS else "available",
                    "detail": (f"No recent filing: latest period ends {max(periods).isoformat()}, {gap} months before "
                               f"{ref.isoformat()}") if gap > RECENT_FILING_MONTHS else
                    f"latest period ends {max(periods).isoformat()}"})
    quarters = [p.period_end for p in hold.periods if p.period_end] if hold is not None else []
    if not quarters:
        out.append({"item": "Shareholding", "status": "unavailable",
                    "detail": errors.get("holdings", "no shareholding pattern returned")})
    else:
        out.append({"item": "Shareholding", "status": "available", "detail": f"latest quarter {max(quarters)}"})
    if "corporate_actions" not in result and not (result.get("events_errors") or {}).get("corporate_actions"):
        out.append({"item": "Corporate actions", "status": "not_loaded", "detail": "load them in the Corporate actions "
                                                                                    "tab"})
    elif result.get("corporate_actions") is None:
        out.append({"item": "Corporate actions", "status": "unavailable",
                    "detail": (result.get("events_errors") or {}).get("corporate_actions", "not returned")})
    elif not result["corporate_actions"].actions:
        out.append({"item": "Corporate actions", "status": "unavailable", "detail": "none reported in the window"})
    else:
        out.append({"item": "Corporate actions", "status": "available",
                    "detail": f"{len(result['corporate_actions'].actions)} actions"})
    return out


def make_fundamentals_client():
    """The DalalOS client built from settings (with its response cache). Tests replace this."""
    from qtap.fundamentals.client import DalalOSClient

    return DalalOSClient.from_settings()


def load_fundamentals(symbol: str, period_type: str = "quarterly", statement_type: str = "auto",
                      limit: int = 8, company_class: str | None = None) -> dict:
    """Profile, financial statements and shareholding for one NSE equity, plus the Phase 2 analysis.

    Three GET requests at most (each answered from the cache when possible). Sections that fail
    are reported in ``errors``; after an authentication, credit or permission error no further
    request is sent. Returns the fundamentals models (for the dashboard), not JSON.
    """
    from qtap.fundamentals import exceptions as FE
    from qtap.fundamentals.analytics import analyze
    from qtap.fundamentals.client import PERIOD_TYPES, STATEMENT_TYPES, normalise_symbol

    access = fundamentals_access()
    if access["status"] != "ready":
        raise ServiceError(access["message"])
    raw = (symbol or "").strip()
    if raw.startswith("^") or raw.lower().startswith(DATASET_PREFIX):
        raise ServiceError("Fundamentals are available for NSE equities only, not indices or uploaded datasets.")
    if period_type not in PERIOD_TYPES or statement_type not in STATEMENT_TYPES:
        raise ServiceError("unsupported period or statement type")
    if limit not in FUNDAMENTALS_HISTORY_LIMITS:
        raise ServiceError(f"history limit must be one of {FUNDAMENTALS_HISTORY_LIMITS}")
    try:
        sym = normalise_symbol(raw)
    except FE.DalalOSError as exc:
        raise ServiceError(str(exc)) from None

    out = {"symbol": sym, "period_type": period_type, "statement_type": statement_type, "limit": limit,
           "profile": None, "financials": None, "holdings": None, "analysis": None, "errors": {}}
    fatal = (FE.AuthenticationError, FE.QuotaExceededError, FE.PermissionDeniedError, FE.DalalOSNotConfiguredError)
    try:
        client = make_fundamentals_client()
    except FE.DalalOSError as exc:
        raise ServiceError(str(exc)) from None
    with client:
        calls = (("profile", lambda: client.profile(sym)),
                 ("financials", lambda: client.financials(sym, period_type, statement_type, limit=limit)),
                 ("holdings", lambda: client.shareholding(sym, limit=max(limit, SHAREHOLDING_HISTORY))))
        for key, call in calls:
            try:
                out[key] = call()
            except fatal as exc:
                out["errors"][key] = str(exc)
                break  # the other requests would fail the same way
            except FE.DalalOSError as exc:
                out["errors"][key] = str(exc)
    fin = out["financials"]
    by_type = {period_type: fin} if fin is not None else {}
    out["analysis"] = analyze(quarterly=by_type.get("quarterly"), annual=by_type.get("annual"),
                              half_yearly=by_type.get("half_yearly"), profile=out["profile"],
                              holdings=out["holdings"], company_class=company_class)
    return out


CORPORATE_ACTION_YEARS = (1, 3, 5, 10)
PEER_LIMITS = (5, 8, 10, 15)


def _fundamentals_symbol(symbol: str) -> str:
    from qtap.fundamentals import exceptions as FE
    from qtap.fundamentals.client import normalise_symbol

    access = fundamentals_access()
    if access["status"] != "ready":
        raise ServiceError(access["message"])
    raw = (symbol or "").strip()
    if raw.startswith("^") or raw.lower().startswith(DATASET_PREFIX):
        raise ServiceError("Fundamentals are available for NSE equities only, not indices or uploaded datasets.")
    try:
        return normalise_symbol(raw)
    except FE.DalalOSError as exc:
        raise ServiceError(str(exc)) from None


def _fetch_sections(calls) -> tuple[dict, dict]:
    """Run (key, call) pairs; stop after an authentication, credit or permission error."""
    from qtap.fundamentals import exceptions as FE

    fatal = (FE.AuthenticationError, FE.QuotaExceededError, FE.PermissionDeniedError, FE.DalalOSNotConfiguredError)
    out, errors = {}, {}
    for key, call in calls:
        try:
            out[key] = call()
        except fatal as exc:
            errors[key] = str(exc)
            break
        except FE.DalalOSError as exc:
            errors[key] = str(exc)
    return out, errors


def load_corporate_events(symbol: str, years: int = 5) -> dict:
    """Corporate actions and dividend history (two GET requests, cached). Returns models, not JSON."""
    from qtap.fundamentals import exceptions as FE

    sym = _fundamentals_symbol(symbol)
    if years not in CORPORATE_ACTION_YEARS:
        raise ServiceError(f"years must be one of {CORPORATE_ACTION_YEARS}")
    try:
        client = make_fundamentals_client()
    except FE.DalalOSError as exc:
        raise ServiceError(str(exc)) from None
    with client:
        out, errors = _fetch_sections((("corporate_actions", lambda: client.corporate_actions(sym, years=years)),
                                       ("dividends", lambda: client.dividends(sym, years=years))))
    return {"symbol": sym, "years": years, "corporate_actions": out.get("corporate_actions"),
            "dividends": out.get("dividends"), "errors": errors}


def load_peers(symbol: str, limit: int = 8) -> dict:
    """Peer comparison (one GET request to /peers, cached). /relevant-peers is not used."""
    from qtap.fundamentals import exceptions as FE

    sym = _fundamentals_symbol(symbol)
    if limit not in PEER_LIMITS:
        raise ServiceError(f"peer limit must be one of {PEER_LIMITS}")
    try:
        client = make_fundamentals_client()
    except FE.DalalOSError as exc:
        raise ServiceError(str(exc)) from None
    with client:
        out, errors = _fetch_sections((("peers", lambda: client.peers(sym, limit=limit)),))
    return {"symbol": sym, "limit": limit, "peers": out.get("peers"), "errors": errors}


def fundamental_research_report(result: dict, client=None) -> dict:
    """Groq/OpenAI research note over the already-loaded fundamentals (no DalalOS request)."""
    from qtap.ai.llm import LLMError
    from qtap.fundamentals.research import build_digest, generate_report

    if fundamentals_access()["status"] != "ready":
        raise ServiceError(fundamentals_access()["message"])
    digest = build_digest(result)
    try:
        report = generate_report(digest, client=client)
    except LLMError as exc:
        raise ServiceError(str(exc)) from None
    report["digest"] = digest
    return report
