"""Strategy research on top of the vectorised engine.

Adds the pieces a single-asset strategy study needs: position sizing, a
trade log, side-by-side comparison against buy & hold, and a simple
train/test split. Everything is routed through ``run_backtest``, so the
1-bar execution lag (no look-ahead) and turnover-based costs always apply.

Survivorship bias: a study on one ticker that exists *today* says nothing
about the tickers that were delisted. Results describe this history only.
"""

import inspect
import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qtap.analytics.risk import performance_summary
from qtap.backtest.engine import BacktestResult, run_backtest
from qtap.backtest.strategies import STRATEGIES
from qtap.config import COMMISSION_BPS, SLIPPAGE_BPS, TRADING_DAYS

SIZING_METHODS = ("full", "fixed_fraction", "vol_target")


def strategy_params(strategy: str) -> dict:
    """Default keyword parameters of a registered strategy."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {sorted(STRATEGIES)}")
    sig = inspect.signature(STRATEGIES[strategy])
    return {k: p.default for k, p in sig.parameters.items() if k != "close"}


def _check_params(strategy: str, params: dict):
    allowed = strategy_params(strategy)
    unknown = set(params) - set(allowed)
    if unknown:
        raise ValueError(f"{strategy} does not accept {sorted(unknown)}; allowed: {sorted(allowed)}")


def size_positions(signal: pd.Series, close: pd.Series, method="full", fraction=1.0,
                   target_vol=0.15, vol_window=21, max_leverage=1.0) -> pd.Series:
    """Scale a raw signal in [-1, 1] into a target weight.

    * ``full``: weight = signal.
    * ``fixed_fraction``: weight = signal x ``fraction`` (rest stays in cash).
    * ``vol_target``: weight = signal x target_vol / realised vol, capped at
      ``max_leverage``. Realised vol uses returns up to and including bar t,
      which is known at the close of t; the engine executes at t+1.
    """
    if method == "full":
        w = signal.copy()
    elif method == "fixed_fraction":
        if not 0 < fraction <= 1:
            raise ValueError("fraction must be in (0, 1]")
        w = signal * fraction
    elif method == "vol_target":
        realised = close.pct_change().rolling(vol_window, min_periods=vol_window).std() * np.sqrt(TRADING_DAYS)
        scale = (target_vol / realised).clip(upper=max_leverage)
        w = signal * scale.fillna(0.0)
    else:
        raise ValueError(f"sizing method must be one of {SIZING_METHODS}")
    return w.clip(-max_leverage, max_leverage).fillna(0.0)


def extract_trades(result: BacktestResult) -> pd.DataFrame:
    """Trade log from the *held* (post-lag) position of a single-asset backtest.

    A trade is a run of consecutive days with a non-zero position of the same
    sign. Its return compounds the strategy's net daily returns over the run,
    so costs and position sizing are included.
    """
    held = result.weights.iloc[:, 0]
    side = np.sign(held.round(10))
    run_id = (side != side.shift()).cumsum()
    rows = []
    for _, block in side.groupby(run_id):
        if block.iloc[0] == 0:
            continue
        dates = block.index
        rets = result.returns.loc[dates]
        rows.append({
            "entry_date": dates[0], "exit_date": dates[-1],
            "side": "LONG" if block.iloc[0] > 0 else "SHORT",
            "bars_held": len(dates),
            "avg_exposure": float(held.loc[dates].abs().mean()),
            "return": float((1 + rets).prod() - 1),
        })
    cols = ["entry_date", "exit_date", "side", "bars_held", "avg_exposure", "return"]
    return pd.DataFrame(rows, columns=cols)


def trade_statistics(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"n_trades": 0, "win_rate": np.nan, "avg_win": np.nan, "avg_loss": np.nan,
                "profit_factor": np.nan, "avg_bars_held": np.nan}
    wins, losses = trades.loc[trades["return"] > 0, "return"], trades.loc[trades["return"] <= 0, "return"]
    gross_loss = -losses.sum()
    return {
        "n_trades": int(len(trades)),
        "win_rate": float(len(wins) / len(trades)),
        "avg_win": float(wins.mean()) if len(wins) else np.nan,
        "avg_loss": float(losses.mean()) if len(losses) else np.nan,
        "profit_factor": float(wins.sum() / gross_loss) if gross_loss > 0 else np.nan,
        "avg_bars_held": float(trades["bars_held"].mean()),
    }


@dataclass
class StrategyRun:
    strategy: str
    params: dict
    sizing: dict
    result: BacktestResult
    trades: pd.DataFrame
    benchmark_returns: pd.Series
    periods: int = TRADING_DAYS
    signal: pd.Series | None = None

    def summary(self) -> pd.Series:
        s = self.result.summary(self.benchmark_returns, self.periods)
        s["Total Return"] = float((1 + self.result.returns).prod() - 1)
        for k, v in trade_statistics(self.trades).items():
            s[k] = v
        return s


def run_strategy(close: pd.Series, strategy: str, params: dict | None = None, sizing: str = "full",
                 sizing_kw: dict | None = None, commission_bps=COMMISSION_BPS,
                 slippage_bps=SLIPPAGE_BPS, cash_rate=0.0, name=None, signal_price: pd.Series | None = None,
                 periods: int = TRADING_DAYS, execution: str = "signal_close",
                 open_prices: pd.Series | None = None) -> StrategyRun:
    """Backtest one registered strategy on one close-price series.

    ``signal_price`` (aligned to ``close``) is the series the strategy reads, e.g.
    a typical price (H+L+C)/3. Trades are always valued on ``close``. Bar t's
    signal price is known at the close of bar t, and execution happens at t+1.
    ``periods`` is bars per year for annualisation. ``execution`` is
    'signal_close' (default) or 'next_open' (needs ``open_prices``).
    """
    params = dict(params or {})
    _check_params(strategy, params)
    close = close.dropna()
    ticker = close.name or "asset"
    source = close if signal_price is None else signal_price.reindex(close.index)
    signal = STRATEGIES[strategy](source, **params)
    weights = size_positions(signal, close, sizing, **(sizing_kw or {})).to_frame(ticker)
    result = run_backtest(weights, close.to_frame(ticker), commission_bps=commission_bps,
                          slippage_bps=slippage_bps, cash_rate=cash_rate,
                          name=name or strategy, execution=execution,
                          open_prices=None if open_prices is None else
                          open_prices.reindex(close.index).to_frame(ticker))
    bench = close.pct_change().loc[result.returns.index]
    return StrategyRun(strategy, params, {"method": sizing, **(sizing_kw or {})}, result,
                       extract_trades(result), bench, periods, signal)


def compare_strategies(close: pd.Series, specs: list[dict], **kw) -> pd.DataFrame:
    """Summary table for several strategy specs plus buy & hold, on a common window.

    Each spec is ``{"strategy": name, "params": {...}, "sizing": ...}``.
    The comparison window starts when the *latest* strategy goes live, so
    long warm-up strategies are not compared over a different period.
    """
    runs = [run_strategy(close, s["strategy"], s.get("params"), s.get("sizing", "full"),
                         s.get("sizing_kw"), name=s.get("name"), **kw) for s in specs]
    start = max(r.result.returns.index[0] for r in runs)
    bench = close.pct_change().loc[start:].dropna()
    cols = {}
    for r in runs:
        rets = r.result.returns.loc[start:]
        stats = performance_summary(rets, bench, r.result.name)
        stats["Ann. Turnover"] = r.result.turnover.loc[start:].mean() * TRADING_DAYS
        trades = r.trades[r.trades["entry_date"] >= start]
        stats["n_trades"] = trade_statistics(trades)["n_trades"]
        stats["win_rate"] = trade_statistics(trades)["win_rate"]
        cols[r.result.name] = stats
    cols["buy_and_hold"] = performance_summary(bench, bench, "buy_and_hold")
    return pd.DataFrame(cols)


def train_test_validation(close: pd.Series, strategy: str, param_grid: dict, train_fraction=0.7,
                          objective="Sharpe", sizing="full", **kw) -> dict:
    """Choose parameters on the training window only, then report the test window.

    Signals are computed on the full history so indicator warm-up is
    continuous, but each candidate is *scored* only on training-window
    returns. The test-window score of the chosen parameters is the
    out-of-sample estimate; ``test_rank`` shows where they rank among all
    candidates on the test window (rank 1 = would have been best).
    """
    if not 0.3 <= train_fraction <= 0.9:
        raise ValueError("train_fraction must be between 0.3 and 0.9")
    grid = [dict(zip(param_grid, combo)) for combo in itertools.product(*param_grid.values())]
    if not grid or len(grid) > 200:
        raise ValueError("param_grid must define between 1 and 200 combinations")
    for p in grid:
        _check_params(strategy, p)

    close = close.dropna()
    split = close.index[int(len(close) * train_fraction)]
    rows = []
    for p in grid:
        rets = run_strategy(close, strategy, p, sizing, **kw).result.returns
        train, test = rets.loc[:split - pd.Timedelta(days=1)], rets.loc[split:]
        if len(train) < 60 or len(test) < 20:
            continue
        rows.append({"params": p,
                     "train": performance_summary(train)[objective],
                     "test": performance_summary(test)[objective],
                     "train_returns": train, "test_returns": test})
    if not rows:
        raise ValueError("not enough history for the chosen split and parameters")

    table = pd.DataFrame(rows)
    table["train"] = table["train"].astype(float)
    best = table["train"].fillna(-np.inf).idxmax()
    test_rank = int(table["test"].rank(ascending=False, method="min")[best])
    chosen = table.loc[best]
    bench = close.pct_change()
    return {
        "strategy": strategy, "objective": objective, "split_date": split.date().isoformat(),
        "n_candidates": int(len(table)), "chosen_params": chosen["params"],
        "train_score": float(chosen["train"]), "test_score": float(chosen["test"]),
        "best_possible_test_score": float(table["test"].max()), "test_rank": test_rank,
        "train_summary": performance_summary(chosen["train_returns"], bench, "train"),
        "test_summary": performance_summary(chosen["test_returns"], bench, "test"),
        "buy_and_hold_test": performance_summary(bench.loc[split:].dropna(), name="buy_and_hold"),
        "candidates": table[["params", "train", "test"]],
        "test_returns": chosen["test_returns"],
    }
