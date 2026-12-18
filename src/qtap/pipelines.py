"""End-to-end research pipelines. Each writes reports/<name>.md + figures."""

import itertools

import numpy as np
import pandas as pd

from qtap.analytics.risk import performance_summary, to_returns
from qtap.analytics.trend import analyze_trend
from qtap.backtest.engine import run_backtest, rebalance_dates, signal_to_weights
from qtap.backtest.strategies import ma_crossover, time_series_momentum
from qtap.backtest.walkforward import walk_forward
from qtap.config import UNIVERSE, BENCHMARK, RISK_FREE_RATE, FIGURES_DIR, LIVE_DIR
from qtap.data.loader import load_panel, load_ohlcv, download_stock_data
from qtap.indicators.technical import add_all_indicators
from qtap.reporting import charts
from qtap.reporting.markdown import Report


def _universe():
    close = load_panel("close")
    volume = load_panel("volume")
    tickers = [t for t in UNIVERSE if t in close.columns]
    bench = close[BENCHMARK].dropna()
    # trade only on days the index traded; forward-fill isolated gaps (holidays/halts)
    close = close.loc[bench.index, tickers].ffill(limit=3)
    volume = volume.loc[bench.index, tickers]
    return close, volume, bench


# --------------------------------------------------------------------- analyze
def run_analyze(ticker="RELIANCE.NS", live=False, period="2y"):
    if live:
        data = download_stock_data(ticker, period)
        if data is None:
            raise SystemExit(f"Could not download {ticker}")
    else:
        data = load_ohlcv(ticker).iloc[-504:]

    data = add_all_indicators(data)
    trend = analyze_trend(data)
    rets = data["Close"].pct_change().dropna()
    stats = performance_summary(rets, name=ticker)

    print("=" * 60)
    print("QUANT TRADING & MARKET ANALYTICS PLATFORM")
    print("=" * 60)
    print(f"Stock: {ticker}   (as of {data.index[-1].date()})")
    for k, v in trend.items():
        print(f"{k:>18}: {v}")
    for k in ["CAGR", "Volatility", "Sharpe", "Sortino", "Max Drawdown", "VaR 95% (1d)", "CVaR 95% (1d)"]:
        v = stats[k]
        print(f"{k:>18}: {v * 100:.2f}%" if k not in ("Sharpe", "Sortino") else f"{k:>18}: {v:.2f}")
    print("=" * 60)

    safe = ticker.replace(".", "_").replace("^", "")
    out_dir = LIVE_DIR if live else FIGURES_DIR
    path = charts.plot_price_indicators(data, ticker, f"analyze_{safe}", out_dir)
    print(f"Chart saved: {path}")
    return trend, stats


# --------------------------------------------------------------------- factors
def run_factors(rebalance="W-FRI"):
    from qtap.research.factors import compute_factors, composite_factor
    from qtap.research.factor_eval import (
        forward_returns, information_coefficient, ic_summary, quantile_returns,
        ic_decay, factor_turnover, long_short_weights,
    )

    close, volume, bench = _universe()
    factors = compute_factors(close, volume)
    fwd5 = forward_returns(close, 5)

    rows = {}
    for name, f in factors.items():
        ic = information_coefficient(f, fwd5)
        s = ic_summary(ic, horizon=5)
        qr = quantile_returns(f, close, 5, horizon=1)
        s["Q5-Q1 ann. (gross)"] = qr["Long-Short"].mean() * 252
        s["Top-quintile turnover/day"] = factor_turnover(f)
        rows[name] = s
    table = pd.DataFrame(rows).T.sort_values("Mean IC", ascending=False)

    # composite: equal-weight blend of factors with positive IC in the
    # first half of the sample only (avoids selecting factors on the full sample)
    split = close.index[len(close) // 2]
    selected = [n for n, f in factors.items()
                if information_coefficient(f.loc[:split], fwd5.loc[:split]).mean() > 0]
    composite = composite_factor({n: factors[n] for n in selected})
    # turnover control: smoothing the score trades a little signal for far fewer trades
    smoothed = composite.ewm(halflife=5).mean()

    mask = rebalance_dates(close.index, rebalance)
    bench_ret = to_returns(bench)
    results = {}
    candidates = {table.index[0]: factors[table.index[0]], "composite": composite,
                  "composite (smoothed)": smoothed}
    for name, f in candidates.items():
        w = signal_to_weights(long_short_weights(f, 0.2), mask)
        results[f"L/S {name}"] = run_backtest(w, close, rebalance_mask=mask, name=f"L/S {name}")
        wl = signal_to_weights(long_short_weights(f, 0.2, long_only=True), mask)
        results[f"Long-only {name}"] = run_backtest(wl, close, rebalance_mask=mask, name=f"Long-only {name}")

    oos = {k: r.returns.loc[split:] for k, r in results.items()}
    oos["NIFTY 50"] = bench_ret.loc[split:]
    summary = pd.DataFrame({k: performance_summary(v, bench_ret, k) for k, v in oos.items()})
    summary.loc["Ann. Turnover"] = [results[k].turnover.loc[split:].mean() * 252 if k in results else np.nan
                                    for k in summary.columns]

    decay = ic_decay(composite, close)
    ic_comp = information_coefficient(composite, fwd5)

    rep = Report("Cross-Sectional Factor Research - NIFTY 50 universe")
    rep.text(f"Universe: {close.shape[1]} large-cap NSE stocks, {close.index[0].date()} to "
             f"{close.index[-1].date()}. IC = daily Spearman rank correlation between the "
             "factor and the next 5-day return. Quantile spread uses next-day returns, gross of costs.")
    rep.h2("Factor scorecard")
    rep.table(table)
    rep.image(charts.plot_ic_bars(table, "factor_ic"), "factor IC")
    rep.h2("Composite factor")
    rep.text(f"Factors selected on the first half of the sample (up to {split.date()}): "
             f"`{', '.join(selected)}`. All performance below is for the second half only, "
             f"weekly rebalance, {3 + 5} bps per unit turnover. The smoothed variant applies a "
             "5-day half-life EWMA to the composite score to cut turnover.")
    rep.table(decay)
    rep.image(charts.plot_rolling_ic(ic_comp, "composite_rolling_ic", "Composite factor - 6m rolling IC"))
    qr = quantile_returns(composite, close, 5)
    rep.image(charts.plot_quantile_returns(qr.loc[split:], "composite_quantiles",
                                           "Composite factor - annualised return by quintile (OOS)"))
    rep.h2("Out-of-sample strategy performance (net of costs)")
    rep.table(summary)
    rep.image(charts.plot_equity_and_drawdown(oos, "factor_equity", "Factor portfolios vs NIFTY 50 (OOS)"))
    path = rep.save("factor_research")
    print(table.round(4).to_string())
    print(summary.round(3).to_string())
    return path


# --------------------------------------------------------------------- pairs
def run_pairs(formation_end="2020-12-31", n_pairs=5):
    from qtap.config import SECTORS
    from qtap.research.pairs import (
        find_pairs, backtest_pair, backtest_pair_portfolio, rolling_pairs_backtest,
    )

    close, _, bench = _universe()
    trade_start = pd.Timestamp(formation_end) + pd.Timedelta(days=1)
    bench_ret = to_returns(bench).loc[trade_start:]

    # (1) naive: whole universe, one static formation window
    formation = close.loc[:formation_end].dropna(axis=1)
    naive_pairs = find_pairs(formation, min_corr=0.8).head(n_pairs)
    naive_ret, _ = backtest_pair_portfolio(close, naive_pairs, trade_start)

    # (2) improved: same-sector pairs, return-correlation filter, yearly re-formation
    rolling_ret, selections = rolling_pairs_backtest(
        close, formation_years=3, sectors=SECTORS, n_pairs=n_pairs,
        first_trade_year=trade_start.year, exit_z=0.0,
    )
    rolling_ret = rolling_ret.loc[trade_start:]

    rets = {"Naive static pairs": naive_ret, "Sector-constrained rolling pairs": rolling_ret,
            "NIFTY 50": bench_ret}
    summary = pd.DataFrame({k: performance_summary(v, bench_ret, k) for k, v in rets.items()})
    by_year = pd.DataFrame({k: v.groupby(v.index.year).apply(lambda r: (1 + r).prod() - 1)
                            for k, v in rets.items()})
    by_year.index.name = "Year"

    n_universe = formation.shape[1]
    rep = Report("Statistical Arbitrage - Cointegrated Pairs")
    rep.text("Pair trade mechanics: rolling 120d hedge ratio on log prices, 60d spread z-score, "
             "enter at |z| > 2, exit at |z| < 0.5, stop-loss at |z| > 4, 1x gross per pair, "
             "8 bps per unit turnover. Everything shown is out of sample "
             f"({trade_start.date()} onwards).")
    rep.h2("Experiment 1 - naive data-mined pairs")
    rep.text(f"All {n_universe * (n_universe - 1) // 2} pairs from {formation.index[0].date()} to "
             f"{formation_end} screened on level correlation > 0.8, Engle-Granger p < 0.05, "
             "half-life < 60 days; top 5 by p-value traded from 2021.")
    rep.table(naive_pairs.set_index(["y", "x"]))
    rep.text("The selected pairs have low *return* correlation and no economic link: with hundreds "
             "of tests at 5% significance, many 'cointegrated' pairs are false discoveries.")
    rep.h2("Experiment 2 - sector-constrained, re-formed every year")
    rep.text("Only same-sector pairs with daily-return correlation > 0.4 are tested; pairs are "
             "re-selected each January on the trailing 3 years and traded for that year only. "
             "The hedge ratio is frozen at the formation-period estimate (the relationship the "
             "cointegration test actually validated) instead of a noisy rolling estimate, and "
             "positions are closed when the spread fully reverts (z = 0).")
    rep.table(selections.set_index(["year", "y", "x"]) if not selections.empty else selections, pct_rows=set())
    rep.h2("Out-of-sample comparison")
    rep.table(summary)
    rep.table(by_year)
    rep.image(charts.plot_equity_and_drawdown(rets, "pairs_equity", "Pairs strategies vs NIFTY 50", log=False))

    if not selections.empty:
        last = selections[selections["year"] == selections["year"].max()].iloc[0]
        res = backtest_pair(close, last["y"], last["x"], exit_z=0.0, static_beta=last["hedge_ratio"])
        sl = slice(f"{int(last['year']) - 1}-01-01", None)
        rep.text(f"Example spread from the latest formation: {last['y']} / {last['x']}")
        rep.image(charts.plot_pair(close.loc[sl], last["y"], last["x"], res.meta["zscore"].loc[sl],
                                   res.meta["position"].loc[sl], "pair_example"))
    path = rep.save("pairs_trading")
    print(selections.to_string())
    print(summary.round(3).to_string())
    print(by_year.round(3).to_string())
    return path


# --------------------------------------------------------------------- portfolio
def run_portfolio(lookback=252, freq="ME"):
    from qtap.portfolio.optimizers import (
        ALLOCATORS, backtest_allocation, allocation_weights, ledoit_wolf_cov, risk_contributions,
    )

    close, _, bench = _universe()
    bench_ret = to_returns(bench)

    results = {m: backtest_allocation(close, m, lookback, freq) for m in ALLOCATORS}
    start = max(r.returns.index[0] for r in results.values())
    rets = {m: r.returns.loc[start:] for m, r in results.items()}
    rets["NIFTY 50"] = bench_ret.loc[start:]
    summary = pd.DataFrame({m: performance_summary(r, bench_ret, m) for m, r in rets.items()})
    summary.loc["Ann. Turnover"] = [results[m].turnover.loc[start:].mean() * 252 if m in results else np.nan
                                    for m in summary.columns]

    # risk decomposition on the latest rebalance
    window = close.pct_change().iloc[-lookback:].dropna(axis=1)
    cov = ledoit_wolf_cov(window)
    rc = {}
    for m in ("equal_weight", "min_variance", "risk_parity", "hrp"):
        w = ALLOCATORS[m](window, cov)
        rc[m] = pd.Series(risk_contributions(w, cov), cov.index)
    rc = pd.DataFrame(rc)

    rep = Report("Portfolio Construction & Risk Allocation")
    rep.text(f"Long-only allocation across {close.shape[1]} NIFTY 50 stocks, monthly rebalance, "
             f"trailing {lookback}-day window, Ledoit-Wolf shrunk covariance, 20% single-name cap "
             "for optimiser-based methods, 8 bps per unit turnover.")
    rep.h2("Performance comparison")
    rep.table(summary)
    rep.image(charts.plot_equity_and_drawdown(rets, "portfolio_equity", "Allocation methods vs NIFTY 50"))
    rep.h2("Risk contributions (latest rebalance)")
    rep.text("Equal weight concentrates risk in the most volatile names; risk parity equalises "
             "contributions; HRP allocates across correlation clusters.")
    rep.table(rc.loc[rc.max(axis=1).sort_values(ascending=False).index[:12]])
    rep.image(charts.plot_risk_contributions(rc[["equal_weight", "risk_parity", "hrp"]], "risk_contributions"))
    w_hrp, _ = allocation_weights(close, "hrp", lookback, freq)
    rep.image(charts.plot_weights_area(w_hrp, "hrp_weights", "HRP weights through time"))
    rep.image(charts.plot_correlation_heatmap(window.corr(), "correlation_heatmap",
                                              "Correlation of daily returns (last 12 months)"))
    path = rep.save("portfolio_construction")
    print(summary.round(3).to_string())
    return path


# --------------------------------------------------------------------- ml
def run_ml(horizon=5, rebalance="W-FRI"):
    from sklearn.metrics import roc_auc_score
    from qtap.ml.features import make_dataset
    from qtap.ml.model import walk_forward_predict, feature_importance, predictions_to_signal
    from qtap.research.factor_eval import information_coefficient, ic_summary, forward_returns, long_short_weights

    close, volume, bench = _universe()
    data = make_dataset(close, volume, bench, horizon)
    features = [c for c in data.columns if c not in ("label", "fwd_return")]

    proba, folds, model = walk_forward_predict(data, features, horizon=horizon)
    oos = data.loc[proba.index]
    auc = roc_auc_score(oos["label"], proba)

    signal = predictions_to_signal(proba).reindex(columns=close.columns)
    ic = information_coefficient(signal, forward_returns(close, horizon))
    ic_stats = ic_summary(ic, horizon)

    mask = rebalance_dates(close.index, rebalance)
    w = signal_to_weights(long_short_weights(signal, 0.2), mask)
    ls = run_backtest(w, close, rebalance_mask=mask, name="ML long/short")
    wl = signal_to_weights(long_short_weights(signal, 0.2, long_only=True), mask)
    lo = run_backtest(wl, close, rebalance_mask=mask, name="ML long-only")

    start = signal.dropna(how="all").index[0]
    bench_ret = to_returns(bench)
    ew = close.pct_change().loc[start:].mean(axis=1)
    rets = {"ML long/short": ls.returns.loc[start:], "ML long-only top quintile": lo.returns.loc[start:],
            "Equal-weight universe": ew, "NIFTY 50": bench_ret.loc[start:]}
    summary = pd.DataFrame({k: performance_summary(v, bench_ret, k) for k, v in rets.items()})

    importance = feature_importance(model, data, features)

    rep = Report("Machine-Learning Stock Selection (walk-forward)")
    rep.text(f"Gradient-boosted trees predict whether each stock beats the cross-sectional median "
             f"over the next {horizon} days, using {len(features)} price/volume features. Expanding "
             f"window, yearly re-fit, training labels purged with a {horizon}-day embargo before every "
             f"test block. {len(data):,} stock-day observations.")
    rep.h2("Out-of-sample classification quality")
    rep.text(f"Pooled OOS AUC: **{auc:.3f}**. Cross-sectional IC of the predicted probability vs "
             f"realised {horizon}-day return: **{ic_stats['Mean IC']:.4f}** (t = {ic_stats['t-stat']:.2f}).")
    rep.table(folds.set_index("test_start"), pct_rows=set())
    rep.h2("Trading the signal (weekly rebalance, net of costs)")
    rep.table(summary)
    rep.image(charts.plot_equity_and_drawdown(rets, "ml_equity", "ML signal portfolios (out of sample)"))
    rep.h2("Permutation feature importance (latest model)")
    rep.image(charts.plot_bar_series(importance.head(15), "ml_feature_importance",
                                     "Drop in AUC when feature is shuffled"))
    path = rep.save("ml_signals")
    print(folds.round(3).to_string())
    print(f"OOS AUC {auc:.4f}")
    print(summary.round(3).to_string())
    return path


# --------------------------------------------------------------------- walk-forward
def run_walkforward(ticker=BENCHMARK):
    close = load_panel("close")[ticker].dropna()
    close.name = ticker
    bh = close.pct_change().dropna()

    grids = {
        "SMA crossover": (ma_crossover, {"fast": [10, 20, 50], "slow": [100, 150, 200]}),
        "TSMOM (vol-targeted)": (time_series_momentum, {"lookback": [21, 63, 126, 252], "long_only": [True]}),
    }

    rep = Report(f"Walk-Forward Strategy Evaluation - {ticker}")
    rep.text("Idle capital earns the risk-free rate (6.5%) while out of the market. "
             "Parameters are re-selected every 6 months on the trailing 3 years (max Sharpe). "
             "Only the following 6 months are recorded, so the equity curve is fully out of sample. "
             "The in-sample row shows the best parameter set chosen with hindsight on the whole "
             "history - the gap is the overfitting premium.")

    rets = {}
    for label, (fn, grid) in grids.items():
        oos, folds = walk_forward(close, fn, grid, cash_rate=RISK_FREE_RATE)
        rets[f"{label} - walk-forward"] = oos

        best_is, best_sharpe = None, -np.inf
        for combo in itertools.product(*grid.values()):
            p = dict(zip(grid, combo))
            r = run_backtest(fn(close, **p).to_frame(ticker), close.to_frame(),
                             cash_rate=RISK_FREE_RATE).returns.loc[oos.index[0]:]
            s = performance_summary(r)["Sharpe"]
            if s > best_sharpe:
                best_sharpe, best_is = s, (p, r)
        rets[f"{label} - in-sample best {best_is[0]}"] = best_is[1]

        rep.h2(f"{label}: parameter choices by fold")
        rep.table(folds.set_index("test_start"), pct_rows=set())

    rets["Buy & hold"] = bh.loc[min(r.index[0] for r in rets.values()):]
    summary = pd.DataFrame({k: performance_summary(v, name=k) for k, v in rets.items()})

    sens = pd.DataFrame(index=[10, 20, 50], columns=[100, 150, 200], dtype=float)
    for f in sens.index:
        for s in sens.columns:
            r = run_backtest(ma_crossover(close, f, s).to_frame(ticker), close.to_frame(),
                             cash_rate=RISK_FREE_RATE).returns
            sens.loc[f, s] = performance_summary(r)["Sharpe"]
    sens.index.name, sens.columns.name = "fast", "slow"

    rep.h2("Performance (net of costs)")
    rep.table(summary)
    rep.image(charts.plot_equity_and_drawdown(rets, "walkforward_equity", f"{ticker}: walk-forward vs in-sample"))
    rep.h2("Parameter sensitivity - full-sample Sharpe of SMA crossover")
    rep.text("A robust strategy should show a smooth Sharpe surface rather than a single sharp peak.")
    rep.image(charts.plot_heatmap_grid(sens, "ma_sensitivity", "Sharpe by (fast, slow) window"))
    path = rep.save("walk_forward")
    print(summary.round(3).to_string())
    return path
