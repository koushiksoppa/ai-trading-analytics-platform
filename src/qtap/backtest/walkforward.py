"""Walk-forward parameter optimisation.

In-sample parameter search is the most common source of overfitting in
strategy research. Walk-forward analysis re-optimises on a rolling
training window and only ever *reports* returns from the following,
unseen test window.
"""

import itertools

import numpy as np
import pandas as pd

from qtap.analytics.risk import sharpe_ratio
from qtap.backtest.engine import run_backtest


def _grid(param_grid):
    keys = list(param_grid)
    for combo in itertools.product(*(param_grid[k] for k in keys)):
        yield dict(zip(keys, combo))


def _strategy_returns(strategy_fn, close, params, **cost_kw):
    pos = strategy_fn(close, **params).to_frame(close.name or "asset")
    return run_backtest(pos, close.to_frame(pos.columns[0]), **cost_kw).returns


def walk_forward(close, strategy_fn, param_grid, train_years=3, test_months=6,
                 objective=sharpe_ratio, **cost_kw):
    """Rolling walk-forward optimisation for a single-asset strategy.

    Signals are always computed on the full history up to each bar so
    indicator warm-up never leaks across folds; only the *selection* of
    parameters is restricted to the training window.

    Returns
    -------
    oos_returns : Series of concatenated out-of-sample returns
    folds : DataFrame describing every fold and the chosen parameters
    """
    params_list = list(_grid(param_grid))
    all_returns = {i: _strategy_returns(strategy_fn, close, p, **cost_kw)
                   for i, p in enumerate(params_list)}

    start = close.index[0] + pd.DateOffset(years=train_years)
    oos_chunks, folds = [], []

    while start < close.index[-1]:
        end = start + pd.DateOffset(months=test_months)
        train_from = start - pd.DateOffset(years=train_years)

        scores = {}
        for i, rets in all_returns.items():
            train = rets.loc[train_from:start - pd.Timedelta(days=1)]
            scores[i] = objective(train) if len(train) > 20 else np.nan

        best = max(scores, key=lambda k: -np.inf if np.isnan(scores[k]) else scores[k])
        test = all_returns[best].loc[start:end - pd.Timedelta(days=1)]
        if test.empty:
            break

        oos_chunks.append(test)
        folds.append({
            "train_start": train_from.date(), "test_start": start.date(),
            "test_end": test.index[-1].date(), **params_list[best],
            "train_sharpe": scores[best], "test_sharpe": objective(test),
        })
        start = end

    return pd.concat(oos_chunks), pd.DataFrame(folds)
