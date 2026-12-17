"""Walk-forward ML signal with purging and embargo.

* Expanding training window, model re-fit every ``retrain`` period.
* Training samples whose label window overlaps the test period are
  *purged*, and an *embargo* gap of ``horizon`` days is left before the
  test block (Lopez de Prado, Advances in Financial ML, ch. 7).
* Only out-of-sample predictions are ever used for evaluation/trading.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, accuracy_score


def default_model(seed=7):
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=200,
        l2_regularization=1.0, early_stopping=False, random_state=seed,
    )


def walk_forward_predict(data, feature_cols, horizon=5, min_train_years=3,
                         retrain="YE", model_factory=default_model):
    """Return OOS probabilities (MultiIndex Date x Ticker) and per-fold stats."""
    dates = data.index.get_level_values("Date")
    unique_dates = dates.unique().sort_values()
    first_test = unique_dates[0] + pd.DateOffset(years=min_train_years)
    boundaries = pd.date_range(first_test, unique_dates[-1], freq=retrain)
    boundaries = [first_test, *[b for b in boundaries if b > first_test], unique_dates[-1] + pd.Timedelta(days=1)]

    preds, folds = [], []
    model = None
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        test_mask = (dates >= start) & (dates < end)
        if not test_mask.any():
            continue
        # purge + embargo: drop training rows whose label horizon reaches the test block
        cutoff_idx = unique_dates.searchsorted(start) - horizon
        if cutoff_idx <= 0:
            continue
        train_mask = dates < unique_dates[cutoff_idx]

        train, test = data[train_mask], data[test_mask]
        model = model_factory()
        model.fit(train[feature_cols], train["label"])
        proba = model.predict_proba(test[feature_cols])[:, 1]
        preds.append(pd.Series(proba, test.index, name="proba"))

        folds.append({
            "train_end": unique_dates[cutoff_idx].date(),
            "test_start": test.index.get_level_values(0).min().date(),
            "test_end": test.index.get_level_values(0).max().date(),
            "n_train": len(train), "n_test": len(test),
            "auc": roc_auc_score(test["label"], proba),
            "accuracy": accuracy_score(test["label"], proba > 0.5),
        })

    return pd.concat(preds), pd.DataFrame(folds), model


def feature_importance(model, data, feature_cols, n_samples=20000, seed=7):
    """Permutation importance (drop in AUC) on a recent sample."""
    sample = data.tail(n_samples)
    result = permutation_importance(
        model, sample[feature_cols], sample["label"], scoring="roc_auc",
        n_repeats=5, random_state=seed, n_jobs=1,
    )
    return pd.Series(result.importances_mean, feature_cols).sort_values(ascending=False)


def predictions_to_signal(proba):
    """Unstack OOS probabilities into a date x ticker score centred at 0."""
    return proba.unstack("Ticker") - 0.5
