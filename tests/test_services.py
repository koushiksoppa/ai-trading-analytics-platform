"""Service layer, dataset uploads and JSON safety."""

import math

import numpy as np
import pandas as pd
import pytest

from qtap import services
from qtap.data.upload import DatasetValidationError, parse_ohlcv_csv


def test_to_jsonable_handles_nan_inf_and_timestamps():
    out = services.to_jsonable({"a": np.nan, "b": np.inf, "c": np.float64(1.5), "d": pd.Timestamp("2024-01-02"),
                                "e": pd.Series([1.0, np.nan], index=["x", "y"]), "f": np.bool_(True)})
    assert out == {"a": None, "b": None, "c": 1.5, "d": "2024-01-02", "e": {"x": 1.0, "y": None}, "f": True}


def test_unknown_instrument_is_a_service_error():
    with pytest.raises(services.ServiceError, match="unknown instrument"):
        services.get_risk_metrics("NOTATICKER.NS")


def test_risk_metrics_match_library():
    from qtap.analytics.risk import sharpe_ratio
    out = services.get_risk_metrics("TCS.NS", start="2020-01-01", end="2023-12-31", benchmark=None)
    close = services.load_instrument("TCS.NS", "2020-01-01", "2023-12-31")["Close"]
    assert out["metrics"]["Sharpe"] == pytest.approx(sharpe_ratio(close.pct_change().dropna()))
    assert out["var_99_1d"]["historical"] >= out["var_95_1d"]["historical"] > 0


def test_portfolio_custom_weights_are_normalised_and_validated():
    out = services.get_portfolio_risk(["TCS.NS", "ITC.NS"], weights={"TCS.NS": 3, "ITC.NS": 1})
    assert out["weights"] == {"TCS.NS": 0.75, "ITC.NS": 0.25}
    assert sum(out["risk_contributions"].values()) == pytest.approx(1.0)
    with pytest.raises(services.ServiceError):
        services.get_portfolio_risk(["TCS.NS", "ITC.NS"], weights={"TCS.NS": 1})
    with pytest.raises(services.ServiceError):
        services.get_portfolio_risk(["TCS.NS", "TCS.NS"])


def test_strategy_backtest_reports_baseline_and_lag():
    out = services.run_strategy_backtest("INFY.NS", "ma_crossover", {"fast": 20, "slow": 100})
    assert "1-bar lag" in out["execution"]
    assert out["buy_and_hold_metrics"]["CAGR"] is not None
    assert out["costs_bps_per_unit_turnover"] == 8.0
    with pytest.raises(services.ServiceError, match="does not accept"):
        services.run_strategy_backtest("INFY.NS", "ma_crossover", {"lookback": 5})


# ------------------------------------------------------------------ uploads
def test_parse_upload_with_aliases_duplicates_and_bad_dates(ohlcv_csv):
    lines = ohlcv_csv(120).splitlines()
    lines = [lines[0].replace("close", "Adj Close")] + lines[1:] + [lines[5], "not-a-date,1,1,1,1,1"]
    df, report = parse_ohlcv_csv("\n".join(lines))
    assert report["duplicate_dates_dropped"] == 1
    assert report["unparseable_dates_dropped"] == 1
    assert report["close_source"] == "Adj Close"
    assert len(df) == 120 and df.index.is_monotonic_increasing


@pytest.mark.parametrize("mutate, message", [
    (lambda df: df.drop(columns="close"), "Close"),
    (lambda df: df.assign(close=-df["close"]), "positive"),
    (lambda df: df.assign(high=df["low"] - 1), "High < Low"),
    (lambda df: df.head(30), "at least"),
])
def test_parse_upload_rejects_bad_files(ohlcv_csv, mutate, message):
    import io
    df = pd.read_csv(io.StringIO(ohlcv_csv(200)))
    with pytest.raises(DatasetValidationError, match=message):
        parse_ohlcv_csv(mutate(df).to_csv(index=False))


def test_registered_dataset_is_a_usable_instrument(ohlcv_csv):
    rec = services.register_dataset(ohlcv_csv(400, seed=4).encode(), "../../evil name.csv", "My data")
    assert rec["instrument"] == f"dataset:{rec['id']}"
    assert rec["original_filename"] == "evil name.csv"  # path components stripped
    assert any(d["id"] == rec["id"] for d in services.list_datasets())

    risk = services.get_risk_metrics(rec["instrument"], benchmark=None)
    assert risk["n_obs"] == 399
    bt = services.run_strategy_backtest(rec["instrument"], "rsi_reversion")
    assert math.isfinite(bt["metrics"]["CAGR"])
    with pytest.raises(services.ServiceError, match="no dataset"):
        services.load_instrument("dataset:" + "0" * 32)
