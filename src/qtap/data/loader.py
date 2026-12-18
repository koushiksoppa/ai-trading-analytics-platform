"""Market data access.

Prices are stored as wide CSV panels (one column per ticker) under
``data/raw/nse_<field>.csv`` so research runs offline and reproducibly.
``download_universe`` refreshes the snapshot from Yahoo Finance.
"""

from pathlib import Path

import pandas as pd

from qtap.config import DATA_DIR, UNIVERSE, BENCHMARK

FIELDS = ("open", "high", "low", "close", "volume")


def _panel_path(field: str, data_dir: Path = DATA_DIR) -> Path:
    return Path(data_dir) / f"nse_{field.lower()}.csv"


def load_panel(field="close", tickers=None, start=None, end=None,
               data_dir=DATA_DIR) -> pd.DataFrame:
    """Load a date x ticker panel for one OHLCV field."""
    if field.lower() not in FIELDS:
        raise ValueError(f"field must be one of {FIELDS}")

    path = _panel_path(field, data_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - run `python -m qtap download` first"
        )

    panel = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    if tickers is not None:
        panel = panel[list(tickers)]
    return panel.loc[start:end]


def load_ohlcv(ticker, start=None, end=None, data_dir=DATA_DIR) -> pd.DataFrame:
    """Load a single-ticker OHLCV frame from the panel snapshot."""
    frame = pd.DataFrame({
        field.capitalize(): load_panel(field, [ticker], start, end, data_dir)[ticker]
        for field in FIELDS
    })
    return frame.dropna(subset=["Close"])


def download_universe(tickers=None, start="2015-01-01", end=None,
                      data_dir=DATA_DIR) -> pd.DataFrame:
    """Download OHLCV for the universe (+ benchmark) and write CSV panels."""
    import yfinance as yf

    tickers = list(tickers or UNIVERSE)
    if BENCHMARK not in tickers:
        tickers.append(BENCHMARK)

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, threads=False)
    if raw.empty:
        raise RuntimeError("No data returned from Yahoo Finance")

    Path(data_dir).mkdir(parents=True, exist_ok=True)
    for field in FIELDS:
        panel = raw[field.capitalize()]
        panel.index.name = "Date"
        panel.round(4).to_csv(_panel_path(field, data_dir))

    return raw["Close"]


def download_stock_data(ticker, period="1y") -> pd.DataFrame | None:
    """Download a single ticker's OHLCV history (used by `analyze`)."""
    import yfinance as yf

    try:
        data = yf.download(ticker, period=period, auto_adjust=True,
                           progress=False, threads=False)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        if data.empty:
            raise ValueError(f"No data found for {ticker}")
        return data
    except Exception as exc:  # network / symbol errors
        print(f"Error downloading {ticker}: {exc}")
        return None


def validate_index_frame(frame: pd.DataFrame, reference_index: pd.DatetimeIndex | None = None) -> dict:
    """Quality checks for a downloaded daily index OHLCV frame.

    Raises ValueError on hard failures (non-positive prices, High < Low,
    duplicates). Returns a report with soft findings: large one-day moves and
    calendar mismatches against ``reference_index`` (e.g. NIFTY trading days).
    """
    f = frame.sort_index()
    if f.index.has_duplicates:
        raise ValueError("duplicate dates in downloaded data")
    need = ["Open", "High", "Low", "Close"]
    missing = [c for c in need if c not in f]
    if missing:
        raise ValueError(f"missing columns {missing}")
    if (f[need] <= 0).any().any():
        raise ValueError("non-positive prices")
    bad_hl = int((f["High"] < f["Low"]).sum())
    if bad_hl:
        raise ValueError(f"{bad_hl} rows with High < Low")
    outside = int(((f["Close"] > f["High"] * 1.0001) | (f["Close"] < f["Low"] * 0.9999)).sum())
    moves = f["Close"].pct_change().abs()
    report = {
        "rows": int(len(f)), "start": f.index[0].date().isoformat(), "end": f.index[-1].date().isoformat(),
        "close_outside_high_low": outside,
        "moves_over_8pct": {d.date().isoformat(): round(float(m), 4) for d, m in moves[moves > 0.08].items()},
        "missing_close": int(f["Close"].isna().sum()),
    }
    if reference_index is not None:
        ref = pd.DatetimeIndex(reference_index)
        report["dates_missing_vs_reference"] = int(len(ref.difference(f.index)))
        report["extra_dates_vs_reference"] = int(len(f.index.difference(ref)))
    return report


def add_index_to_snapshot(symbol: str, start="2015-01-01", end=None, data_dir=DATA_DIR) -> dict:
    """Download one index (e.g. ``^NSEBANK``), validate it and add it as a new column
    to every snapshot panel.

    Existing columns are left untouched. The index is aligned to the snapshot's
    existing dates; dates the download lacks stay NaN (never filled), and
    downloaded dates outside the snapshot calendar are dropped and counted.
    """
    import yfinance as yf

    raw = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False, threads=False)
    if raw.empty:
        raise RuntimeError(f"No data returned from Yahoo Finance for {symbol}")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.index = pd.DatetimeIndex(raw.index).tz_localize(None).normalize()
    reference = load_panel("close", data_dir=data_dir).index
    report = validate_index_frame(raw, reference)
    for field in FIELDS:
        panel = load_panel(field, data_dir=data_dir)
        panel[symbol] = raw[field.capitalize()].reindex(panel.index)
        panel.index.name = "Date"
        panel.round(4).to_csv(_panel_path(field, data_dir))
    report.update({"symbol": symbol, "source": "Yahoo Finance (auto-adjusted)",
                   "added_rows_with_data": int(raw["Close"].reindex(reference).notna().sum())})
    return report
