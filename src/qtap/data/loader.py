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
