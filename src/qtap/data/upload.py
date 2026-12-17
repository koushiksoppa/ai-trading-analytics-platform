"""Validation of user-uploaded OHLCV CSV files.

Uploaded data is treated as untrusted: columns are matched case-insensitively,
values are coerced to numbers, and anything that cannot be cleaned
unambiguously is rejected with a message the user can act on. Every
correction made is listed in the returned report.
"""

import io

import numpy as np
import pandas as pd

MIN_ROWS = 60
ALIASES = {
    "date": "Date", "datetime": "Date", "timestamp": "Date",
    "open": "Open", "high": "High", "low": "Low", "volume": "Volume",
    "close": "Close", "adj close": "Adj Close", "adj_close": "Adj Close", "adjclose": "Adj Close",
}


class DatasetValidationError(ValueError):
    """The uploaded file cannot be used. The message is safe to show."""


def parse_ohlcv_csv(content: bytes | str) -> tuple[pd.DataFrame, dict]:
    """Parse and validate an OHLCV CSV. Returns (frame indexed by date, report)."""
    if isinstance(content, bytes):
        try:
            content = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DatasetValidationError("file is not UTF-8 text") from exc
    try:
        raw = pd.read_csv(io.StringIO(content))
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DatasetValidationError(f"could not parse CSV: {exc}") from exc

    renamed = {c: ALIASES[c.strip().lower()] for c in raw.columns if c.strip().lower() in ALIASES}
    df = raw.rename(columns=renamed)
    report = {"original_rows": int(len(raw)), "ignored_columns": [c for c in raw.columns if c not in renamed]}

    if "Date" not in df:
        raise DatasetValidationError("a Date column is required")
    if "Close" not in df:
        if "Adj Close" not in df:
            raise DatasetValidationError("a Close (or Adj Close) column is required")
        df["Close"] = df["Adj Close"]
        report["close_source"] = "Adj Close"
    elif "Adj Close" in df:
        # prefer adjusted prices so splits/dividends do not show up as returns
        df["Close"] = df["Adj Close"]
        report["close_source"] = "Adj Close"

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=False)
    bad_dates = int(df["Date"].isna().sum())
    df = df.dropna(subset=["Date"])
    try:
        df["Date"] = df["Date"].dt.tz_localize(None)
    except (TypeError, AttributeError):
        pass

    cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df]
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.set_index("Date")[cols].sort_index()

    dupes = int(df.index.duplicated(keep="last").sum())
    df = df[~df.index.duplicated(keep="last")]
    missing_close = int(df["Close"].isna().sum())
    df = df.dropna(subset=["Close"])

    if (df["Close"] <= 0).any():
        raise DatasetValidationError("Close prices must be strictly positive")
    if {"High", "Low"}.issubset(df.columns):
        inverted = int((df["High"] < df["Low"]).sum())
        if inverted:
            raise DatasetValidationError(f"{inverted} rows have High < Low")
    if len(df) < MIN_ROWS:
        raise DatasetValidationError(f"at least {MIN_ROWS} valid rows are required, got {len(df)}")

    rets = df["Close"].pct_change().abs()
    report.update({
        "rows": int(len(df)), "columns": cols,
        "start_date": df.index[0].date().isoformat(), "end_date": df.index[-1].date().isoformat(),
        "unparseable_dates_dropped": bad_dates, "duplicate_dates_dropped": dupes,
        "missing_close_dropped": missing_close,
        # large jumps are often unadjusted splits; flag, never silently "fix"
        "suspicious_jumps_over_40pct": int((rets > 0.4).sum()),
        "median_gap_days": float(np.median(np.diff(df.index.values).astype("timedelta64[D]").astype(float))),
    })
    return df, report
