from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
# live (downloaded) analyses go here so they never overwrite committed reports
LIVE_DIR = REPORTS_DIR / "live"

TRADING_DAYS = 252
RISK_FREE_RATE = 0.065  # approx. Indian 1y T-bill yield, annualised

BENCHMARK = "^NSEI"

# Index series in the snapshot (Yahoo Finance daily OHLCV). ^NSEBANK added in v4 with validation,
# see docs/DATA.md. Index volume from Yahoo is indicative only.
INDICES = {"^NSEI": "NIFTY 50", "^NSEBANK": "NIFTY BANK"}

# NIFTY 50 large caps used as the research universe
UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TITAN.NS", "BAJFINANCE.NS", "WIPRO.NS", "ULTRACEMCO.NS", "NESTLEIND.NS",
    "HCLTECH.NS", "TATASTEEL.NS", "POWERGRID.NS", "NTPC.NS", "ONGC.NS",
    "M&M.NS", "TECHM.NS", "JSWSTEEL.NS", "HDFCLIFE.NS", "DRREDDY.NS",
    "CIPLA.NS", "BAJAJ-AUTO.NS",
]

SECTORS = {
    "RELIANCE.NS": "Energy", "ONGC.NS": "Energy",
    "TCS.NS": "IT", "INFY.NS": "IT", "WIPRO.NS": "IT", "HCLTECH.NS": "IT", "TECHM.NS": "IT",
    "HDFCBANK.NS": "Banks", "ICICIBANK.NS": "Banks", "SBIN.NS": "Banks",
    "KOTAKBANK.NS": "Banks", "AXISBANK.NS": "Banks",
    "BAJFINANCE.NS": "Financials", "HDFCLIFE.NS": "Financials",
    "HINDUNILVR.NS": "FMCG", "ITC.NS": "FMCG", "NESTLEIND.NS": "FMCG",
    "ASIANPAINT.NS": "Consumer", "TITAN.NS": "Consumer",
    "MARUTI.NS": "Auto", "M&M.NS": "Auto", "BAJAJ-AUTO.NS": "Auto",
    "SUNPHARMA.NS": "Pharma", "DRREDDY.NS": "Pharma", "CIPLA.NS": "Pharma",
    "TATASTEEL.NS": "Metals", "JSWSTEEL.NS": "Metals", "ULTRACEMCO.NS": "Materials",
    "POWERGRID.NS": "Utilities", "NTPC.NS": "Utilities",
    "BHARTIARTL.NS": "Telecom", "LT.NS": "Industrials",
}

# Round-trip friction assumptions (in basis points of traded notional)
COMMISSION_BPS = 3.0
SLIPPAGE_BPS = 5.0
