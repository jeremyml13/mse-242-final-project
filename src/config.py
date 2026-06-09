"""Project configuration defaults."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"


DEFAULT_TICKERS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMD",
    "GOOGL",
    "META",
    "AMZN",
    "TSLA",
    "JPM",
    "BAC",
    "GS",
    "MS",
    "V",
    "MA",
    "KO",
    "PEP",
    "WMT",
    "TGT",
    "HD",
    "LOW",
    "XOM",
    "CVX",
    "COP",
    "SLB",
    "JNJ",
    "PFE",
    "MRK",
    "ABBV",
    "UNH",
    "TMO",
    "CAT",
    "DE",
    "BA",
    "RTX",
    "DIS",
    "NFLX",
]

MARKET_TICKER = "SPY"

MANUAL_INDUSTRY_PAIRS = [
    ("KO", "PEP"),
    ("XOM", "CVX"),
    ("JPM", "BAC"),
    ("WMT", "TGT"),
    ("V", "MA"),
    ("HD", "LOW"),
    ("GS", "MS"),
    ("CAT", "DE"),
]

