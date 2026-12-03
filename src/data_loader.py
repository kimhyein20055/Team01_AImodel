"""
data_loader.py
--------------
Download and cache hourly US stock prices (default: most recent 1 month of 1-hour bars).

Data source: Yahoo Finance through the `yfinance` package.
Every downloaded ticker is cached as a CSV file under `data/cache/` so the app can also
run in OFFLINE mode (useful for demos when the network or Yahoo API is unavailable).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

# Folder where price CSV files are cached (project_root/data/cache)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"

# Default query: 1 month of 1-hour candles (about 7 bars per trading day -> ~140-150 bars)
DEFAULT_PERIOD = "1mo"
DEFAULT_INTERVAL = "1h"


def _cache_path(ticker: str, period: str, interval: str) -> Path:
    """Return the CSV cache file path for one ticker / period / interval combination."""
    return CACHE_DIR / f"{ticker.upper()}_{period}_{interval}.csv"


def _normalize_tickers(tickers: Iterable[str]) -> List[str]:
    """Upper-case, strip and de-duplicate tickers while keeping their order."""
    unique_tickers: List[str] = []
    for raw_ticker in tickers:
        clean_ticker = raw_ticker.strip().upper()
        if clean_ticker and clean_ticker not in unique_tickers:
            unique_tickers.append(clean_ticker)
    return unique_tickers


def _download_close_prices(tickers: List[str], period: str, interval: str) -> pd.DataFrame:
    """
    Download adjusted close prices from Yahoo Finance.

    Returns a DataFrame indexed by timestamp with one column per ticker.
    """
    import yfinance as yf  # imported lazily so offline mode works without network

    raw_prices = yf.download(
        tickers=tickers,
        period=period,
        interval=interval,
        auto_adjust=True,   # adjust for splits / dividends
        progress=False,
        group_by="column",
        threads=False,
    )
    if raw_prices is None or raw_prices.empty:
        return pd.DataFrame()

    # yfinance returns MultiIndex columns (field, ticker) for multi-ticker requests
    if isinstance(raw_prices.columns, pd.MultiIndex):
        close_prices = raw_prices["Close"].copy()
    else:
        close_prices = raw_prices[["Close"]].rename(columns={"Close": tickers[0]})

    close_prices.columns = [str(column).upper() for column in close_prices.columns]
    return close_prices


def load_prices(
    tickers: Iterable[str],
    period: str = DEFAULT_PERIOD,
    interval: str = DEFAULT_INTERVAL,
    offline: bool = False,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Load close prices for several tickers and align them on common timestamps.

    Parameters
    ----------
    tickers : list of ticker symbols, e.g. ["NVDA", "AMD"]
    period : yfinance period string ("1mo" = most recent month)
    interval : yfinance interval string ("1h" = hourly candles)
    offline : if True, read ONLY from the local CSV cache (no network access)
    use_cache : if True, save freshly downloaded data to the cache

    Returns
    -------
    DataFrame (index = timestamp, columns = tickers) without missing values.
    Tickers that could not be loaded are silently dropped.
    """
    ticker_list = _normalize_tickers(tickers)
    price_columns = {}

    # ---- Block 1: read cached files (always in offline mode) ----
    missing_tickers: List[str] = []
    for ticker in ticker_list:
        cache_file = _cache_path(ticker, period, interval)
        if offline and cache_file.exists():
            cached_frame = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            price_columns[ticker] = cached_frame.iloc[:, 0]
        elif not offline:
            missing_tickers.append(ticker)

    # ---- Block 2: download the remaining tickers from Yahoo Finance ----
    if missing_tickers:
        downloaded_prices = _download_close_prices(missing_tickers, period, interval)
        for ticker in downloaded_prices.columns:
            ticker_series = downloaded_prices[ticker].dropna()
            if ticker_series.empty:
                continue
            price_columns[ticker] = ticker_series
            if use_cache:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                ticker_series.to_frame(name=ticker).to_csv(_cache_path(ticker, period, interval))

    if not price_columns:
        return pd.DataFrame()

    # ---- Block 3: align all tickers on shared timestamps ----
    aligned_prices = pd.concat(price_columns, axis=1, join="inner").sort_index()
    aligned_prices = aligned_prices.dropna(how="any")
    # keep the user's requested column order
    ordered_columns = [ticker for ticker in ticker_list if ticker in aligned_prices.columns]
    return aligned_prices[ordered_columns]


def get_sector_industry(ticker: str) -> tuple[Optional[str], Optional[str]]:
    """
    Look up the sector and industry of a ticker through yfinance metadata.

    Returns (sector, industry); each value is None when unavailable (e.g. offline).
    """
    try:
        import yfinance as yf

        ticker_info = yf.Ticker(ticker).info or {}
        return ticker_info.get("sector"), ticker_info.get("industry")
    except Exception:  # network problems, unknown ticker, API changes ...
        return None, None
