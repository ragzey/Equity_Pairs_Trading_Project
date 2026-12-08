"""Step 1: Load clean daily Adjusted Close prices and build same-sector candidate pairs.

Why Adjusted Close?
    Adjusted Close already accounts for stock splits and dividends, so a 2-for-1 split
    or quarterly dividend does not create a fake price jump in the spread.
"""

from __future__ import annotations

from datetime import timedelta
from itertools import combinations
from pathlib import Path

import pandas as pd

# 24 liquid, well-known U.S. stocks across 3 industries -> 3 * C(8, 2) = 84 same-sector pairs.
# Note: These are surviving large-cap stocks (subject to survivorship bias on historical data).
SECTORS: dict[str, list[str]] = {
    "Banks": ["JPM", "BAC", "WFC", "GS", "MS", "C", "USB", "PNC"],
    "Energy": ["XOM", "CVX", "COP", "SLB", "EOG", "MPC", "VLO", "PSX"],
    "Consumer Staples": ["KO", "PEP", "PG", "CL", "WMT", "COST", "KMB", "MDLZ"],
}

SUB_INDUSTRIES: dict[str, str] = {
    # Banks
    "JPM": "Diversified Money-Center Banks",
    "BAC": "Diversified Money-Center Banks",
    "WFC": "Diversified Money-Center Banks",
    "C": "Diversified Money-Center Banks",
    "GS": "Investment Banking & Capital Markets",
    "MS": "Investment Banking & Capital Markets",
    "USB": "Super-Regional Banks",
    "PNC": "Super-Regional Banks",
    # Energy
    "XOM": "Integrated Oil & Gas Supermajors",
    "CVX": "Integrated Oil & Gas Supermajors",
    "COP": "Upstream Exploration & Production",
    "EOG": "Upstream Exploration & Production",
    "MPC": "Oil Refining & Marketing",
    "VLO": "Oil Refining & Marketing",
    "PSX": "Oil Refining & Marketing",
    "SLB": "Oilfield Equipment & Services",
    # Consumer Staples
    "KO": "Soft Drinks & Beverages",
    "PEP": "Beverages & Packaged Snacks",
    "MDLZ": "Beverages & Packaged Snacks",
    "PG": "Household & Personal Products",
    "CL": "Household & Personal Products",
    "KMB": "Household & Personal Products",
    "WMT": "Staples & Warehouse Retail",
    "COST": "Staples & Warehouse Retail",
}

ALL_TICKERS: list[str] = [t for tickers in SECTORS.values() for t in tickers]

TICKER_TO_SECTOR: dict[str, str] = {
    ticker: sector for sector, tickers in SECTORS.items() for ticker in tickers
}


def get_candidate_pairs(available_tickers: list[str] | pd.Index) -> list[tuple[str, str, str]]:
    """Return (sector, stock_a, stock_b) for every same-sector pair present in the data."""
    available = set(available_tickers)
    pairs: list[tuple[str, str, str]] = []
    for sector, tickers in SECTORS.items():
        present = [t for t in tickers if t in available]
        for stock_a, stock_b in combinations(present, 2):
            pairs.append((sector, stock_a, stock_b))
    return pairs


def load_synthetic_prices(
    csv_path: str | Path = "data/sample/synthetic_daily_bars.csv",
) -> pd.DataFrame:
    """Load the bundled synthetic demo dataset as a clean (date x ticker) Adj Close table.

    Built-in ground truth for learning and testing:
      - JPM & BAC : genuinely cointegrated (mean-reverts with ~15-day half-life)
      - XOM & CVX : cointegrated in the first 65% of days, then breaks regime
      - KO  & PEP : correlated daily returns, but NO cointegration (classic trap!)
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Synthetic sample CSV not found at {path}")

    df = pd.read_csv(path, parse_dates=["date"])
    prices = df.pivot(index="date", columns="ticker", values="adj_close")
    return prices.sort_index().dropna(how="all")


def load_yahoo_prices(
    tickers: list[str] | None = None,
    start: str = "2020-01-01",
    end: str = "2025-12-31",
    cache_path: str | Path | None = "data/raw/yahoo_adj_close_2020_2025.csv",
) -> pd.DataFrame:
    """Download daily Adjusted Close prices from Yahoo Finance with optional local CSV cache.

    Cached files live in `data/raw/` (gitignored) so raw Yahoo data is never committed to Git.
    Automatically merges any newly requested tickers into the local cache if missing.
    """
    symbols = [s.strip().upper() for s in (tickers or ALL_TICKERS)]
    cache = Path(cache_path) if cache_path is not None else None
    cached: pd.DataFrame | None = None

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)

    if cache is not None and cache.exists():
        cached = pd.read_csv(cache, index_col=0, parse_dates=True).sort_index()
        cached.index = pd.to_datetime(cached.index).tz_localize(None)
        missing = [s for s in symbols if s not in cached.columns]
        # Verify cached dates actually span the requested [start, end] window (with a 7-day
        # buffer for weekends/holidays around Jan 1 and Dec 31).
        covers_dates = (
            not cached.empty
            and cached.index.min() <= start_ts + pd.Timedelta(days=7)
            and cached.index.max() >= end_ts - pd.Timedelta(days=7)
        )
        if not missing and covers_dates:
            return cached.loc[start:end, symbols].dropna(how="all")
        to_download = missing if covers_dates else symbols
    else:
        to_download = symbols

    import yfinance as yf  # Imported lazily so offline runs never require yfinance.

    # yfinance `end` is exclusive; add 1 day so `end` (e.g. 2025-12-31) is included.
    yf_end = (pd.Timestamp(end).date() + timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(
        tickers=to_download,
        start=start,
        end=yf_end,
        auto_adjust=False,
        progress=False,
    )
    if raw.empty:
        raise ValueError("Yahoo Finance returned no data. Check internet connection or dates.")

    adj_close = raw["Adj Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Adj Close"]]
    if isinstance(adj_close, pd.Series):
        adj_close = adj_close.to_frame(name=to_download[0])
    elif len(to_download) == 1 and list(adj_close.columns) == ["Adj Close"]:
        adj_close = adj_close.rename(columns={"Adj Close": to_download[0]})

    adj_close.index = pd.to_datetime(adj_close.index).tz_localize(None)
    adj_close = adj_close.sort_index().dropna(axis=1, how="all")

    if cached is not None:
        merged = cached.join(adj_close, how="outer").sort_index()
    else:
        merged = adj_close

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(cache)

    valid_cols = [s for s in symbols if s in merged.columns]
    return merged.loc[start:end, valid_cols].dropna(how="all")


def split_train_test(
    prices: pd.DataFrame,
    *,
    split_date: str | None = None,
    train_ratio: float = 0.60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronologically split prices into (train_prices, test_prices) with zero overlap."""
    prices = prices.sort_index()
    if split_date is not None:
        cutoff = pd.Timestamp(split_date)
        train = prices.loc[prices.index <= cutoff].copy()
        test = prices.loc[prices.index > cutoff].copy()
    else:
        cut_idx = int(len(prices) * train_ratio)
        train = prices.iloc[:cut_idx].copy()
        test = prices.iloc[cut_idx:].copy()

    if train.empty or test.empty:
        raise ValueError("Train/test split produced an empty window. Adjust split_date.")
    return train, test
