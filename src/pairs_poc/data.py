"""Step 1: Load clean daily Adjusted Close prices and build same-sector candidate pairs.

Why Adjusted Close?
    Adjusted Close already accounts for stock splits and dividends, so a 2-for-1 split
    or quarterly dividend does not create a fake price jump in the spread.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import pandas as pd

# 12 liquid, well-known U.S. stocks across 3 sectors -> 3 * C(4, 2) = 18 same-sector pairs.
# Note: These are surviving large-cap stocks (subject to survivorship bias on historical data).
SECTORS: dict[str, list[str]] = {
    "Banks": ["JPM", "BAC", "WFC", "GS"],
    "Energy": ["XOM", "CVX", "COP", "SLB"],
    "Consumer Staples": ["KO", "PEP", "PG", "CL"],
}

ALL_TICKERS: list[str] = [t for tickers in SECTORS.values() for t in tickers]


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
    start: str = "2018-01-01",
    end: str = "2024-12-31",
    cache_path: str | Path | None = "data/raw/yahoo_adj_close.csv",
) -> pd.DataFrame:
    """Download daily Adjusted Close prices from Yahoo Finance with optional local CSV cache.

    Cached files live in `data/raw/` (gitignored) so raw Yahoo data is never committed to Git.
    """
    symbols = tickers or ALL_TICKERS
    cache = Path(cache_path) if cache_path is not None else None

    if cache is not None and cache.exists():
        cached = pd.read_csv(cache, index_col=0, parse_dates=True)
        if set(symbols).issubset(cached.columns):
            return cached.loc[start:end, symbols].dropna(how="all")

    import yfinance as yf  # Imported lazily so offline runs never require yfinance.

    raw = yf.download(
        tickers=symbols,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
    )
    if raw.empty:
        raise ValueError("Yahoo Finance returned no data. Check internet connection or dates.")

    # Extract the 'Adj Close' slice cleanly for both multi- and single-ticker downloads.
    adj_close = raw["Adj Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Adj Close"]]
    if isinstance(adj_close, pd.Series):
        adj_close = adj_close.to_frame(name=symbols[0])

    adj_close.index = pd.to_datetime(adj_close.index).tz_localize(None)
    adj_close = adj_close.sort_index().dropna(axis=1, how="all")

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        adj_close.to_csv(cache)

    return adj_close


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
