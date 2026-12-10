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


def _ticker_covers_range(
    series: pd.Series, start_ts: pd.Timestamp, end_ts: pd.Timestamp
) -> bool:
    """Check whether a cached ticker's non-null bars span [start_ts, end_ts] (7d holiday buffer)."""
    valid = series.dropna()
    if valid.empty:
        return False
    return bool(
        valid.index.min() <= start_ts + timedelta(days=7)
        and valid.index.max() >= end_ts - timedelta(days=7)
    )


def load_yahoo_prices(
    tickers: list[str] | None = None,
    start: str = "2020-01-01",
    end: str = "2025-12-31",
    cache_path: str | Path | None = "data/raw/yahoo_adj_close_2020_2025.csv",
) -> pd.DataFrame:
    """Download daily Adjusted Close prices from Yahoo Finance with safe local CSV caching.

    Cached files live in `data/raw/` (gitignored) so raw Yahoo data is never committed to Git.
    Whenever a ticker needs a wider date window than cached, its full span is re-downloaded on
    a single split/dividend adjustment basis so Adj Close never splices across corporate actions.
    """
    raw_symbols = ALL_TICKERS if tickers is None else tickers
    symbols = list(dict.fromkeys(s.strip().upper() for s in raw_symbols if str(s).strip()))
    if not symbols:
        raise ValueError("At least one non-empty ticker symbol must be provided.")

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if start_ts > end_ts:
        raise ValueError(f"start ({start}) must be <= end ({end}).")

    cache = Path(cache_path) if cache_path is not None else None
    cached: pd.DataFrame | None = None

    if cache is not None and cache.exists():
        try:
            loaded = pd.read_csv(cache, index_col=0, parse_dates=True).sort_index()
            loaded.index = pd.to_datetime(loaded.index).tz_localize(None)
            if not loaded.empty and len(loaded.columns) > 0:
                cached = loaded
        except (pd.errors.EmptyDataError, ValueError):
            cached = None

    if cached is not None:
        needs_download = [
            s
            for s in symbols
            if s not in cached.columns or not _ticker_covers_range(cached[s], start_ts, end_ts)
        ]
        if not needs_download:
            return cached.loc[start:end, symbols].dropna(how="all")
        # Download over the full union span for any refreshed ticker so its entire Adj Close
        # series uses one consistent corporate-action basis (never splicing across splits!).
        dl_start = min(start_ts, cached.index.min()).strftime("%Y-%m-%d")
        dl_end_ts = max(end_ts, cached.index.max())
        to_download = needs_download
    else:
        dl_start = start_ts.strftime("%Y-%m-%d")
        dl_end_ts = end_ts
        to_download = symbols

    import yfinance as yf  # Imported lazily so offline runs never require yfinance.

    # yfinance `end` is exclusive; add 1 day so `dl_end_ts` (e.g. 2025-12-31) is included.
    yf_end = (dl_end_ts.date() + timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(
        tickers=to_download,
        start=dl_start,
        end=yf_end,
        auto_adjust=False,
        progress=False,
    )
    if raw is None or raw.empty:
        raise ValueError("Yahoo Finance returned no data. Check internet connection or dates.")

    adj_close = raw["Adj Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Adj Close"]]
    if isinstance(adj_close, pd.Series):
        adj_close = adj_close.to_frame(name=to_download[0])
    elif len(to_download) == 1 and list(adj_close.columns) == ["Adj Close"]:
        adj_close = adj_close.rename(columns={"Adj Close": to_download[0]})

    adj_close.index = pd.to_datetime(adj_close.index).tz_localize(None)
    adj_close = adj_close.sort_index().dropna(axis=1, how="all")
    if adj_close.empty or len(adj_close.columns) == 0:
        raise ValueError(f"Yahoo Finance returned only empty/NaN columns for {to_download}.")

    if cached is not None:
        # Replace refreshed columns cleanly (no split/dividend splicing!) while keeping untouched
        # cached tickers intact.
        kept = cached.drop(columns=[c for c in adj_close.columns if c in cached.columns])
        merged = kept.join(adj_close, how="outer").sort_index() if not kept.empty else adj_close
    else:
        merged = adj_close

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(cache)

    valid_cols = [s for s in symbols if s in merged.columns]
    if not valid_cols:
        raise ValueError(f"No valid price columns available for requested tickers: {symbols}.")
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
        if not (0.0 < train_ratio < 1.0):
            raise ValueError("train_ratio must be strictly between 0 and 1.")
        cut_idx = int(len(prices) * train_ratio)
        train = prices.iloc[:cut_idx].copy()
        test = prices.iloc[cut_idx:].copy()

    if train.empty or test.empty:
        raise ValueError("Train/test split produced an empty window. Adjust split_date.")
    return train, test
