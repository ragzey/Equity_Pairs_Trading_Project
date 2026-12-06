"""Simple Proof-of-Concept equity pairs trading screener and backtester."""

from pairs_poc.backtest import BacktestConfig, backtest_pair
from pairs_poc.data import (
    SECTORS,
    get_candidate_pairs,
    load_synthetic_prices,
    load_yahoo_prices,
    split_train_test,
)
from pairs_poc.screener import estimate_half_life, screen_pairs

__all__ = [
    "BacktestConfig",
    "SECTORS",
    "backtest_pair",
    "estimate_half_life",
    "get_candidate_pairs",
    "load_synthetic_prices",
    "load_yahoo_prices",
    "screen_pairs",
    "split_train_test",
]
