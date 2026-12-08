"""Simple Proof-of-Concept equity pairs trading screener, backtester, and research agents."""

from pairs_poc.agents import (
    PairSuggestion,
    RiskFlag,
    RiskReport,
    assess_outlier_risks,
    discover_candidate_pairs,
)
from pairs_poc.backtest import BacktestConfig, backtest_pair
from pairs_poc.data import (
    SECTORS,
    SUB_INDUSTRIES,
    get_candidate_pairs,
    load_synthetic_prices,
    load_yahoo_prices,
    split_train_test,
)
from pairs_poc.screener import estimate_half_life, screen_pairs

__all__ = [
    "BacktestConfig",
    "PairSuggestion",
    "RiskFlag",
    "RiskReport",
    "SECTORS",
    "SUB_INDUSTRIES",
    "assess_outlier_risks",
    "backtest_pair",
    "discover_candidate_pairs",
    "estimate_half_life",
    "get_candidate_pairs",
    "load_synthetic_prices",
    "load_yahoo_prices",
    "screen_pairs",
    "split_train_test",
]
