"""Unit tests for Agent 1 (Pair Discovery) and Agent 2 (Outlier Risk Assessment)."""

from __future__ import annotations

import numpy as np

from pairs_poc import (
    SECTORS,
    assess_outlier_risks,
    discover_candidate_pairs,
    load_synthetic_prices,
    screen_pairs,
    split_train_test,
)


def test_pair_discovery_stays_within_three_industries() -> None:
    prices = load_synthetic_prices()
    train, _ = split_train_test(prices, train_ratio=0.60)

    suggestions = discover_candidate_pairs(train, max_suggestions=5)
    assert len(suggestions) == 3  # 3 same-sector pairs in the 6-ticker synthetic file

    for sug in suggestions:
        assert sug.sector in SECTORS
        assert sug.stock_a in SECTORS[sug.sector]
        assert sug.stock_b in SECTORS[sug.sector]
        assert len(sug.thesis) > 10

    energy_only = discover_candidate_pairs(train, sector_filter="Energy", max_suggestions=5)
    assert len(energy_only) == 1
    assert energy_only[0].pair == "XOM/CVX"


def test_outlier_risk_agent_flags_injected_shocks_and_drift() -> None:
    prices = load_synthetic_prices()
    train, _ = split_train_test(prices, train_ratio=0.60)
    jpm_bac = screen_pairs(train).set_index("pair").loc["JPM/BAC"]

    clean_risk = assess_outlier_risks(train, jpm_bac)

    # Inject multiple extreme single-day spread shocks and a hedge-ratio shift into training.
    shocked = train.copy()
    shocked.iloc[300:, shocked.columns.get_loc("JPM")] *= np.linspace(1.0, 1.8, len(shocked) - 300)
    for idx in (120, 220, 350, 420):
        shocked.iloc[idx, shocked.columns.get_loc("JPM")] *= 1.35

    shocked_row = screen_pairs(shocked).set_index("pair").loc["JPM/BAC"]
    shocked_risk = assess_outlier_risks(shocked, shocked_row)

    categories = {f.category for f in shocked_risk.flags}
    assert "Tail / Shock Risk" in categories
    assert shocked_risk.risk_score > clean_risk.risk_score
    assert shocked_risk.overall_level in ("MEDIUM", "HIGH")


def test_outlier_risk_agent_has_zero_future_leakage() -> None:
    prices = load_synthetic_prices()
    train_a, _ = split_train_test(prices, train_ratio=0.60)
    row_a = screen_pairs(train_a).set_index("pair").loc["JPM/BAC"]
    risk_a = assess_outlier_risks(train_a, row_a)

    # Corrupt every future price in the test split by 50x.
    corrupted = prices.copy()
    cut_idx = int(len(prices) * 0.60)
    corrupted.iloc[cut_idx:] *= 50.0
    train_b, _ = split_train_test(corrupted, train_ratio=0.60)
    row_b = screen_pairs(train_b).set_index("pair").loc["JPM/BAC"]
    risk_b = assess_outlier_risks(train_b, row_b)

    assert risk_a == risk_b
