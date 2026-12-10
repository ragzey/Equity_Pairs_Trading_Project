"""Unit tests for Agent 1 (Pair Discovery) and Agent 2 (Outlier Risk Assessment)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import requests

from pairs_poc import (
    SECTORS,
    assess_outlier_risks,
    discover_candidate_pairs,
    load_synthetic_prices,
    screen_pairs,
    split_train_test,
)
from pairs_poc.agents import GEMINI_MODEL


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


def test_discover_focus_matching_and_non_positive_limit() -> None:
    prices = load_synthetic_prices()
    train, _ = split_train_test(prices, train_ratio=0.60)
    assert discover_candidate_pairs(train, max_suggestions=0) == []
    assert discover_candidate_pairs(train, max_suggestions=-2) == []

    # Build a synthetic panel containing refiners (VLO, PSX), supermajor (XOM),
    # investment banks (GS, MS), retail (WMT, COST), and beverage (KO).
    dates = pd.bdate_range("2021-01-04", periods=150)
    rng = np.random.default_rng(42)
    base = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=len(dates))))
    panel = pd.DataFrame(
        {
            "XOM": base * np.exp(rng.normal(0.0, 0.02, len(dates))),
            "VLO": base * np.exp(rng.normal(0.0, 0.02, len(dates))),
            "PSX": base * np.exp(rng.normal(0.0, 0.02, len(dates))),
            "JPM": base * np.exp(rng.normal(0.0, 0.02, len(dates))),
            "GS": base * np.exp(rng.normal(0.0, 0.02, len(dates))),
            "MS": base * np.exp(rng.normal(0.0, 0.02, len(dates))),
            "KO": base * np.exp(rng.normal(0.0, 0.02, len(dates))),
            "WMT": base * np.exp(rng.normal(0.0, 0.02, len(dates))),
            "COST": base * np.exp(rng.normal(0.0, 0.02, len(dates))),
        },
        index=dates,
    )
    refiner_picks = discover_candidate_pairs(
        panel, sector_filter="Energy", focus_note="refiners", max_suggestions=1
    )
    assert refiner_picks[0].pair == "VLO/PSX"

    ib_picks = discover_candidate_pairs(
        panel, sector_filter="Banks", focus_note="investment banks", max_suggestions=1
    )
    assert ib_picks[0].pair == "GS/MS"

    retail_picks = discover_candidate_pairs(
        panel, sector_filter="Consumer Staples", focus_note="retail", max_suggestions=1
    )
    assert retail_picks[0].pair == "WMT/COST"


def test_gemini_live_llm_uses_2_5_flash_header_and_skips_null_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prices = load_synthetic_prices()
    train, _ = split_train_test(prices, train_ratio=0.60)
    jpm_bac = screen_pairs(train).set_index("pair").loc["JPM/BAC"]

    captured: list[dict[str, object]] = []

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            # Return null / blank fields to confirm we never turn None into literal "None".
            payload = (
                '{"risks": ['
                '{"title": null, "severity": "HIGH", "detail": null},'
                '{"title": "   ", "severity": "MEDIUM", "detail": "ignored"}'
                "]}"
            )
            return {"candidates": [{"content": {"parts": [{"text": payload}]}}]}

    def fake_post(url: str, **kwargs: object) -> _FakeResp:
        captured.append({"url": url, **kwargs})
        return _FakeResp()

    monkeypatch.setattr(requests, "post", fake_post)

    report = assess_outlier_risks(
        train, jpm_bac, llm_provider="gemini", api_key="test-secret-key"
    )
    assert len(captured) == 1
    assert GEMINI_MODEL in str(captured[0]["url"])
    assert "test-secret-key" not in str(captured[0]["url"])
    headers = captured[0]["headers"]
    assert isinstance(headers, dict)
    assert headers["x-goog-api-key"] == "test-secret-key"
    # Because all LLM risks were blank/null, none should be added and mode must stay Built-in.
    assert report.agent_mode == "Built-in Risk Agent"
    assert all(f.title != "None" and f.detail != "None" for f in report.flags)


def test_outlier_risk_handles_constant_half_negative_beta_and_invalid_inputs() -> None:
    dates = pd.bdate_range("2021-01-04", periods=160)
    rng = np.random.default_rng(11)
    b_prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=len(dates))))
    a_prices = b_prices * np.exp(rng.normal(0.0, 0.015, size=len(dates)))

    # Freeze stock B in the second half — must not crash coint() or fake recent_pval=0.0.
    b_frozen = b_prices.copy()
    b_frozen[80:] = b_frozen[79]
    frozen_df = pd.DataFrame({"JPM": a_prices, "BAC": b_frozen}, index=dates)
    row = {
        "pair": "JPM/BAC",
        "stock_a": "JPM",
        "stock_b": "BAC",
        "sector": "Banks",
        "intercept": 0.0,
        "hedge_ratio": 1.0,
        "spread_mean": 0.0,
        "spread_std": 0.02,
    }
    report = assess_outlier_risks(frozen_df, row)
    assert report.overall_level == "HIGH"
    assert any("Frozen" in f.title or "untestable" in f.title for f in report.flags)

    # Flip stock A inversely to stock B in the second half -> negative recent beta.
    a_flip = a_prices.copy()
    a_flip[80:] = 100.0 * (b_prices[80:] / b_prices[80]) ** (-1.0)
    flip_df = pd.DataFrame({"JPM": a_flip, "BAC": b_prices}, index=dates)
    flip_report = assess_outlier_risks(flip_df, row)
    assert any("Non-positive recent hedge ratio" in f.title for f in flip_report.flags)

    # Invalid inputs (non-positive / inf / empty) must raise ValueError cleanly.
    bad_df = frozen_df.copy()
    bad_df.iloc[5, 0] = np.inf
    with pytest.raises(ValueError, match="Non-finite or non-positive"):
        assess_outlier_risks(bad_df, row)

    empty_df = pd.DataFrame({"JPM": [np.nan] * 5, "BAC": [100.0] * 5}, index=dates[:5])
    with pytest.raises(ValueError, match="No overlapping"):
        assess_outlier_risks(empty_df, row)
