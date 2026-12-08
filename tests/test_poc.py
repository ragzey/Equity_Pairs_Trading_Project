"""Simple, readable unit tests verifying the 4 core guarantees of the Pairs Trading PoC."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pairs_poc import (
    BacktestConfig,
    backtest_pair,
    estimate_half_life,
    load_synthetic_prices,
    screen_pairs,
    split_train_test,
)


def test_screener_finds_real_pair_and_rejects_correlated_trap() -> None:
    prices = load_synthetic_prices()
    train, _ = split_train_test(prices, train_ratio=0.60)
    screened = screen_pairs(train).set_index("pair")

    # JPM/BAC is genuinely cointegrated in the synthetic dataset (true beta=0.85, HL~15d).
    assert bool(screened.loc["JPM/BAC", "passed"]) is True
    assert screened.loc["JPM/BAC", "eg_pvalue"] < 0.05
    assert 0.5 <= screened.loc["JPM/BAC", "hedge_ratio"] <= 1.2

    # KO/PEP has high daily return correlation (~0.6-0.7) but NO cointegration.
    assert screened.loc["KO/PEP", "return_corr"] > 0.4
    assert bool(screened.loc["KO/PEP", "passed"]) is False


def test_screener_has_no_future_leakage() -> None:
    prices = load_synthetic_prices()
    train_a, _ = split_train_test(prices, train_ratio=0.60)
    res_a = screen_pairs(train_a)

    # Heavily corrupt every price in the test period (last 40% of rows).
    corrupted = prices.copy()
    cut_idx = int(len(prices) * 0.60)
    corrupted.iloc[cut_idx:] *= 50.0
    train_b, _ = split_train_test(corrupted, train_ratio=0.60)
    res_b = screen_pairs(train_b)

    pd.testing.assert_frame_equal(res_a, res_b)


def test_backtest_enforces_next_day_execution_lag() -> None:
    dates = pd.bdate_range("2023-01-02", periods=10)
    # Constant stock B = 100; stock A stays at 100 then jumps +10% on day 5.
    price_a = np.array([100.0] * 5 + [110.0, 108.0, 102.0, 100.0, 100.0])
    price_b = np.array([100.0] * 10)
    test_prices = pd.DataFrame({"A": price_a, "B": price_b}, index=dates)

    # Frozen params: log(A) = 0 + 1.0 * log(B), mean=0, std=0.02 -> +10% jump gives z ~ +4.8
    pair_row = {
        "stock_a": "A",
        "stock_b": "B",
        "intercept": 0.0,
        "hedge_ratio": 1.0,
        "spread_mean": 0.0,
        "spread_std": 0.02,
    }
    cfg = BacktestConfig(entry_z=2.0, exit_z=0.5, stop_loss_z=10.0)
    daily = backtest_pair(test_prices, pair_row, cfg)["daily"]

    # Day 5 triggers ENTER_SHORT at close, so held_pos on Day 5 MUST still be 0 (no cheating!).
    assert daily["signal_event"].iloc[5] == "ENTER_SHORT"
    assert daily["target_pos"].iloc[5] == -1.0
    assert daily["held_pos"].iloc[5] == 0.0
    assert daily["gross_return"].iloc[5] == 0.0

    # Day 6 holds the short spread (-1) and profits when stock A drops from 110 -> 108.
    assert daily["held_pos"].iloc[6] == -1.0
    assert daily["gross_return"].iloc[6] > 0.0


def test_backtest_fee_accounting_is_exact() -> None:
    prices = load_synthetic_prices()
    train, test = split_train_test(prices, train_ratio=0.60)
    jpm_bac = screen_pairs(train).set_index("pair").loc["JPM/BAC"]

    # Zero-fee run must match gross return identically.
    zero_res = backtest_pair(
        test, jpm_bac, BacktestConfig(one_way_fee_bps=0.0, annual_borrow_bps=0.0)
    )
    zero_daily = zero_res["daily"]
    np.testing.assert_allclose(zero_daily["net_return"], zero_daily["gross_return"], atol=1e-12)

    # Standard fee run must satisfy net == gross - tx_fee - borrow_fee every single day.
    fee_res = backtest_pair(
        test, jpm_bac, BacktestConfig(one_way_fee_bps=5.0, annual_borrow_bps=50.0)
    )
    fee_daily = fee_res["daily"]
    expected_net = fee_daily["gross_return"] - fee_daily["tx_fee"] - fee_daily["borrow_fee"]
    np.testing.assert_allclose(fee_daily["net_return"], expected_net, atol=1e-12)
    assert fee_res["metrics"]["n_trades"] > 0
    assert fee_res["metrics"]["total_net_return"] < fee_res["metrics"]["total_gross_return"]


def test_stop_loss_does_not_whipsaw_reenter() -> None:
    dates = pd.bdate_range("2023-01-02", periods=8)
    # Spread widens to z ~ +2.5 (enter short), then blows past stop_loss (z ~ +4.8) and stays wide.
    price_a = np.array([100.0, 105.0, 110.0, 109.0, 108.0, 107.0, 106.0, 105.0])
    price_b = np.array([100.0] * 8)
    test_prices = pd.DataFrame({"A": price_a, "B": price_b}, index=dates)
    pair_row = {
        "stock_a": "A",
        "stock_b": "B",
        "intercept": 0.0,
        "hedge_ratio": 1.0,
        "spread_mean": 0.0,
        "spread_std": 0.02,
    }
    res = backtest_pair(test_prices, pair_row, BacktestConfig(entry_z=2.0, stop_loss_z=3.5))
    # Should enter once, stop out once, and stay flat until z resets inside +/- 0.5.
    assert res["metrics"]["n_trades"] == 1
    assert res["trades"].iloc[0]["exit_reason"] == "EXIT_STOP_LOSS"


def test_half_life_handles_internal_nans_and_trade_equity_reconciles() -> None:
    # Regression test 1: internal NaN in spread must not crash estimate_half_life.
    s = pd.Series([0.10, 0.08, np.nan, 0.05, 0.03, 0.02, 0.01, -0.01, -0.005, 0.0, 0.02, 0.01, 0.0])
    hl = estimate_half_life(s)
    assert hl > 0

    # Regression test 2: sum of per-trade equity_change must reconcile to total net equity gain.
    prices = load_synthetic_prices()
    train, test = split_train_test(prices, train_ratio=0.60)
    jpm_bac = screen_pairs(train).set_index("pair").loc["JPM/BAC"]
    res = backtest_pair(test, jpm_bac)
    total_gain = float(res["daily"]["net_equity"].iloc[-1] - 1.0)
    summed_trade_gains = float(res["trades"]["equity_change"].sum())
    np.testing.assert_allclose(summed_trade_gains, total_gain, atol=1e-12)
