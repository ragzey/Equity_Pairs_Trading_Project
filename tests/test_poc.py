"""Unit and regression tests for data loading, cointegration screening, and backtesting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pairs_poc import (
    BacktestConfig,
    backtest_pair,
    estimate_half_life,
    load_synthetic_prices,
    load_yahoo_prices,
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


def test_backtest_config_validation_and_single_day_safety() -> None:
    with pytest.raises(ValueError, match="Thresholds"):
        BacktestConfig(entry_z=3.5, stop_loss_z=2.0)
    with pytest.raises(ValueError, match="max_holding_days"):
        BacktestConfig(max_holding_days=0)
    with pytest.raises(ValueError, match="non-negative"):
        BacktestConfig(one_way_fee_bps=-1.0)

    # Single-day test slice should not produce NaN annual_net_vol or crash.
    one_day = pd.DataFrame(
        {"A": [100.0], "B": [100.0]}, index=pd.bdate_range("2025-01-02", periods=1)
    )
    pair_row = {
        "stock_a": "A",
        "stock_b": "B",
        "intercept": 0.0,
        "hedge_ratio": 1.0,
        "spread_mean": 0.0,
        "spread_std": 0.02,
    }
    res = backtest_pair(one_day, pair_row)
    assert np.isfinite(res["metrics"]["annual_net_vol"])
    assert res["metrics"]["annual_net_vol"] == 0.0


def test_profitable_overshoot_triggers_reset_guard() -> None:
    dates = pd.bdate_range("2025-01-02", periods=6)
    # Day 0: flat; Day 1: A drops -5% (z~-2.5 -> ENTER_LONG);
    # Day 2: A violently jumps to +9% (z~+4.3 -> profitable overshoot past +stop_loss_z);
    # Day 3: A pulls back to +6% (z~+2.9, inside entry band -> MUST stay flat until reset!).
    price_a = np.array([100.0, 95.0, 109.0, 106.0, 106.0, 100.0])
    price_b = np.array([100.0] * 6)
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
    assert res["metrics"]["n_trades"] == 1
    assert res["trades"].iloc[0]["exit_reason"] == "EXIT_MEAN_REVERSION"
    assert res["daily"]["target_pos"].iloc[3] == 0.0


def test_yahoo_cache_expansion_merges_safely_and_deduplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_csv = tmp_path / "cache.csv"
    narrow_dates = pd.bdate_range("2022-01-03", periods=5)
    pd.DataFrame({"JPM": 150.0, "BAC": 40.0}, index=narrow_dates).to_csv(cache_csv)

    wide_dates = pd.bdate_range("2020-01-02", "2025-12-31", freq="B")
    cols = pd.MultiIndex.from_product([["Adj Close"], ["JPM", "BAC"]])
    fake_raw = pd.DataFrame(
        np.column_stack([np.full(len(wide_dates), 160.0), np.full(len(wide_dates), 42.0)]),
        index=wide_dates,
        columns=cols,
    )

    import yfinance as yf

    monkeypatch.setattr(yf, "download", lambda **kwargs: fake_raw)

    # Duplicate ticker + wider date range than cache must merge cleanly without overlap crash.
    df = load_yahoo_prices(
        tickers=["JPM", "JPM", "BAC"],
        start="2020-01-01",
        end="2025-12-31",
        cache_path=cache_csv,
    )
    assert list(df.columns) == ["JPM", "BAC"]
    assert df.index.min() <= pd.Timestamp("2020-01-05")
    assert df.index.max() >= pd.Timestamp("2025-12-29")


def test_yahoo_loader_validates_inputs_and_recovers_corrupt_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prices = load_synthetic_prices()
    with pytest.raises(ValueError, match="between 0 and 1"):
        split_train_test(prices, train_ratio=0.0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        split_train_test(prices, train_ratio=1.0)

    with pytest.raises(ValueError, match="non-empty"):
        load_yahoo_prices(tickers=[], cache_path=tmp_path / "c.csv")
    with pytest.raises(ValueError, match="non-empty"):
        load_yahoo_prices(tickers=["   "], cache_path=tmp_path / "c.csv")
    with pytest.raises(ValueError, match="must be <="):
        load_yahoo_prices(
            tickers=["JPM"],
            start="2025-01-01",
            end="2024-01-01",
            cache_path=tmp_path / "c.csv",
        )

    # 0-byte corrupt cache file must recover via fresh download instead of crashing.
    corrupt_csv = tmp_path / "corrupt.csv"
    corrupt_csv.write_text("", encoding="utf-8")
    dates = pd.bdate_range("2024-01-02", "2024-06-28", freq="B")
    good_raw = pd.DataFrame(
        {"Adj Close": np.full(len(dates), 150.0)},
        index=dates,
    )
    import yfinance as yf

    monkeypatch.setattr(yf, "download", lambda **kwargs: good_raw)
    recovered = load_yahoo_prices(
        tickers=["JPM"], start="2024-01-01", end="2024-06-30", cache_path=corrupt_csv
    )
    assert list(recovered.columns) == ["JPM"]
    assert len(recovered) == len(dates)

    # All-NaN download must raise ValueError and leave existing valid cache intact.
    before_bytes = corrupt_csv.read_bytes()
    bad_raw = pd.DataFrame({"Adj Close": np.full(len(dates), np.nan)}, index=dates)
    monkeypatch.setattr(yf, "download", lambda **kwargs: bad_raw)
    with pytest.raises(ValueError, match="empty/NaN"):
        load_yahoo_prices(
            tickers=["BAC"], start="2024-01-01", end="2024-06-30", cache_path=corrupt_csv
        )
    assert corrupt_csv.read_bytes() == before_bytes


def test_yahoo_cache_replaces_full_span_without_split_splice_and_checks_per_ticker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_csv = tmp_path / "split_cache.csv"
    full_dates = pd.bdate_range("2020-01-02", "2025-12-31", freq="B")
    late_dates = pd.bdate_range("2022-01-03", "2025-12-31", freq="B")

    # JPM covers full 2020-2025, while BAC only covers 2022-2025 (partial per-ticker coverage!).
    cached = pd.DataFrame(index=full_dates, dtype=float)
    cached["JPM"] = 180.0
    cached.loc[late_dates, "BAC"] = 300.0  # Pre-split basis on 2022-2025
    cached.to_csv(cache_csv)

    download_calls: list[dict[str, object]] = []

    def fake_download(**kwargs: object) -> pd.DataFrame:
        download_calls.append(kwargs)
        # Simulate a 3:1 post-split Adjusted Close series for BAC over the entire 2020-2025 span.
        return pd.DataFrame({"Adj Close": np.full(len(full_dates), 100.0)}, index=full_dates)

    import yfinance as yf

    monkeypatch.setattr(yf, "download", fake_download)

    out = load_yahoo_prices(
        tickers=["JPM", "BAC"],
        start="2020-01-01",
        end="2025-12-31",
        cache_path=cache_csv,
    )
    # Only BAC needed re-downloading (per-ticker coverage check), over the full span.
    assert len(download_calls) == 1
    assert download_calls[0]["tickers"] == ["BAC"]
    # BAC must be uniformly 100.0 with zero spliced 100 -> 300 corporate-action jump.
    np.testing.assert_allclose(out["BAC"].to_numpy(), 100.0, atol=1e-12)
    np.testing.assert_allclose(out["JPM"].to_numpy(), 180.0, atol=1e-12)


def test_screener_rejects_constant_leg_and_validates_candidate_prices() -> None:
    dates = pd.bdate_range("2022-01-03", periods=120)
    rng = np.random.default_rng(7)
    moving = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=len(dates))))
    constant = np.full(len(dates), 50.0)

    # Constant leg (BAC) + unrelated bad column ("JUNK" <= 0) must not crash or pass BAC.
    df = pd.DataFrame(
        {
            "JPM": moving,
            "BAC": constant,
            "XOM": moving,
            "CVX": moving * 2.0,  # Exact collinear spread (zero variance)
            "JUNK": -5.0,
        },
        index=dates,
    )
    screened = screen_pairs(df).set_index("pair")
    assert bool(screened.loc["JPM/BAC", "passed"]) is False
    assert screened.loc["JPM/BAC", "eg_pvalue"] == 1.0
    assert "constant price" in str(screened.loc["JPM/BAC", "reason"])

    assert bool(screened.loc["XOM/CVX", "passed"]) is False
    assert np.isinf(estimate_half_life(pd.Series([1.0] * 30)))

    # Non-finite price in a candidate ticker must raise ValueError.
    bad_df = df[["JPM", "BAC"]].copy()
    bad_df.iloc[10, 0] = np.inf
    with pytest.raises(ValueError, match="finite and strictly positive"):
        screen_pairs(bad_df)


def test_backtest_config_rejects_non_finite_and_bool_and_non_finite_prices() -> None:
    with pytest.raises(ValueError, match="finite"):
        BacktestConfig(entry_z=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        BacktestConfig(one_way_fee_bps=float("inf"))
    with pytest.raises(ValueError, match="integer >= 1"):
        BacktestConfig(max_holding_days=True)
    with pytest.raises(ValueError, match="integer >= 1"):
        BacktestConfig(max_holding_days=10.5)  # type: ignore[arg-type]

    dates = pd.bdate_range("2025-01-02", periods=5)
    bad_prices = pd.DataFrame({"A": [100.0, np.inf, 100.0, 100.0, 100.0], "B": [100.0] * 5}, dates)
    pair_row = {
        "stock_a": "A",
        "stock_b": "B",
        "intercept": 0.0,
        "hedge_ratio": 1.0,
        "spread_mean": 0.0,
        "spread_std": 0.02,
    }
    with pytest.raises(ValueError, match="Non-finite or non-positive"):
        backtest_pair(bad_prices, pair_row)


def test_last_day_exit_charges_closing_fee_and_preserves_exit_reason() -> None:
    dates = pd.bdate_range("2025-01-02", periods=5)
    # Day 0: flat; Day 1: A jumps +5% (z~+2.44 -> ENTER_SHORT); Days 2-3: still wide;
    # Day 4 (FINAL day): A snaps back to 100 (z=0 -> EXIT_MEAN_REVERSION).
    price_a = np.array([100.0, 105.0, 104.0, 103.0, 100.0])
    price_b = np.array([100.0] * 5)
    test_prices = pd.DataFrame({"A": price_a, "B": price_b}, index=dates)
    pair_row = {
        "stock_a": "A",
        "stock_b": "B",
        "intercept": 0.0,
        "hedge_ratio": 1.0,
        "spread_mean": 0.0,
        "spread_std": 0.02,
    }
    res = backtest_pair(
        test_prices, pair_row, BacktestConfig(one_way_fee_bps=10.0, annual_borrow_bps=0.0)
    )
    daily = res["daily"]
    trades = res["trades"]

    # Closing turnover fee (10 bps on 100% gross = 0.001) must be charged on the final day!
    assert daily["signal_event"].iloc[-1] == "EXIT_MEAN_REVERSION"
    np.testing.assert_allclose(daily["tx_fee"].iloc[-1], 0.001, atol=1e-12)
    assert len(trades) == 1
    assert trades.iloc[0]["exit_reason"] == "EXIT_MEAN_REVERSION"
    np.testing.assert_allclose(
        float(trades["equity_change"].sum()),
        float(daily["net_equity"].iloc[-1] - 1.0),
        atol=1e-12,
    )


def test_win_rate_uses_unrounded_equity_change() -> None:
    dates = pd.bdate_range("2025-01-02", periods=4)
    # Day 1 enters short at A=100.005 (z ~ +2.50 with spread_std=0.00002),
    # Day 2 reverts to A=100.0005 (z ~ +0.25 <= 0.5) -> tiny profit (~+2.25e-5) with 0 fees.
    price_a = np.array([100.0, 100.005, 100.0005, 100.0])
    price_b = np.array([100.0] * 4)
    test_prices = pd.DataFrame({"A": price_a, "B": price_b}, index=dates)
    pair_row = {
        "stock_a": "A",
        "stock_b": "B",
        "intercept": 0.0,
        "hedge_ratio": 1.0,
        "spread_mean": 0.0,
        "spread_std": 0.00002,
    }
    res = backtest_pair(
        test_prices, pair_row, BacktestConfig(one_way_fee_bps=0.0, annual_borrow_bps=0.0)
    )
    assert len(res["trades"]) == 1
    eq_change = float(res["trades"].iloc[0]["equity_change"])
    assert 0.0 < eq_change < 5e-5  # Would round to 0.0000 at 4 decimals!
    assert res["metrics"]["win_rate"] == 1.0
