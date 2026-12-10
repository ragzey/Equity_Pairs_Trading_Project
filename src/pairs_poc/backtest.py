"""Step 3: Out-of-sample Z-score trading signals, beta-hedged sizing, and fee-aware backtest.

Anti-leakage rules enforced here:
    1. Hedge ratio (alpha, beta) and spread normalizer (mean, std) come ONLY from training data.
    2. Position decisions made at close of day t-1 are held over (t-1 -> t), so day t's signal
       NEVER earns day t's return (enforced by `.shift(1)`).
    3. Both trading fees (one-way bps on leg turnover) and short-borrowing costs (annual bps on
       the short leg) are deducted explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestConfig:
    """Pre-specified paper-trading rules and cost assumptions."""

    entry_z: float = 2.0
    exit_z: float = 0.5
    stop_loss_z: float = 3.5
    max_holding_days: int = 30
    one_way_fee_bps: float = 5.0       # 0.05% per leg whenever we enter or exit
    annual_borrow_bps: float = 50.0    # 0.50%/year short-borrow fee on short notional

    def __post_init__(self) -> None:
        float_fields = (
            self.entry_z,
            self.exit_z,
            self.stop_loss_z,
            self.one_way_fee_bps,
            self.annual_borrow_bps,
        )
        if not all(np.isfinite(val) for val in float_fields):
            raise ValueError("All numeric BacktestConfig parameters must be finite.")
        if not (0.0 <= self.exit_z < self.entry_z < self.stop_loss_z):
            raise ValueError("Thresholds must satisfy 0 <= exit_z < entry_z < stop_loss_z.")
        if (
            isinstance(self.max_holding_days, bool)
            or not isinstance(self.max_holding_days, int)
            or self.max_holding_days < 1
        ):
            raise ValueError("max_holding_days must be an integer >= 1.")
        if self.one_way_fee_bps < 0 or self.annual_borrow_bps < 0:
            raise ValueError("Fee assumptions must be non-negative.")


def _generate_target_positions(
    zscore: pd.Series, config: BacktestConfig
) -> tuple[pd.Series, pd.Series]:
    """Run the simple entry/exit/stop state machine on daily Z-scores."""
    positions = np.zeros(len(zscore), dtype=float)
    events = [""] * len(zscore)

    current_pos = 0.0
    days_held = 0
    # After a stop-loss (or extreme overshoot), wait until |z| <= exit_z before re-entering
    # so we don't repeatedly jump back into a broken pair ("stop-loss whipsaw").
    waiting_for_reset = False

    for i, z in enumerate(zscore.to_numpy()):
        if not np.isfinite(z):
            positions[i] = current_pos
            continue

        if waiting_for_reset:
            if abs(z) <= config.exit_z:
                waiting_for_reset = False
            positions[i] = 0.0
            continue

        if current_pos == 0.0:
            if config.entry_z <= z < config.stop_loss_z:
                current_pos = -1.0  # Spread is too high -> Short A, Buy B
                days_held = 0
                events[i] = "ENTER_SHORT"
            elif -config.stop_loss_z < z <= -config.entry_z:
                current_pos = 1.0   # Spread is too low  -> Buy A, Short B
                days_held = 0
                events[i] = "ENTER_LONG"
        else:
            days_held += 1
            hit_reversion = (current_pos == 1.0 and z >= -config.exit_z) or (
                current_pos == -1.0 and z <= config.exit_z
            )
            # Adverse stop-loss fires when the spread widens further against our position.
            hit_adverse_stop = (current_pos == 1.0 and z <= -config.stop_loss_z) or (
                current_pos == -1.0 and z >= config.stop_loss_z
            )
            hit_time = days_held >= config.max_holding_days

            if hit_adverse_stop:
                current_pos = 0.0
                days_held = 0
                waiting_for_reset = True
                events[i] = "EXIT_STOP_LOSS"
            elif hit_reversion:
                current_pos = 0.0
                days_held = 0
                # If a shock blew straight through zero past stop_loss_z on the opposite side,
                # still wait for the dislocation to calm down before taking a fresh entry.
                if abs(z) >= config.stop_loss_z:
                    waiting_for_reset = True
                events[i] = "EXIT_MEAN_REVERSION"
            elif hit_time:
                current_pos = 0.0
                days_held = 0
                events[i] = "EXIT_MAX_HOLDING"

        positions[i] = current_pos

    return (
        pd.Series(positions, index=zscore.index, name="target_pos"),
        pd.Series(events, index=zscore.index, name="signal_event"),
    )


def _extract_trade_log(daily: pd.DataFrame) -> pd.DataFrame:
    """Summarize each completed round-trip trade from the daily backtest table."""
    trades: list[dict[str, object]] = []
    in_trade = False
    start_idx = 0

    pos_vals = daily["held_pos"].to_numpy()
    dates = daily.index

    for i in range(len(daily)):
        prev_pos = pos_vals[i - 1] if i > 0 else 0.0
        curr_pos = pos_vals[i]

        if not in_trade and curr_pos != 0.0:
            in_trade = True
            start_idx = i
        elif in_trade and (curr_pos == 0.0 or curr_pos != prev_pos):
            end_idx = i - 1
            window = daily.iloc[start_idx : end_idx + 1]
            # Include the closing transaction fee charged on day `i` when exiting to flat.
            close_idx = i if curr_pos == 0.0 else end_idx
            net_slice = daily["net_return"].iloc[start_idx : close_idx + 1]
            eq_before = float(daily["net_equity"].iloc[start_idx - 1]) if start_idx > 0 else 1.0
            eq_after = float(daily["net_equity"].iloc[close_idx])
            exit_event = str(daily["signal_event"].iloc[end_idx]) or "EXIT"
            trades.append(
                {
                    "direction": "LONG_SPREAD" if prev_pos > 0 else "SHORT_SPREAD",
                    "entry_date": dates[start_idx].strftime("%Y-%m-%d"),
                    "exit_date": dates[end_idx].strftime("%Y-%m-%d"),
                    "holding_days": len(window),
                    "entry_z": round(float(daily["zscore"].iloc[max(start_idx - 1, 0)]), 2),
                    "exit_z": round(float(daily["zscore"].iloc[end_idx]), 2),
                    "gross_return": round(float((1.0 + window["gross_return"]).prod() - 1.0), 4),
                    "net_return": round(float((1.0 + net_slice).prod() - 1.0), 4),
                    "equity_change": eq_after - eq_before,
                    "exit_reason": exit_event,
                }
            )
            in_trade = curr_pos != 0.0
            if in_trade:
                start_idx = i

    if in_trade:
        window = daily.iloc[start_idx:]
        curr_pos = pos_vals[-1]
        eq_before = float(daily["net_equity"].iloc[start_idx - 1]) if start_idx > 0 else 1.0
        eq_after = float(daily["net_equity"].iloc[-1])
        last_event = str(daily["signal_event"].iloc[-1])
        exit_reason = last_event if last_event.startswith("EXIT_") else "TEST_WINDOW_END"
        trades.append(
            {
                "direction": "LONG_SPREAD" if curr_pos > 0 else "SHORT_SPREAD",
                "entry_date": dates[start_idx].strftime("%Y-%m-%d"),
                "exit_date": dates[-1].strftime("%Y-%m-%d"),
                "holding_days": len(window),
                "entry_z": round(float(daily["zscore"].iloc[max(start_idx - 1, 0)]), 2),
                "exit_z": round(float(daily["zscore"].iloc[-1]), 2),
                "gross_return": round(float((1.0 + window["gross_return"]).prod() - 1.0), 4),
                "net_return": round(float((1.0 + window["net_return"]).prod() - 1.0), 4),
                "equity_change": eq_after - eq_before,
                "exit_reason": exit_reason,
            }
        )

    return pd.DataFrame(trades)


def _compute_metrics(daily: pd.DataFrame, trades: pd.DataFrame) -> dict[str, float | int]:
    """Compute standard out-of-sample risk and performance metrics."""
    gross_eq = (1.0 + daily["gross_return"]).cumprod()
    net_eq = (1.0 + daily["net_return"]).cumprod()

    def _sharpe(rets: pd.Series) -> float:
        if len(rets) <= 1:
            return 0.0
        std = float(rets.std(ddof=1))
        return float((rets.mean() / std) * np.sqrt(252.0)) if std > 1e-12 else 0.0

    running_max = net_eq.cummax()
    drawdown = (net_eq / running_max) - 1.0

    n_trades = len(trades)
    # Use unrounded equity_change so tiny positive profits are never misclassified as losses.
    win_rate = float((trades["equity_change"] > 0).mean()) if n_trades > 0 else 0.0
    avg_hold = float(trades["holding_days"].mean()) if n_trades > 0 else 0.0
    ann_vol = (
        float(daily["net_return"].std(ddof=1) * np.sqrt(252.0)) if len(daily) > 1 else 0.0
    )

    return {
        "total_gross_return": float(gross_eq.iloc[-1] - 1.0),
        "total_net_return": float(net_eq.iloc[-1] - 1.0),
        "annual_net_vol": round(ann_vol, 4),
        "gross_sharpe": round(_sharpe(daily["gross_return"]), 3),
        "net_sharpe": round(_sharpe(daily["net_return"]), 3),
        "max_drawdown": round(float(drawdown.min()), 4),
        "total_tx_fees": round(float(daily["tx_fee"].sum()), 4),
        "total_borrow_fees": round(float(daily["borrow_fee"].sum()), 4),
        "n_trades": n_trades,
        "win_rate": round(win_rate, 3),
        "avg_holding_days": round(avg_hold, 1),
    }


def backtest_pair(
    test_prices: pd.DataFrame,
    pair_row: pd.Series | dict[str, object],
    config: BacktestConfig | None = None,
) -> dict[str, object]:
    """Run an out-of-sample paper backtest for a single screened pair."""
    cfg = config or BacktestConfig()
    stock_a = str(pair_row["stock_a"])
    stock_b = str(pair_row["stock_b"])
    alpha = float(pair_row["intercept"])
    beta = float(pair_row["hedge_ratio"])
    spread_mean = float(pair_row["spread_mean"])
    spread_std = float(pair_row["spread_std"])

    if not all(np.isfinite(v) for v in (alpha, beta, spread_mean, spread_std)):
        raise ValueError("All frozen training parameters (alpha, beta, mean, std) must be finite.")
    if spread_std <= 0:
        raise ValueError("spread_std must be strictly positive.")

    df = test_prices[[stock_a, stock_b]].dropna().sort_index().copy()
    if df.empty:
        raise ValueError(f"No overlapping test-period prices available for {stock_a}/{stock_b}.")
    vals = df.to_numpy(dtype=float)
    if not (np.isfinite(vals).all() and (vals > 0).all()):
        raise ValueError(
            f"Non-finite or non-positive prices found for {stock_a}/{stock_b} in test_prices."
        )
    log_a = np.log(df[stock_a])
    log_b = np.log(df[stock_b])

    # 1) Frozen-parameter spread and Z-score on unseen test prices
    spread = log_a - (alpha + beta * log_b)
    zscore = (spread - spread_mean) / spread_std

    # 2) Generate signals at close of day t, then lag by 1 day for realistic execution
    target_pos, signal_event = _generate_target_positions(zscore, cfg)
    held_pos = target_pos.shift(1).fillna(0.0)

    # 3) Beta-hedged leg weights normalized to 1.0x gross exposure (|w_a| + |w_b| = 1)
    scale = 1.0 + abs(beta)
    w_a = held_pos * (1.0 / scale)
    w_b = -held_pos * (beta / scale)

    # 4) Daily gross returns (using Adj Close, which includes dividends and splits)
    ret_a = df[stock_a].pct_change().fillna(0.0)
    ret_b = df[stock_b].pct_change().fillna(0.0)
    gross_return = w_a * ret_a + w_b * ret_b

    # 5) Explicit trading fees (on weight changes) and daily short-borrow fee (on short leg)
    turnover = w_a.diff().abs().fillna(w_a.abs()) + w_b.diff().abs().fillna(w_b.abs())
    # If an active trade triggers an EXIT_* on the final bar, charge its closing turnover fee.
    if held_pos.iloc[-1] != 0.0 and str(signal_event.iloc[-1]).startswith("EXIT_"):
        closing_turnover = abs(float(w_a.iloc[-1])) + abs(float(w_b.iloc[-1]))
        turnover.iloc[-1] = float(turnover.iloc[-1]) + closing_turnover

    tx_fee = turnover * (cfg.one_way_fee_bps / 10_000.0)

    short_notional = np.maximum(-w_a, 0.0) + np.maximum(-w_b, 0.0)
    borrow_fee = short_notional * (cfg.annual_borrow_bps / (10_000.0 * 252.0))

    net_return = gross_return - tx_fee - borrow_fee

    daily = pd.DataFrame(
        {
            "price_a": df[stock_a],
            "price_b": df[stock_b],
            "spread": spread,
            "zscore": zscore,
            "target_pos": target_pos,
            "held_pos": held_pos,
            "signal_event": signal_event,
            "w_a": w_a,
            "w_b": w_b,
            "gross_return": gross_return,
            "tx_fee": tx_fee,
            "borrow_fee": borrow_fee,
            "net_return": net_return,
            "gross_equity": (1.0 + gross_return).cumprod(),
            "net_equity": (1.0 + net_return).cumprod(),
        },
        index=df.index,
    )

    trades = _extract_trade_log(daily)
    metrics = _compute_metrics(daily, trades)
    return {
        "pair": f"{stock_a}/{stock_b}",
        "daily": daily,
        "trades": trades,
        "metrics": metrics,
    }
