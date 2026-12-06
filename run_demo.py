"""Step 4: One-command Proof-of-Concept runner and Plotly chart builders.

Usage:
    python run_demo.py --source synthetic
    python run_demo.py --source yahoo
"""

from __future__ import annotations

import argparse
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pairs_poc import (
    BacktestConfig,
    backtest_pair,
    load_synthetic_prices,
    load_yahoo_prices,
    screen_pairs,
    split_train_test,
)


def plot_pair_signals(result: dict[str, object], config: BacktestConfig) -> go.Figure:
    """Plot the out-of-sample Z-score with entry/exit bands and trade markers."""
    daily = result["daily"]
    pair = str(result["pair"])

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.45, 0.55],
        subplot_titles=(f"{pair} — Rebased Test Prices (Start = 1.0)", "Out-of-Sample Z-Score"),
    )

    norm_a = daily["price_a"] / daily["price_a"].iloc[0]
    norm_b = daily["price_b"] / daily["price_b"].iloc[0]
    stock_a, stock_b = pair.split("/")

    fig.add_trace(go.Scatter(x=daily.index, y=norm_a, name=stock_a), row=1, col=1)
    fig.add_trace(go.Scatter(x=daily.index, y=norm_b, name=stock_b), row=1, col=1)

    fig.add_trace(
        go.Scatter(x=daily.index, y=daily["zscore"], name="Z-score", line={"color": "#1f77b4"}),
        row=2,
        col=1,
    )

    # Threshold guide lines
    for level, color, dash in (
        (config.entry_z, "red", "dash"),
        (-config.entry_z, "green", "dash"),
        (config.exit_z, "gray", "dot"),
        (-config.exit_z, "gray", "dot"),
        (config.stop_loss_z, "darkred", "dot"),
        (-config.stop_loss_z, "darkred", "dot"),
    ):
        fig.add_hline(y=level, line_color=color, line_dash=dash, line_width=1, row=2, col=1)

    # Mark entry and exit signals directly on the Z-score line
    long_entries = daily.loc[daily["signal_event"] == "ENTER_LONG"]
    short_entries = daily.loc[daily["signal_event"] == "ENTER_SHORT"]
    exits = daily.loc[daily["signal_event"].str.startswith("EXIT_")]

    fig.add_trace(
        go.Scatter(
            x=long_entries.index,
            y=long_entries["zscore"],
            mode="markers",
            name="Enter Long Spread",
            marker={"color": "green", "size": 9, "symbol": "triangle-up"},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=short_entries.index,
            y=short_entries["zscore"],
            mode="markers",
            name="Enter Short Spread",
            marker={"color": "red", "size": 9, "symbol": "triangle-down"},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=exits.index,
            y=exits["zscore"],
            mode="markers",
            name="Exit Trade",
            marker={"color": "black", "size": 7, "symbol": "x"},
        ),
        row=2,
        col=1,
    )

    fig.update_layout(height=620, template="plotly_white", hovermode="x unified")
    return fig


def plot_equity_and_drawdown(result: dict[str, object]) -> go.Figure:
    """Plot Gross vs. Net equity curves and Net drawdown."""
    daily = result["daily"]
    pair = str(result["pair"])
    drawdown = (daily["net_equity"] / daily["net_equity"].cummax()) - 1.0

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.65, 0.35],
        subplot_titles=(f"{pair} — Out-of-Sample Equity (Gross vs. Net)", "Net Drawdown"),
    )
    fig.add_trace(
        go.Scatter(
            x=daily.index,
            y=daily["gross_equity"],
            name="Gross Equity (No Fees)",
            line={"dash": "dash", "color": "#7f7f7f"},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=daily.index,
            y=daily["net_equity"],
            name="Net Equity (After Fees & Borrow)",
            line={"color": "#1f77b4", "width": 2},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=daily.index,
            y=drawdown,
            name="Drawdown",
            fill="tozeroy",
            line={"color": "#d62728"},
        ),
        row=2,
        col=1,
    )
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    fig.update_layout(height=560, template="plotly_white", hovermode="x unified")
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Equity Pairs Trading PoC demo.")
    parser.add_argument("--source", choices=("synthetic", "yahoo"), default="synthetic")
    parser.add_argument("--split-date", default=None, help="Optional YYYY-MM-DD train cutoff.")
    parser.add_argument("--one-way-bps", type=float, default=5.0)
    parser.add_argument("--borrow-bps", type=float, default=50.0)
    args = parser.parse_args(argv)

    if args.source == "synthetic":
        prices = load_synthetic_prices()
        train, test = split_train_test(prices, split_date=args.split_date, train_ratio=0.60)
        print("Source: Synthetic Demo Dataset (bundled in data/sample/)")
    else:
        prices = load_yahoo_prices()
        split_dt = args.split_date or "2021-12-31"
        train, test = split_train_test(prices, split_date=split_dt)
        print("Source: Yahoo Finance (surviving large-cap stocks -> subject to survivorship bias)")

    print(f"Train : {train.index.min().date()} -> {train.index.max().date()} ({len(train)} days)")
    print(f"Test  : {test.index.min().date()} -> {test.index.max().date()} ({len(test)} days)\n")

    screened = screen_pairs(train)
    cols = ["pair", "sector", "return_corr", "hedge_ratio", "eg_pvalue", "half_life_days", "reason"]
    print("=== STEP 1: TRAINING-PERIOD PAIR SCREEN ===")
    print(screened[cols].to_string(index=False))

    cfg = BacktestConfig(one_way_fee_bps=args.one_way_bps, annual_borrow_bps=args.borrow_bps)
    passing = screened.loc[screened["passed"]]

    if passing.empty:
        print("\nNo pairs passed the training-period cointegration filter.")
        return 0

    print("\n=== STEP 2: OUT-OF-SAMPLE BACKTEST (PASSING PAIRS) ===")
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    for idx, (_, row) in enumerate(passing.iterrows()):
        result = backtest_pair(test, row, cfg)
        m = result["metrics"]
        print(
            f"\nPair {result['pair']} | Gross: {m['total_gross_return']:+.2%} "
            f"| Net: {m['total_net_return']:+.2%} | Net Sharpe: {m['net_sharpe']:.2f} "
            f"| Max DD: {m['max_drawdown']:.2%} | Trades: {m['n_trades']} "
            f"| Win Rate: {m['win_rate']:.0%}"
        )
        if idx == 0:
            trades = result["trades"]
            if not trades.empty:
                print("\nTop Pair Trade Log:")
                print(trades.to_string(index=False))

            safe_name = str(result["pair"]).replace("/", "_")
            sig_path = out_dir / f"{safe_name}_signals.html"
            eq_path = out_dir / f"{safe_name}_equity.html"
            plot_pair_signals(result, cfg).write_html(sig_path)
            plot_equity_and_drawdown(result).write_html(eq_path)
            print(f"\nSaved interactive charts to:\n  - {sig_path}\n  - {eq_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
