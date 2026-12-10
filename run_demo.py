"""Step 4: One-command Proof-of-Concept runner with Pair Discovery & Outlier Risk Agents.

Usage:
    python run_demo.py --source yahoo
    python run_demo.py --source synthetic
"""

from __future__ import annotations

import argparse
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pairs_poc import (
    BacktestConfig,
    assess_outlier_risks,
    backtest_pair,
    discover_candidate_pairs,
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

    for level, color, dash in (
        (config.entry_z, "red", "dash"),
        (-config.entry_z, "green", "dash"),
        (config.exit_z, "gray", "dot"),
        (-config.exit_z, "gray", "dot"),
        (config.stop_loss_z, "darkred", "dot"),
        (-config.stop_loss_z, "darkred", "dot"),
    ):
        fig.add_hline(y=level, line_color=color, line_dash=dash, line_width=1, row=2, col=1)

    exec_entries = daily.iloc[:-1] if len(daily) > 1 else daily.iloc[0:0]
    long_entries = exec_entries.loc[exec_entries["signal_event"] == "ENTER_LONG"]
    short_entries = exec_entries.loc[exec_entries["signal_event"] == "ENTER_SHORT"]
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
    parser.add_argument("--source", choices=("synthetic", "yahoo"), default="yahoo")
    parser.add_argument("--split-date", default=None, help="Optional YYYY-MM-DD train cutoff.")
    parser.add_argument("--one-way-bps", type=float, default=5.0)
    parser.add_argument("--borrow-bps", type=float, default=50.0)
    parser.add_argument(
        "--max-holding-days",
        type=int,
        default=30,
        help="Maximum trading days a single trade can stay open before exiting (default: 30).",
    )
    args = parser.parse_args(argv)

    if args.source == "synthetic":
        prices = load_synthetic_prices()
        train, test = split_train_test(prices, split_date=args.split_date, train_ratio=0.60)
        print("Source: Synthetic Demo Dataset (bundled in data/sample/)")
    else:
        prices = load_yahoo_prices(start="2020-01-01", end="2025-12-31")
        split_dt = args.split_date or "2024-12-31"
        train, test = split_train_test(prices, split_date=split_dt)
        print("Source: Yahoo Finance 2020-2025 (surviving large-cap stocks -> survivorship bias)")

    print(f"Train : {train.index.min().date()} -> {train.index.max().date()} ({len(train)} days)")
    print(f"Test  : {test.index.min().date()} -> {test.index.max().date()} ({len(test)} days)\n")

    screened = screen_pairs(train)
    if screened.empty:
        print("Not enough training history to screen any pairs (need >= 60 trading days).")
        return 0

    # Agent 1: Pair Discovery suggestions strictly on training data (reuse screened_df!)
    suggestions = discover_candidate_pairs(train, screened_df=screened, max_suggestions=5)
    print("=== AGENT 1: PAIR DISCOVERY SUGGESTIONS (TRAIN DATA ONLY) ===")
    for s in suggestions:
        tag = "PASS" if s.preview_passed else "WATCH"
        print(
            f"  [{tag}] {s.pair:7s} ({s.sector} | {s.sub_industry}) "
            f"p={s.preview_pvalue:.4f}, beta={s.preview_beta:.2f} — {s.thesis}"
        )

    cols = ["pair", "sector", "return_corr", "hedge_ratio", "eg_pvalue", "half_life_days", "reason"]
    n_pass = int(screened["passed"].sum())
    print(f"\n=== STEP 1: TOP 10 SCREENED PAIRS ({n_pass}/{len(screened)} PASSED) ===")
    display_screen = screened[cols].head(10).assign(hedge_ratio=lambda d: d["hedge_ratio"].round(4))
    print(display_screen.to_string(index=False))

    cfg = BacktestConfig(
        max_holding_days=args.max_holding_days,
        one_way_fee_bps=args.one_way_bps,
        annual_borrow_bps=args.borrow_bps,
    )
    passing = screened.loc[screened["passed"]]

    if passing.empty:
        print("\nNo pairs passed the training-period cointegration filter.")
        return 0

    print("\n=== STEP 2: OUT-OF-SAMPLE BACKTEST RANKED BY NET PnL + OUTLIER RISK ===")
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    evaluated: list[tuple[float, float, object, dict[str, object]]] = []
    for _, row in passing.iterrows():
        risk = assess_outlier_risks(train, row)
        result = backtest_pair(test, row, cfg)
        net_ret = float(result["metrics"]["total_net_return"])
        net_sharpe = float(result["metrics"]["net_sharpe"])
        evaluated.append((net_ret, net_sharpe, risk, result))

    evaluated.sort(key=lambda item: (item[0], item[1]), reverse=True)

    for rank_idx, (_, _, risk, result) in enumerate(evaluated, start=1):
        m = result["metrics"]
        print(
            f"\n#{rank_idx} {result['pair']:8s} | Net: {m['total_net_return']:+.2%} "
            f"(Gross: {m['total_gross_return']:+.2%}) | Sharpe: {m['net_sharpe']:.2f} "
            f"| Max DD: {m['max_drawdown']:.2%} | Trades: {m['n_trades']} "
            f"(avg {m['avg_holding_days']:.1f}d) | Win: {m['win_rate']:.0%} "
            f"| Risk: {risk.overall_level} ({risk.risk_score}/100)"
        )
        for flag in risk.flags:
            if flag.severity in ("HIGH", "MEDIUM"):
                print(f"    ! [{flag.severity}] {flag.category}: {flag.title}")

        if rank_idx == 1:
            trades = result["trades"]
            if not trades.empty:
                print("\nTop-Ranked Pair Trade Log:")
                show_t = [c for c in trades.columns if c != "equity_change"]
                print(trades[show_t].to_string(index=False))

            safe_name = str(result["pair"]).replace("/", "_")
            sig_path = out_dir / f"{safe_name}_signals.html"
            eq_path = out_dir / f"{safe_name}_equity.html"
            plot_pair_signals(result, cfg).write_html(sig_path)
            plot_equity_and_drawdown(result).write_html(eq_path)
            print(f"\nSaved interactive charts to:\n  - {sig_path}\n  - {eq_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
