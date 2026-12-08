"""Clean, intuitive Streamlit GUI for the Equity Pairs Trading Screener & Backtest.

Launch locally with:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pairs_poc import (
    BacktestConfig,
    backtest_pair,
    load_synthetic_prices,
    load_yahoo_prices,
    screen_pairs,
    split_train_test,
)

st.set_page_config(
    page_title="Pairs Trading Explorer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Clean minimalist styling with generous breathing room and zero clutter.
st.markdown(
    """
    <style>
        .block-container { max-width: 1120px; padding-top: 2rem; padding-bottom: 3rem; }
        div[data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.06);
            border: 1px solid rgba(128, 128, 128, 0.16);
            border-radius: 12px;
            padding: 14px 16px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

EXIT_LABELS: dict[str, str] = {
    "EXIT_MEAN_REVERSION": "Gap snapped back (Profit target)",
    "EXIT_STOP_LOSS": "Stop-loss (Gap kept widening)",
    "EXIT_MAX_HOLDING": "30-day time limit reached",
    "TEST_WINDOW_END": "End of test period",
}


@st.cache_data(show_spinner=False)
def _load_data(source_key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if source_key == "synthetic":
        prices = load_synthetic_prices()
        return split_train_test(prices, train_ratio=0.60)
    prices = load_yahoo_prices()
    return split_train_test(prices, split_date="2021-12-31")


def _plot_gap_chart(result: dict[str, object], cfg: BacktestConfig) -> go.Figure:
    """Single clean chart showing the stretched gap (Z-score) and exact buy/sell markers."""
    daily = result["daily"]
    fig = go.Figure()

    # Shaded normal zone where we take profit
    fig.add_hrect(
        y0=-cfg.exit_z,
        y1=cfg.exit_z,
        fillcolor="rgba(148, 163, 184, 0.18)",
        line_width=0,
        annotation_text="Normal Zone (Take Profit)",
        annotation_position="inside top left",
        annotation_font_color="#475569",
    )

    fig.add_trace(
        go.Scatter(
            x=daily.index,
            y=daily["zscore"],
            name="Price Gap (Z-Score)",
            line={"color": "#2563eb", "width": 2.2},
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Gap (Z-score): %{y:.2f}<extra></extra>",
        )
    )

    fig.add_hline(
        y=cfg.entry_z,
        line_dash="dash",
        line_color="#dc2626",
        line_width=1.2,
        annotation_text="Too High → Short Spread",
        annotation_position="top right",
        annotation_font_color="#dc2626",
    )
    fig.add_hline(
        y=-cfg.entry_z,
        line_dash="dash",
        line_color="#16a34a",
        line_width=1.2,
        annotation_text="Too Low → Buy Spread",
        annotation_position="bottom right",
        annotation_font_color="#16a34a",
    )

    entries = daily.loc[daily["signal_event"].isin(["ENTER_LONG", "ENTER_SHORT"])]
    exits = daily.loc[daily["signal_event"].str.startswith("EXIT_")]

    fig.add_trace(
        go.Scatter(
            x=entries.index,
            y=entries["zscore"],
            mode="markers",
            name="Entered Trade",
            marker={"color": "#16a34a", "size": 10, "symbol": "triangle-up"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=exits.index,
            y=exits["zscore"],
            mode="markers",
            name="Closed Trade",
            marker={"color": "#0f172a", "size": 8, "symbol": "circle"},
        )
    )

    fig.update_layout(
        title="1. When Did the Strategy Trade? (Price Gap Over Time)",
        yaxis_title="How Stretched the Gap Is (Z-Score)",
        height=390,
        margin={"t": 55, "b": 25, "l": 50, "r": 20},
        template="plotly_white",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    return fig


def _plot_account_chart(result: dict[str, object], starting_cash: float) -> go.Figure:
    """Single clean chart showing account value ($) before and after fees."""
    daily = result["daily"]
    gross_usd = daily["gross_equity"] * starting_cash
    net_usd = daily["net_equity"] * starting_cash

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily.index,
            y=gross_usd,
            name="Before Fees",
            line={"color": "#94a3b8", "width": 1.8, "dash": "dash"},
            hovertemplate="Before Fees: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily.index,
            y=net_usd,
            name="After Fees (Real Result)",
            line={"color": "#2563eb", "width": 2.6},
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.08)",
            hovertemplate="After Fees: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_hline(y=starting_cash, line_color="#cbd5e1", line_width=1)

    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    fig.update_layout(
        title="2. Did It Make Money? (Simulated Account Value)",
        yaxis_title="Account Balance ($)",
        height=390,
        margin={"t": 55, "b": 25, "l": 65, "r": 20},
        template="plotly_white",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    return fig


# ---------------------------------------------------------------------------
# 1. Clean Top Header & 3 Simple Controls (No Cluttered Sidebar!)
# ---------------------------------------------------------------------------
st.title("Pairs Trading Explorer")
st.caption(
    "Pick a dataset and a stock pair to see how cointegration screening and out-of-sample "
    "paper trading perform after fees."
)

col_src, col_pair, col_cash = st.columns([1.3, 1.8, 0.9])

with col_src:
    source_choice = st.radio(
        "Dataset",
        ["Practice Lab (Offline)", "Real U.S. Stocks (2018–2024)"],
        horizontal=True,
    )
source_key = "synthetic" if source_choice.startswith("Practice") else "yahoo"

train, test = _load_data(source_key)
screened = screen_pairs(train)

pair_options = screened["pair"].tolist()
pair_display = {
    row["pair"]: (
        f"{'✅' if row['passed'] else '❌'}  {row['pair']}  ({row['sector']})"
        + (" — Passed Screen" if row["passed"] else " — Failed Screen")
    )
    for _, row in screened.iterrows()
}

with col_pair:
    selected_pair = st.selectbox(
        "Choose a Stock Pair",
        options=pair_options,
        format_func=lambda p: pair_display[p],
    )

with col_cash:
    starting_cash = float(
        st.number_input(
            "Starting Cash ($)",
            min_value=10_000,
            max_value=1_000_000,
            value=100_000,
            step=10_000,
        )
    )

# Optional settings tucked cleanly away so the main screen stays effortless.
with st.expander("⚙️ Customize Rules & Fees (Optional — currently using default rules)"):
    s1, s2, s3, s4 = st.columns(4)
    entry_z = s1.slider("Enter Trade When Gap Hits (Z)", 1.25, 3.0, 2.0, 0.25)
    stop_z = s2.slider("Stop-Loss Limit (Z)", 2.5, 5.0, 3.5, 0.25)
    one_way_bps = s3.slider("Trading Fee (bps per trade)", 0.0, 25.0, 5.0, 1.0)
    borrow_bps = s4.slider("Short-Borrow Fee (bps/yr)", 0.0, 300.0, 50.0, 25.0)
    exit_z = 0.5

if entry_z >= stop_z:
    st.error("Stop-Loss must be larger than Entry trigger.")
    st.stop()

cfg = BacktestConfig(
    entry_z=entry_z,
    exit_z=exit_z,
    stop_loss_z=stop_z,
    one_way_fee_bps=one_way_bps,
    annual_borrow_bps=borrow_bps,
)

pair_row = screened.loc[screened["pair"] == selected_pair].iloc[0]
result = backtest_pair(test, pair_row, cfg)
m = result["metrics"]

stock_a = str(pair_row["stock_a"])
stock_b = str(pair_row["stock_b"])
beta = float(pair_row["hedge_ratio"])
leg_a_usd = starting_cash * (1.0 / (1.0 + abs(beta)))
leg_b_usd = starting_cash * (abs(beta) / (1.0 + abs(beta)))
ending_cash = starting_cash * (1.0 + float(m["total_net_return"]))
net_profit_usd = ending_cash - starting_cash

# ---------------------------------------------------------------------------
# 2. Plain-English Verdict & 4 Key Numbers
# ---------------------------------------------------------------------------
st.divider()

train_span = f"{train.index.min().strftime('%b %Y')} – {train.index.max().strftime('%b %Y')}"
test_span = f"{test.index.min().strftime('%b %Y')} – {test.index.max().strftime('%b %Y')}"

if bool(pair_row["passed"]):
    st.success(
        f"**{selected_pair} passed the training screen** ({train_span}) — "
        f"the two stocks stayed tied together (`p = {pair_row['eg_pvalue']:.3f}`) "
        f"and normally snapped back halfway in **~{pair_row['half_life_days']} days**.  \n"
        f"**How each trade is sized (`beta = {beta:.2f}`):** Put **${leg_a_usd:,.0f}** in "
        f"**{stock_a}** and **${leg_b_usd:,.0f}** in the opposite direction on **{stock_b}**."
    )
else:
    st.warning(
        f"**{selected_pair} failed the training screen** ({train_span}) — "
        f"even though they move together daily (`corr = {pair_row['return_corr']:.2f}`), "
        f"their price gap drifted apart (`{pair_row['reason']}`). "
        f"You can still inspect the unseen test result below to see what happens!"
    )

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    f"Ending Balance ({test_span})",
    f"${ending_cash:,.0f}",
    f"{net_profit_usd:+,.0f} ({m['total_net_return']:+.1%})",
)
m2.metric(
    "Return Before vs. After Fees",
    f"{m['total_net_return']:+.1%} net",
    f"{m['total_gross_return']:+.1%} before fees",
    delta_color="off",
)
m3.metric(
    "Trades Taken",
    f"{m['n_trades']} trades",
    f"{m['win_rate']:.0%} profitable" if m["n_trades"] > 0 else "No entries triggered",
    delta_color="off",
)
m4.metric(
    "Worst Drop (Max Drawdown)",
    f"{m['max_drawdown']:.1%}",
    f"Sharpe: {m['net_sharpe']:.2f}",
    delta_color="off",
)

# ---------------------------------------------------------------------------
# 3. Two Crystal-Clear Charts Side by Side
# ---------------------------------------------------------------------------
ch1, ch2 = st.columns(2)
with ch1:
    st.plotly_chart(_plot_gap_chart(result, cfg), width="stretch")
with ch2:
    st.plotly_chart(_plot_account_chart(result, starting_cash), width="stretch")

# ---------------------------------------------------------------------------
# 4. Clean Optional Drawers (Open Only When You Want More Detail)
# ---------------------------------------------------------------------------
trades_df = result["trades"]
with st.expander(f"📋 See Every Trade ({len(trades_df)} trades in {test_span})"):
    if trades_df.empty:
        st.write("No trades were triggered during the test period under these rules.")
    else:
        readable_trades = trades_df.copy()
        readable_trades["Action"] = readable_trades["direction"].map(
            {
                "LONG_SPREAD": f"Buy {stock_a} / Short {stock_b}",
                "SHORT_SPREAD": f"Short {stock_a} / Buy {stock_b}",
            }
        )
        readable_trades["Net Profit ($)"] = (
            readable_trades["net_return"] * starting_cash
        ).map(lambda x: f"${x:+,.0f}")
        readable_trades["Net Return"] = readable_trades["net_return"].map(lambda x: f"{x:+.2%}")
        readable_trades["Why It Closed"] = readable_trades["exit_reason"].map(
            lambda r: EXIT_LABELS.get(str(r), str(r))
        )
        show_cols = [
            "Action",
            "entry_date",
            "exit_date",
            "holding_days",
            "Net Profit ($)",
            "Net Return",
            "Why It Closed",
        ]
        st.dataframe(
            readable_trades[show_cols].rename(
                columns={
                    "entry_date": "Opened",
                    "exit_date": "Closed",
                    "holding_days": "Days Held",
                }
            ),
            width="stretch",
            hide_index=True,
        )

n_pass = int(screened["passed"].sum())
with st.expander(f"🔍 Compare All Screened Pairs ({n_pass} of {len(screened)} passed training)"):
    clean_screen = screened[
        ["pair", "sector", "return_corr", "hedge_ratio", "eg_pvalue", "half_life_days", "reason"]
    ].rename(
        columns={
            "pair": "Stock Pair",
            "sector": "Industry",
            "return_corr": "Daily Move Correlation",
            "hedge_ratio": "Hedge Ratio (Beta)",
            "eg_pvalue": "Leash Test (p-value < 0.05)",
            "half_life_days": "Snap-Back Days",
            "reason": "Screening Verdict",
        }
    )
    st.dataframe(clean_screen, width="stretch", hide_index=True)

if source_key == "yahoo":
    st.caption(
        "Note: Real U.S. stock prices come from Yahoo Finance for surviving large-cap stocks "
        "(subject to survivorship bias). Paper simulation only — not financial advice."
    )
