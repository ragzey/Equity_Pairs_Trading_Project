"""Clean, intuitive Streamlit GUI for the Equity Pairs Trading Screener, Backtest & Agents.

Launch locally with:
    streamlit run app.py
"""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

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

st.set_page_config(
    page_title="Pairs Trading Explorer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .block-container { max-width: 1160px; padding-top: 1.8rem; padding-bottom: 3rem; }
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


def _fmt_signed_usd(value: float) -> str:
    """Format dollar PnL cleanly as +$1,234, -$1,234, or $0 (never +$0 or -$0)."""
    if not math.isfinite(value):
        return "N/A"
    rounded = round(value)
    if rounded == 0:
        return "$0"
    return f"+${rounded:,.0f}" if rounded > 0 else f"-${abs(rounded):,.0f}"


def _clean_zero_usd(series: pd.Series) -> pd.Series:
    """Avoid displaying '-$0' for tiny negative values that round to zero whole dollars."""
    return series.where(~((series <= 0.0) & (series > -0.5)), 0.0)


def _plural_trades(count: int) -> str:
    return "1 trade" if count == 1 else f"{count} trades"


def _exit_label(reason: str, max_holding_days: int) -> str:
    labels = {
        "EXIT_MEAN_REVERSION": "Gap snapped back (Profit target)",
        "EXIT_STOP_LOSS": "Stop-loss (Gap kept widening)",
        "EXIT_MAX_HOLDING": f"{max_holding_days}-day max trade length reached",
        "TEST_WINDOW_END": "End of test window",
    }
    return labels.get(reason, reason)


@st.cache_data(show_spinner="Screening pairs & running training-period risk checks...")
def _load_screen_and_risks(
    source_key: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Cache training/test prices, cointegration screen, and training-only risk reports.

    Because screening and risk checks depend ONLY on training data, caching them makes
    adjusting trade length, fees, capital, or pair selection instantaneous (<50ms).
    """
    if source_key == "synthetic":
        prices = load_synthetic_prices()
        train_df, test_df = split_train_test(prices, train_ratio=0.60)
    else:
        prices = load_yahoo_prices(start="2020-01-01", end="2025-12-31")
        train_df, test_df = split_train_test(prices, split_date="2024-12-31")

    screened_df = screen_pairs(train_df)
    risks_by_pair = {
        str(row["pair"]): assess_outlier_risks(train_df, row)
        for _, row in screened_df.iterrows()
    }
    return train_df, test_df, screened_df, risks_by_pair


@st.cache_data(ttl=300, show_spinner="Asking Pair Discovery Agent...")
def _cached_discover(
    source_key: str,
    _train_df: pd.DataFrame,
    _screened_df: pd.DataFrame,
    sector_filter: str,
    focus_note: str,
    llm_provider: str,
    api_key: str,
) -> list[object]:
    """Cache Pair Discovery output so unrelated slider drags do not re-fire LLM calls."""
    return discover_candidate_pairs(
        _train_df,
        screened_df=_screened_df,
        sector_filter=sector_filter,
        focus_note=focus_note,
        max_suggestions=4,
        llm_provider=llm_provider,
        api_key=api_key,
    )


@st.cache_data(ttl=300, show_spinner="Running Live LLM Outlier Risk check...")
def _cached_llm_risk(
    source_key: str,
    pair_name: str,
    _train_df: pd.DataFrame,
    _pair_row: pd.Series,
    llm_provider: str,
    api_key: str,
) -> object:
    """Cache Live LLM Outlier Risk output per pair so unrelated sliders stay instant."""
    return assess_outlier_risks(
        _train_df,
        _pair_row,
        llm_provider=llm_provider,
        api_key=api_key,
    )


def _slice_test_window(test_df: pd.DataFrame, window_label: str) -> pd.DataFrame:
    """Slice unseen test data to the user's chosen backtest horizon."""
    if window_label.startswith("3 Months"):
        return test_df.iloc[: min(63, len(test_df))].copy()
    if window_label.startswith("6 Months"):
        return test_df.iloc[: min(126, len(test_df))].copy()
    return test_df


def _rank_pairs_by_pnl(
    test_df: pd.DataFrame,
    screened_df: pd.DataFrame,
    risks_by_pair: dict[str, object],
    cfg: BacktestConfig,
    starting_cash: float,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    """Run fast vectorized backtest across pairs and rank from highest to lowest Net PnL."""
    rows: list[dict[str, object]] = []
    results_by_pair: dict[str, dict[str, object]] = {}

    for _, pair_row in screened_df.iterrows():
        pair_name = str(pair_row["pair"])
        bt = backtest_pair(test_df, pair_row, cfg)
        rk = risks_by_pair[pair_name]
        m = bt["metrics"]

        net_ret = float(m["total_net_return"])
        gross_ret = float(m["total_gross_return"])
        net_pnl_usd = starting_cash * net_ret

        results_by_pair[pair_name] = bt
        rows.append(
            {
                "pair": pair_name,
                "sector": str(pair_row["sector"]),
                "passed": bool(pair_row["passed"]),
                "screen_status": "✅ PASS" if pair_row["passed"] else "❌ FAIL",
                "risk_level": f"{rk.overall_level} ({rk.risk_score})",
                "n_trades": int(m["n_trades"]),
                "win_rate": float(m["win_rate"]),
                "avg_hold_days": float(m["avg_holding_days"]),
                "gross_return": gross_ret,
                "net_return": net_ret,
                "net_pnl_usd": net_pnl_usd,
                "net_sharpe": float(m["net_sharpe"]),
                "max_drawdown": float(m["max_drawdown"]),
            }
        )

    ranked = pd.DataFrame(rows).sort_values(
        ["net_pnl_usd", "net_sharpe"], ascending=[False, False]
    )
    ranked = ranked.reset_index(drop=True)
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    return ranked, results_by_pair


def _plot_gap_chart(result: dict[str, object], cfg: BacktestConfig) -> go.Figure:
    """Single clean chart showing the stretched gap (Z-score) and exact buy/sell markers."""
    daily = result["daily"]
    fig = go.Figure()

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

    # Last-day ENTER_* signals cannot fill until t+1 (outside the test window),
    # whereas last-day EXIT_* signals do close and incur closing fees.
    exec_entries = daily.iloc[:-1] if len(daily) > 1 else daily.iloc[0:0]
    long_entries = exec_entries.loc[exec_entries["signal_event"] == "ENTER_LONG"]
    short_entries = exec_entries.loc[exec_entries["signal_event"] == "ENTER_SHORT"]
    exits = daily.loc[daily["signal_event"].str.startswith("EXIT_")]

    fig.add_trace(
        go.Scatter(
            x=long_entries.index,
            y=long_entries["zscore"],
            mode="markers",
            name="Buy Spread",
            marker={"color": "#16a34a", "size": 10, "symbol": "triangle-up"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=short_entries.index,
            y=short_entries["zscore"],
            mode="markers",
            name="Short Spread",
            marker={"color": "#dc2626", "size": 10, "symbol": "triangle-down"},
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
        title="1. When Did the Strategy Trade? (Unseen Price Gap)",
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
# 1. Clean Top Header & 4 Simple Controls (Including Max Trade Length!)
# ---------------------------------------------------------------------------
st.title("Pairs Trading Explorer")
st.caption(
    "Screens same-sector pairs strictly on past training data, automatically backtests & "
    "ranks them on unseen future data, scouts ideas with Agent 1, and checks outlier break "
    "risks with Agent 2."
)

col_src, col_ind, col_len, col_cash = st.columns([1.6, 0.9, 1.0, 0.85])

with col_src:
    source_choice = st.radio(
        "Dataset",
        ["Real U.S. Stocks (2020–2024 → 2025)", "Practice Lab (Offline)"],
        horizontal=True,
    )
source_key = "synthetic" if source_choice.startswith("Practice") else "yahoo"

with col_ind:
    sector_filter = st.selectbox(
        "Industry Focus",
        ["All", "Banks", "Energy", "Consumer Staples"],
    )

with col_len:
    max_holding_days = int(
        st.slider(
            "Max Trade Length (Days)",
            min_value=5,
            max_value=90,
            value=30,
            step=5,
            help="Maximum trading days a single trade can stay open before automatically closing.",
        )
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

# Optional rules, test horizon, fees & live LLM mode tucked cleanly away.
with st.expander("⚙️ Customize Thresholds, Backtest Window, Fees & AI Mode (Optional)"):
    r1, r2, r3, r4, r5 = st.columns(5)
    entry_z = r1.slider("Enter Trade at Gap (Z)", 1.25, 3.0, 2.0, 0.25)
    stop_z = r2.slider("Stop-Loss Limit (Z)", 2.5, 5.0, 3.5, 0.25)
    test_horizon = r3.selectbox(
        "Backtest Test Length",
        ["Full Test Window", "6 Months (126d)", "3 Months (63d)"],
        help="How much of the unseen post-training period to trade.",
    )
    one_way_bps = r4.slider("Trading Fee (bps)", 0.0, 25.0, 5.0, 1.0)
    borrow_bps = r5.slider("Short-Borrow (bps/yr)", 0.0, 300.0, 50.0, 25.0)
    exit_z = 0.5

    st.divider()
    a1, a2, a3 = st.columns([1.2, 1.4, 1.4])
    ai_mode = a1.selectbox(
        "Agent Engine",
        ["Built-in (Free, Offline)", "Live LLM — Gemini", "Live LLM — OpenAI"],
        help=(
            "Built-in mode works with zero API keys and zero LLM look-ahead risk. "
            "Live LLM mode optionally adds Gemini/OpenAI reasoning (never saved to Git)."
        ),
    )
    focus_note = a2.text_input(
        "Pair Scout Focus (optional)",
        placeholder="e.g. refiners, investment banks, retail",
    )
    api_key = a3.text_input(
        "API Key (Live LLM mode only)",
        type="password",
        placeholder="Optional if GEMINI_API_KEY / OPENAI_API_KEY is set",
    )

if entry_z >= stop_z:
    st.error("Stop-Loss must be larger than Entry trigger.")
    st.stop()

llm_provider = (
    "gemini"
    if "Gemini" in ai_mode
    else ("openai" if "OpenAI" in ai_mode else "none")
)

try:
    train, full_test, screened, risks_map = _load_screen_and_risks(source_key)
except Exception as exc:  # noqa: BLE001
    if source_key == "yahoo":
        st.error(
            f"Could not load Yahoo Finance data ({exc}). "
            "Switch to **Practice Lab (Offline)** above."
        )
    else:
        st.error(f"Could not load Practice Lab data ({exc}).")
    st.stop()

if screened.empty:
    st.warning("Not enough training history to screen any pairs in the current dataset.")
    st.stop()

test = _slice_test_window(full_test, test_horizon)

if sector_filter != "All":
    filtered_screen = screened.loc[screened["sector"] == sector_filter].reset_index(drop=True)
else:
    filtered_screen = screened

if filtered_screen.empty:
    st.warning("No pairs found for this industry in the current dataset.")
    st.stop()

cfg = BacktestConfig(
    entry_z=entry_z,
    exit_z=exit_z,
    stop_loss_z=stop_z,
    max_holding_days=max_holding_days,
    one_way_fee_bps=one_way_bps,
    annual_borrow_bps=borrow_bps,
)

# Run backtests automatically across all pairs in the selected industry and rank by PnL!
ranked_all, results_map = _rank_pairs_by_pnl(
    test, filtered_screen, risks_map, cfg, starting_cash
)

train_span = f"{train.index.min().strftime('%b %Y')} – {train.index.max().strftime('%b %Y')}"
test_span = f"{test.index.min().strftime('%b %Y')} – {test.index.max().strftime('%b %Y')}"

# ---------------------------------------------------------------------------
# 2. Automatic Out-of-Sample PnL Leaderboard
# ---------------------------------------------------------------------------
st.divider()
lb_col1, lb_col2 = st.columns([2.2, 1.0])
with lb_col1:
    st.subheader(f"🏆 Out-of-Sample PnL Ranking ({test_span})")
with lb_col2:
    passed_only_lb = st.toggle(
        "Rank training-passed pairs only",
        value=True,
        help=(
            "ON (recommended): only ranks pairs that passed the training-period cointegration "
            "screen. OFF: ranks all pairs in the industry (including failed ones) for comparison."
        ),
    )

leaderboard_src = (
    ranked_all.loc[ranked_all["passed"]].copy() if passed_only_lb else ranked_all.copy()
)
if leaderboard_src.empty:
    st.info("No pairs in this filter passed training — showing all pairs in this industry instead.")
    leaderboard_src = ranked_all.copy()
else:
    leaderboard_src["rank"] = range(1, len(leaderboard_src) + 1)

st.caption(
    "Every pair below was screened strictly on training data "
    f"(`{train_span}`), then automatically backtested on unseen `{test_span}` "
    f"(max trade length: **{max_holding_days} days**) and ranked from highest to lowest Net PnL."
)

leaderboard_display = pd.DataFrame(
    {
        "Rank": leaderboard_src["rank"],
        "Stock Pair": leaderboard_src["pair"],
        "Industry": leaderboard_src["sector"],
        "Training Screen": leaderboard_src["screen_status"],
        "Outlier Risk": leaderboard_src["risk_level"],
        "Trades": leaderboard_src["n_trades"],
        "Avg Days Held": leaderboard_src["avg_hold_days"],
        "Win Rate": leaderboard_src["win_rate"] * 100.0,
        "Gross Return": leaderboard_src["gross_return"],
        "Net Return": leaderboard_src["net_return"],
        "Net PnL ($)": _clean_zero_usd(leaderboard_src["net_pnl_usd"]),
        "Net Sharpe": leaderboard_src["net_sharpe"],
    }
)
st.dataframe(
    leaderboard_display,
    width="stretch",
    hide_index=True,
    column_config={
        "Rank": st.column_config.NumberColumn("Rank", format="%d"),
        "Trades": st.column_config.NumberColumn("Trades", format="%d"),
        "Avg Days Held": st.column_config.NumberColumn("Avg Days Held", format="%.1fd"),
        "Win Rate": st.column_config.NumberColumn("Win Rate", format="%.0f%%"),
        "Gross Return": st.column_config.NumberColumn("Gross Return", format="percent"),
        "Net Return": st.column_config.NumberColumn("Net Return", format="percent"),
        "Net PnL ($)": st.column_config.NumberColumn("Net PnL ($)", format="dollar", step=1),
        "Net Sharpe": st.column_config.NumberColumn("Net Sharpe", format="%.2f"),
    },
)

# ---------------------------------------------------------------------------
# 3. Agent 1 — Pair Discovery Scout & Pair Selector
# ---------------------------------------------------------------------------
st.divider()
suggestions = _cached_discover(
    source_key=source_key,
    _train_df=train,
    _screened_df=screened,
    sector_filter=sector_filter,
    focus_note=focus_note,
    llm_provider=llm_provider,
    api_key=api_key,
)

state_key = f"selected_pair_{source_key}_{sector_filter}"
valid_pairs = ranked_all["pair"].tolist()
if state_key not in st.session_state or st.session_state[state_key] not in valid_pairs:
    st.session_state[state_key] = leaderboard_src["pair"].iloc[0]


def _select_pair(key: str, pair_name: str) -> None:
    st.session_state[key] = pair_name


active_engine = suggestions[0].agent_mode if suggestions else "Built-in"
st.subheader("🤖 Pair Discovery Agent — Suggested Pairs to Inspect")
st.caption(
    f"Engine: **{active_engine}** · "
    "Selected on training data & economic similarity — click any card (or use the dropdown) "
    "to inspect its charts and trade log below."
)
if llm_provider != "none" and "Live LLM" not in active_engine:
    st.info(
        "Live LLM mode is selected, but no valid API key/response was detected — showing "
        "**Built-in Agent** results instead."
    )

if suggestions:
    card_cols = st.columns(len(suggestions))
    pnl_lookup = ranked_all.set_index("pair")["net_pnl_usd"].to_dict()
    for col, sug in zip(card_cols, suggestions, strict=False):
        with col, st.container(border=True):
            badge = "✅ PASS" if sug.preview_passed else "👀 WATCH"
            st.markdown(f"**{sug.pair}** · {badge}")
            st.caption(f"{sug.sector} — {sug.sub_industry}")
            st.write(sug.thesis)
            pair_pnl = float(pnl_lookup.get(sug.pair, 0.0))
            st.caption(
                f"Train p={sug.preview_pvalue:.3f} | Test PnL: **{_fmt_signed_usd(pair_pnl)}**"
            )
            is_active = st.session_state[state_key] == sug.pair
            st.button(
                "Inspecting ✓" if is_active else f"Inspect {sug.pair}",
                key=f"pick_{source_key}_{sector_filter}_{sug.pair}",
                type="primary" if is_active else "secondary",
                width="stretch",
                on_click=_select_pair,
                args=(state_key, sug.pair),
            )

pair_display = {
    row["pair"]: (
        f"{row['screen_status']}  {row['pair']}  ({row['sector']})  —  "
        f"Test PnL: {_fmt_signed_usd(float(row['net_pnl_usd']))}"
    )
    for _, row in ranked_all.iterrows()
}
selected_pair = st.selectbox(
    "Inspect charts & risk details for any pair (ordered by Net PnL):",
    options=valid_pairs,
    key=state_key,
    format_func=lambda p: pair_display[p],
)

# ---------------------------------------------------------------------------
# 4. Selected Pair Deep Dive + Agent 2 (Outlier Risk Assessment)
# ---------------------------------------------------------------------------
pair_row = filtered_screen.loc[filtered_screen["pair"] == selected_pair].iloc[0]
result = results_map[selected_pair]
risk = (
    _cached_llm_risk(
        source_key=source_key,
        pair_name=selected_pair,
        _train_df=train,
        _pair_row=pair_row,
        llm_provider=llm_provider,
        api_key=api_key,
    )
    if llm_provider != "none"
    else risks_map[selected_pair]
)
m = result["metrics"]

stock_a = str(pair_row["stock_a"])
stock_b = str(pair_row["stock_b"])
beta = float(pair_row["hedge_ratio"])
leg_a_usd = starting_cash * (1.0 / (1.0 + abs(beta)))
leg_b_usd = starting_cash * (abs(beta) / (1.0 + abs(beta)))
ending_cash = starting_cash * (1.0 + float(m["total_net_return"]))
net_profit_usd = ending_cash - starting_cash

st.divider()
v_col, r_col = st.columns([1.25, 1.0])

with v_col:
    if bool(pair_row["passed"]):
        st.success(
            f"**{selected_pair} passed training** ({train_span}) — "
            f"`p = {pair_row['eg_pvalue']:.3f}`, snaps back halfway in "
            f"**~{pair_row['half_life_days']} days**.  \n"
            f"**Dollar Split (`beta = {beta:.2f}`):** Put **${leg_a_usd:,.0f}** in **{stock_a}** "
            f"and **${leg_b_usd:,.0f}** in the opposite direction on **{stock_b}**."
        )
    else:
        corr_val = float(pair_row["return_corr"])
        corr_str = f"{corr_val:.2f}" if math.isfinite(corr_val) else "N/A"
        leg_dir_note = (
            "in the **same** direction (negative beta — moves inversely!)"
            if beta < 0
            else "in the opposite direction"
        )
        st.warning(
            f"**{selected_pair} failed training** ({train_span}) — "
            f"daily corr `{corr_str}`, but `{pair_row['reason']}`.  \n"
            f"Sizing puts **${leg_a_usd:,.0f}** in **{stock_a}** and **${leg_b_usd:,.0f}** "
            f"{leg_dir_note} on **{stock_b}**."
        )

with r_col:
    risk_header = f"⚠️ Outlier Risk Agent: **{risk.overall_level} RISK** ({risk.risk_score}/100)"
    if risk.overall_level == "HIGH":
        st.error(f"{risk_header}  \n{risk.summary}")
    elif risk.overall_level == "MEDIUM":
        st.warning(f"{risk_header}  \n{risk.summary}")
    else:
        st.success(f"{risk_header}  \n{risk.summary}")
    if llm_provider != "none" and "Live LLM" not in risk.agent_mode:
        st.info(
            "Live LLM risk commentary was unavailable — showing **Built-in Risk Agent** "
            "diagnostics instead."
        )

with st.expander(
    f"⚠️ What Could Break {selected_pair}? ({len(risk.flags)} risk checks from training)"
):
    st.caption(
        f"Assessed by **{risk.agent_mode}** using strictly {train_span} data (no test peek)."
    )
    for flag in risk.flags:
        icon = "🔴" if flag.severity == "HIGH" else ("🟠" if flag.severity == "MEDIUM" else "🟢")
        st.markdown(f"{icon} **{flag.category} — {flag.title}**  \n{flag.detail}")

if abs(round(net_profit_usd)) == 0:
    balance_delta = "$0 (0.0%)"
    balance_delta_color = "off"
else:
    balance_delta = f"{_fmt_signed_usd(net_profit_usd)} ({m['total_net_return']:+.1%})"
    balance_delta_color = "normal"

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    f"Ending Balance ({test_span})",
    f"${ending_cash:,.0f}",
    balance_delta,
    delta_color=balance_delta_color,
)
m2.metric(
    "Return Before vs. After Fees",
    f"{m['total_net_return']:+.1%} net",
    f"{m['total_gross_return']:+.1%} before fees",
    delta_color="off",
)
m3.metric(
    "Trades & Avg Length",
    _plural_trades(int(m["n_trades"])),
    (
        f"{m['win_rate']:.0%} win · avg {m['avg_holding_days']:.1f}d (max {max_holding_days}d)"
        if m["n_trades"] > 0
        else "No entries triggered"
    ),
    delta_color="off",
)
m4.metric(
    "Worst Drop (Max Drawdown)",
    f"{m['max_drawdown']:.1%}",
    f"Sharpe: {m['net_sharpe']:.2f}",
    delta_color="off",
)

ch1, ch2 = st.columns(2)
with ch1:
    st.plotly_chart(_plot_gap_chart(result, cfg), width="stretch")
with ch2:
    st.plotly_chart(_plot_account_chart(result, starting_cash), width="stretch")

# ---------------------------------------------------------------------------
# 5. Optional Drawers (Trade Log, Full Screener & Assumptions)
# ---------------------------------------------------------------------------
trades_df = result["trades"]
with st.expander(
    f"📋 See Every Trade for {selected_pair} ({_plural_trades(len(trades_df))} in {test_span})"
):
    if trades_df.empty:
        st.write("No trades were triggered during the unseen test period under these rules.")
    else:
        readable_trades = trades_df.copy()
        long_label = (
            f"Buy {stock_a} / Buy {stock_b} (neg beta)"
            if beta < 0
            else f"Buy {stock_a} / Short {stock_b}"
        )
        short_label = (
            f"Short {stock_a} / Short {stock_b} (neg beta)"
            if beta < 0
            else f"Short {stock_a} / Buy {stock_b}"
        )
        readable_trades["Action"] = readable_trades["direction"].map(
            {
                "LONG_SPREAD": long_label,
                "SHORT_SPREAD": short_label,
            }
        )
        readable_trades["Net Profit ($)"] = _clean_zero_usd(
            readable_trades["equity_change"] * starting_cash
        )
        readable_trades["Net Return"] = readable_trades["net_return"]
        readable_trades["Why It Closed"] = readable_trades["exit_reason"].map(
            lambda r: _exit_label(str(r), max_holding_days)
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
            column_config={
                "Days Held": st.column_config.NumberColumn("Days Held", format="%d"),
                "Net Profit ($)": st.column_config.NumberColumn(
                    "Net Profit ($)", format="dollar", step=1
                ),
                "Net Return": st.column_config.NumberColumn("Net Return", format="percent"),
            },
        )

n_pass = int(filtered_screen["passed"].sum())
with st.expander(
    f"🔍 Training Cointegration Screen ({n_pass} of {len(filtered_screen)} passed {train_span})"
):
    clean_screen = (
        filtered_screen[
            [
                "pair",
                "sector",
                "return_corr",
                "hedge_ratio",
                "eg_pvalue",
                "half_life_days",
                "reason",
            ]
        ]
        .assign(hedge_ratio=lambda d: d["hedge_ratio"].round(4))
        .rename(
            columns={
                "pair": "Stock Pair",
                "sector": "Industry",
                "return_corr": "Daily Move Correlation",
                "hedge_ratio": "Hedge Ratio (Beta)",
                "eg_pvalue": "Leash Test (p < 0.05)",
                "half_life_days": "Snap-Back Days",
                "reason": "Screening Verdict",
            }
        )
    )
    st.dataframe(clean_screen, width="stretch", hide_index=True)

n_stocks = len(train.columns)
n_total_pairs = len(screened)
universe_note = (
    f"The {n_stocks}-stock universe ({n_total_pairs} same-sector pairs) reflects today's "
    "surviving large-cap companies across Banks, Energy, and Consumer Staples — failed or "
    "delisted firms are not included. Results illustrate the methodology rather than an "
    "unbiased historical fund test."
    if source_key == "yahoo"
    else (
        f"Practice Lab uses a bundled {n_stocks}-stock synthetic dataset ({n_total_pairs} "
        "same-sector pairs) with known ground-truth pairs for offline verification. Real U.S. "
        "Stocks mode uses 24 surviving large-cap stocks, which is subject to survivorship bias."
    )
)

with st.expander("📌 Model Assumptions & Explanations"):
    st.markdown(
        f"""
        Every financial backtest relies on simplifying assumptions. Here is exactly what this
        model assumes (and where real-world trading differs):

        1. **Prices & Corporate Actions (`Adjusted Close`):**
           Uses daily Adjusted Close prices so stock splits and dividends are automatically
           accounted for and never create fake jumps in the spread or P&L.
        2. **Universe & Survivorship Bias:**
           {universe_note}
        3. **Frozen Training Parameters & Honest PnL Ranking (`{train_span}` → `{test_span}`):**
           The hedge ratio (`beta = {beta:.2f}`), intercept, spread mean/volatility, and Outlier
           Risk flags are fit **strictly on the training window** and held constant across the
           unseen test window. The PnL leaderboard above evaluates how those training-selected
           pairs performed out of sample — never use out-of-sample PnL rankings backward to
           cherry-pick pairs!
        4. **Next-Day Execution & Liquidity (`.shift(1)`):**
           A signal observed at day `t-1`'s close determines the position held from close `t-1`
           to close `t` (zero same-day look-ahead). Assumes clean daily fills, fractional shares,
           and available shares to short-sell without hard-to-borrow rejections.
        5. **Beta-Hedged Capital Sizing (`100%` Daily-Rebalanced Gross Exposure):**
           Each active day allocates `1 / (1 + |beta|)` (**${leg_a_usd:,.0f}** initial in
           **{stock_a}**) and `|beta| / (1 + |beta|)` (**${leg_b_usd:,.0f}** initial in
           **{stock_b}**) of current compounded account equity (rebalanced daily to maintain
           100% gross exposure). Idle cash earns `0%` (no T-bill interest or margin financing
           rebate added).
        6. **Trading & Short-Borrow Fees:**
           - **Trading cost (`{one_way_bps:.0f} bps` = `{one_way_bps / 100:.2f}%` one-way):**
             Deducted on leg turnover whenever opening or closing a trade to approximate
             brokerage commissions + half bid-ask spread.
           - **Short-borrow cost (`{borrow_bps:.0f} bps/yr` = `{borrow_bps / 100:.2f}%/yr`):**
             Charged daily (`rate / 252`) on the shorted leg as a flat large-cap general
             collateral estimate — **not** historical broker locate feeds.
        7. **Signal, Trade Length & Risk Rules:**
           Pre-specified Z-score thresholds: enter at `±{entry_z:.2f}`, take profit once the
           gap reaches or crosses `±{exit_z:.2f}` (`EXIT_MEAN_REVERSION`), stop-loss on an
           adverse move to `±{stop_z:.2f}` (`EXIT_STOP_LOSS`), and a **reset guard** staying
           flat after any `±{stop_z:.2f}` dislocation (adverse stop or extreme overshoot) until
           the gap returns inside `±{exit_z:.2f}`, plus a configurable **`{max_holding_days}`-day
           maximum trade length**. Sharpe ratio uses a `0%` excess return baseline.
        8. **Research Agents & Live LLM Disclosure:**
           The built-in Pair Discovery and Outlier Risk agents are 100% deterministic and never
           touch unseen test prices. If optional Live LLM mode (Gemini/OpenAI) is enabled, note
           that pretrained LLMs have general knowledge of public history — treat LLM output as
           qualitative ideation only, never as unbiased out-of-sample proof.
        """
    )

if source_key == "yahoo":
    st.caption(
        "Note: Real U.S. stock prices come from Yahoo Finance for surviving large-cap stocks "
        "(subject to survivorship bias). Paper simulation only — not financial advice."
    )
