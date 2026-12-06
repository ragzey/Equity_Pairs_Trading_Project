"""Lightweight Streamlit viewer for the Equity Pairs Trading Proof of Concept.

Launch locally with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from pairs_poc import (
    BacktestConfig,
    backtest_pair,
    load_synthetic_prices,
    load_yahoo_prices,
    screen_pairs,
    split_train_test,
)
from run_demo import plot_equity_and_drawdown, plot_pair_signals

st.set_page_config(page_title="Equity Pairs Trading PoC", layout="wide")
st.title("Equity Pairs Trading — Research Screener & Backtest (PoC)")
st.caption(
    "Educational proof-of-concept: screens same-sector pairs on past training years using "
    "Engle-Granger cointegration, then paper-trades them out of sample after trading & short fees."
)

with st.sidebar:
    st.header("Settings")
    source = st.radio("Data Source", ["Synthetic Demo (Offline)", "Yahoo Finance (2018-2024)"])
    entry_z = st.slider("Entry Z-score", 1.5, 3.0, 2.0, 0.25)
    exit_z = st.slider("Exit Z-score", 0.0, 1.0, 0.5, 0.25)
    stop_z = st.slider("Stop-Loss Z-score", 2.5, 5.0, 3.5, 0.25)
    one_way_bps = st.slider("Trading Fee (bps one-way)", 0.0, 25.0, 5.0, 1.0)
    borrow_bps = st.slider("Short-Borrow Fee (bps / year)", 0.0, 300.0, 50.0, 25.0)

if source.startswith("Synthetic"):
    prices = load_synthetic_prices()
    train, test = split_train_test(prices, train_ratio=0.60)
    st.info(
        "Using bundled synthetic demo data: JPM/BAC is genuinely cointegrated, "
        "XOM/CVX breaks regime out of sample, and KO/PEP is a correlated non-cointegrated trap."
    )
else:
    prices = load_yahoo_prices()
    train, test = split_train_test(prices, split_date="2021-12-31")
    st.warning(
        "Using Yahoo Finance daily Adj Close for surviving large-cap stocks "
        "(subject to survivorship bias; paper simulation only)."
    )

st.write(
    f"**Training Period:** `{train.index.min().date()}` to `{train.index.max().date()}` "
    f"({len(train)} days)  |  "
    f"**Unseen Test Period:** `{test.index.min().date()}` to `{test.index.max().date()}` "
    f"({len(test)} days)"
)

screened = screen_pairs(train)
st.subheader("1. Training-Period Pair Screener")
display_cols = [
    "pair",
    "sector",
    "return_corr",
    "hedge_ratio",
    "eg_pvalue",
    "half_life_days",
    "passed",
    "reason",
]
st.dataframe(screened[display_cols], use_container_width=True, hide_index=True)

st.subheader("2. Out-of-Sample Backtest Explorer")
selected_pair = st.selectbox(
    "Inspect any pair (including failed pairs to see why):", screened["pair"]
)
pair_row = screened.loc[screened["pair"] == selected_pair].iloc[0]

cfg = BacktestConfig(
    entry_z=entry_z,
    exit_z=exit_z,
    stop_loss_z=stop_z,
    one_way_fee_bps=one_way_bps,
    annual_borrow_bps=borrow_bps,
)
result = backtest_pair(test, pair_row, cfg)
m = result["metrics"]

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Gross Return", f"{m['total_gross_return']:+.2%}")
c2.metric("Net Return", f"{m['total_net_return']:+.2%}")
c3.metric("Net Sharpe", f"{m['net_sharpe']:.2f}")
c4.metric("Max Drawdown", f"{m['max_drawdown']:.2%}")
c5.metric("Trades", str(m["n_trades"]))
c6.metric("Win Rate", f"{m['win_rate']:.0%}")

st.plotly_chart(plot_pair_signals(result, cfg), use_container_width=True)
st.plotly_chart(plot_equity_and_drawdown(result), use_container_width=True)

with st.expander("View Trade Log"):
    trades = result["trades"]
    if trades.empty:
        st.write("No trades triggered in the test period under these thresholds.")
    else:
        st.dataframe(trades, use_container_width=True, hide_index=True)
