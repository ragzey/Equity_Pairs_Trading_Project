# Changelog

All notable changes to this repository are documented here in reverse chronological order.
For full line-by-line diffs, see the [GitHub Commit History](https://github.com/ragzey/Equity_Pairs_Trading_Project/commits/main).

---

## [0.2.0] - 2026-12-08

### Changed
- **Redesigned Streamlit GUI (`app.py` — Pairs Trading Explorer):**
  - Replaced cluttered sidebar/tabs with a clean single-screen layout featuring 3 top controls (`Dataset`, `Choose a Stock Pair`, `Starting Cash`).
  - Added an instant plain-English verdict banner showing exact `beta`-hedged dollar sizing per leg and 4 key KPI cards (`Ending Balance`, `Before vs. After Fees`, `Trades Taken`, `Worst Drop`).
  - Added 2 clean side-by-side Plotly charts (`Price Gap Over Time` with Buy/Short/Take-Profit labels and `Simulated Account Value ($)` before vs. after fees).
  - Tucked trade logs (with human-readable actions & exit reasons), full screened pair comparison, and optional rule/fee sliders into neat collapsed drawers.

---

## [0.1.0] - 2026-12-06

### Added
- **Core Pairs-Trading Proof of Concept (`src/pairs_poc/`):**
  - `data.py`: Daily Adjusted Close loader for both the bundled offline synthetic demo (`data/sample/synthetic_daily_bars.csv`) and locally cached Yahoo Finance data (`data/raw/`, gitignored), plus strict chronological `split_train_test()`.
  - `screener.py`: Same-sector candidate pair screener using log-price OLS regression (`alpha`, `beta`), Engle–Granger cointegration test (`statsmodels.tsa.stattools.coint`), mean-reversion half-life estimation, and transparent pass/fail reasons.
  - `backtest.py`: Frozen-parameter out-of-sample Z-score state machine with 1-day execution lag (`.shift(1)`), beta-hedged gross-scaled leg weights, explicit trading (`5 bps`) and short-borrow (`50 bps/yr`) fees, round-trip trade log, and Gross vs. Net performance metrics.
- **Runner & Interactive App:**
  - `run_demo.py`: One-command CLI runner printing screening tables, trade logs, metrics, and saving interactive Plotly HTML charts to `outputs/`.
  - `app.py`: Single-file Streamlit explorer with live threshold and fee sliders.
- **Automated Verification (`tests/test_poc.py`):**
  - 5 unit tests covering ground-truth cointegration detection, zero look-ahead leakage, next-day execution lag, exact fee accounting, and stop-loss reset behavior.
- **Documentation & Governance:**
  - `README.md`: Plain-English, example-first guide covering intuition, math, measured synthetic & Yahoo Finance results, code walkthrough, quickstart, and honest limitations.
  - `LICENSE`: MIT License.
  - `CHANGELOG.md`: Structured project change log linked from `README.md`.

### Fixed
- **Stop-Loss Whipsaw Prevention (`backtest.py`):** Added a `waiting_for_reset` guard after `EXIT_STOP_LOSS` so the strategy stays flat until `|z| <= exit_z` rather than immediately re-entering a broken spread every day.
- **Closing Fee Attribution (`backtest.py`):** Included exit-day turnover fees inside each completed round-trip trade's reported `net_return` in the trade log.

---

## Commit Log Reference

| Date | Commit | Summary |
|---|---|---|
| 2026-12-06 | `c6569f4` | Rewrite `README.md` in clear, example-first intuition style |
| 2026-12-06 | `4e84a50` | Add comprehensive GitHub `README.md` and MIT `LICENSE` |
| 2026-12-06 | `ae72287` | Initial PoC: screener, fee-aware backtest, tests, and Streamlit viewer |
