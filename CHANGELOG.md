# Changelog

All notable changes to this repository are documented here in reverse chronological order.
For full line-by-line diffs, see the [GitHub Commit History](https://github.com/ragzey/Equity_Pairs_Trading_Project/commits/main).

---

## [0.3.1] - 2026-12-10

### Fixed
- **Yahoo Cache Safety & Split-Safe Refresh (`data.py`):**
  - Checked date-range coverage **per ticker** (instead of whole-DataFrame min/max) and replaced refreshed ticker columns over their full union span so `Adj Close` never splices across stock splits or dividends.
  - Added strict validation for empty/blank ticker lists, `start > end`, `train_ratio` bounds, corrupt 0-byte CSV caches, and all-NaN Yahoo responses (never overwriting a valid cache with bad data).
- **Degenerate-Series Screening Guards (`screener.py`):**
  - Rejected frozen/constant price legs (`std <= 1e-12`) and exact collinear spreads cleanly (`passed=False`, `eg_pvalue=1.0`) instead of crashing or emitting false passes; hardened `estimate_half_life()` against constant lags and `LinAlgError`.
  - Scoped finiteness/positivity validation to candidate tickers only, sorted input indices chronologically, and formatted boundary half-lives to 2 decimals so values like `2.96d` never print as `3.0d outside [3, 60]`.
- **Backtest Accounting, Last-Day Exits & Precision (`backtest.py`):**
  - Charged closing turnover fees and preserved true `EXIT_*` exit reasons when a held trade closes on the final day of the test window (instead of dropping the closing fee and mislabeling `TEST_WINDOW_END`).
  - Separated adverse stop-loss from profitable overshoot across zero (still activating the reset guard on `|z| >= stop_loss_z` dislocations), preserved full float precision on total returns, computed `win_rate` from unrounded `equity_change`, guarded single-day test volatility, and hardened `BacktestConfig` against `NaN`/`inf` and `bool`/non-`int` `max_holding_days`.
- **Live LLM Model, Auth & Risk-Agent Hardening (`agents.py`):**
  - Migrated retired `gemini-2.0-flash` to `gemini-2.5-flash` and moved the Gemini API key from URL query parameters to the `x-goog-api-key` HTTP header.
  - Sanitized JSON `null`/whitespace LLM fields (preventing literal `"None"` cards or blank flags), updated the discovery prompt dynamically to the actual training cutoff year, fixed token/stem focus matching (`"refiners"`, `"investment banks"`, `"retail"`), guarded `max_suggestions <= 0`, and hardened `assess_outlier_risks` against constant legs, collinear recent halves, negative recent beta, and invalid prices.
- **GUI & CLI Polish (`app.py`, `run_demo.py`, `pyproject.toml`, `README.md`):**
  - Made PnL Leaderboard and Trade Log numeric columns truly sortable via `st.column_config.NumberColumn`, suppressed unexecuted last-day `ENTER_*` triangles on charts, fixed `$0` neutral KPI delta coloring and `-$0` formatting, cached Live LLM calls across unrelated slider drags, surfaced fallback banners for both Agent 1 and Agent 2, fixed Practice Lab wording, and guarded short-history CLI splits cleanly.
  - Bumped `pyproject.toml` to `0.3.1` with `streamlit>=1.50,<2.0`, removed stale `src/pairs_screener.egg-info/`, updated stale `README.md` metrics, and expanded automated coverage to **21 passing tests** (`tests/test_poc.py`, `tests/test_agents.py`).

---

## [0.3.0] - 2026-12-08

### Added
- **Two Research Agents (`src/pairs_poc/agents.py`):**
  - **Agent 1 — Pair Discovery Agent (`discover_candidate_pairs`):** Suggests economically linked same-industry pairs across Banks, Energy, and Consumer Staples with plain-English theses for the user to select and test (sector-diverse top picks, zero API key required, plus optional Gemini/OpenAI Live LLM toggle).
  - **Agent 2 — Outlier Risk Agent (`assess_outlier_risks`):** Audits any selected pair strictly on training data (zero test-period peek) for **Hedge Ratio Drift**, **Recent Regime Decay**, **4σ+ Tail/Shock Jumps**, **Stretched Entry Starts**, and **Business-Model Asymmetry** (`LOW / MEDIUM / HIGH` risk score 0–100).
- **Agent & Regression Tests (`tests/test_agents.py`, `tests/test_poc.py`):** Added tests verifying 3-industry bounds, shock/drift detection, zero future leakage, `NaN`-safe half-life estimation, and compounded dollar-P&L reconciliation (9 total tests passing).

### Fixed
- **Trade Log Dollar Reconciliation (`backtest.py`, `app.py`):** Recorded exact compounded `equity_change` per trade so individual trade dollar profits in `See Every Trade` sum identically to `Ending Balance - Starting Cash`.
- **Half-Life `NaN` Alignment (`screener.py`):** Aligned lagged spread and daily spread diff together before `.dropna()` so internal `NaN` gaps never cause length-mismatch errors in `np.polyfit`, and preserved full float precision on `alpha`/`beta` internally.
- **Yahoo Cache Date-Range Guard (`data.py`):** Verified local CSV cache spans the requested `[start, end]` dates (not just column names) before short-circuiting downloads.
- **Streamlit Button-Dropdown Sync & Chart Markers (`app.py`):** Bound pair buttons and `st.selectbox` via `on_click` callback state sync (preventing stale index/double-click glitches), separated green Buy vs. red Short triangle markers, and added a clear fallback banner if Live LLM mode is chosen without a valid API key.

### Changed
- **Updated Real-Market Window & Universe (`data.py`, `run_demo.py`, `app.py`):**
  - Shifted default Yahoo Finance window to **`2020–2024` Training (5 years) → `2025` Unseen Test (1 year)**.
  - Expanded the same 3 industries (Banks, Energy, Consumer Staples) from 12 → **24 large-cap stocks** (84 candidate pairs) with sub-industry metadata.
  - Integrated an automatic **Out-of-Sample PnL Leaderboard** (ranking passing or all industry pairs from highest to lowest Net PnL), configurable **Max Trade Length (Days)** (`5–90d`) and **Backtest Test Length** (`3m / 6m / 1yr`), interactive **Pair Discovery cards**, the **Outlier Risk Card**, and a dynamic **Model Assumptions & Explanations** section into the Streamlit GUI (`app.py`).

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
