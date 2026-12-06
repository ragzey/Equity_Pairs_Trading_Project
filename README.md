# Equity Pairs Trading — Research Screener & Backtest

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/Tests-5%20passing-brightgreen)

A clean, reproducible Python proof of concept that screens same-sector U.S. equity pairs for **cointegration** on past training data and evaluates a pre-specified **Z-score paper-trading rule** out of sample after trading and short-borrowing fees.

> **Disclaimer:** This is an educational quantitative research screener and paper-trading simulator — **not** an automated live trading bot or proof of persistent market edge. Historical cointegration does not guarantee future convergence.

---

## Table of Contents

1. [What This Project Does](#1-what-this-project-does)
2. [The Intuition (Plain English)](#2-the-intuition-plain-english)
3. [The Math Behind the Model](#3-the-math-behind-the-model)
4. [Measured Results (Synthetic Lab & Real U.S. Equities)](#4-measured-results-synthetic-lab--real-us-equities)
5. [Code & Architecture Walkthrough](#5-code--architecture-walkthrough)
6. [Quickstart](#6-quickstart)
7. [Honest Limitations & Planned v2 Extensions](#7-honest-limitations--planned-v2-extensions)

---

## 1. What This Project Does

```mermaid
flowchart LR
    A["1. Load Daily Adj Close Prices (Synthetic Demo or Yahoo Finance)"] --> B["2. Strict Chronological Split (Train vs. Unseen Test)"]
    B --> C["3. Screen Same-Sector Pairs on Train Only (Engle–Granger + Half-Life)"]
    C --> D["4. Freeze Parameters & Paper-Trade Unseen Test (Z-Score + t+1 Lag + Fees)"]
    D --> E["5. Report Gross vs. Net Metrics, Trade Log & Interactive Charts"]
```

The project is intentionally kept lean (**~350 lines of core logic across 3 modules**) so every modeling assumption, equation, and line of code is transparent and easy to audit:

- **No look-ahead bias:** Pair selection, hedge ratios ($\alpha, \beta$), and Z-score scaling ($\mu, \sigma$) are estimated **strictly on the training split** and frozen before touching unseen test data. Execution signals are lagged by 1 trading day (`.shift(1)`).
- **Explainable screening:** Every candidate pair receives explicit diagnostics (`return_corr`, `hedge_ratio`, `eg_pvalue`, `half_life_days`) and a plain-English pass/fail reason — never an opaque black-box score.
- **Friction-aware backtesting:** Reports both **Gross** (before fees) and **Net** performance after one-way trading costs (`5 bps`) and daily short-borrowing costs (`50 bps/year`), plus a stop-loss reset guard to prevent whipsaw re-entries.
- **Zero-key reproducibility:** Includes a small deterministic synthetic dataset in `data/sample/` with known ground-truth regimes so anyone can clone and run the full pipeline and test suite offline.

---

## 2. The Intuition (Plain English)

### The "Person Walking a Dog on a Leash" Idea
Think of two economically similar companies in the same industry — like **Chevron (`CVX`)** and **ConocoPhillips (`COP`)**, or **Coca-Cola (`KO`)** and **Pepsi (`PEP`)**. Because both face similar macro and industry forces, their prices often behave like a person walking a dog on a leash:
- Individually, both wander unpredictably (you cannot forecast where either stock will be next month).
- Together, if the "leash" is real, the **gap** between them rarely stays stretched for long.

When Stock A temporarily surges ahead of Stock B, a pairs trader bets on convergence:
- **Short** the surging ("expensive") stock and **buy** the lagging ("cheap") stock simultaneously.
- Because you are long one stock and short a similar stock in the same sector, broad market moves mostly cancel out — your profit or loss depends on whether the **relative gap** closes.

### Why Correlation ≠ Cointegration
- **Correlation** measures whether two stocks move in the same direction *today* (daily return moves). Two stocks can have **>90% daily return correlation** and still slowly drift apart forever if one consistently outperforms by a small amount each day.
- **Cointegration** tests whether the **cumulative price gap** stays tethered to a stable equilibrium over time.
- *Seen directly in our real Yahoo Finance run:* `JPM/BAC` had **93.4% daily return correlation** across 2018–2021, yet **failed cointegration (`p = 0.434`)**!

### Why the Hedge Ratio ($\beta$) Does Not Need to Equal 1
Two related companies often have different volatilities. If Stock A (`CVX`) normally moves **+1%** whenever Stock B (`COP`) moves **+2%**, then $\beta \approx 0.50$. Rather than discarding the pair, we put **half as many dollars** in the more volatile stock (`COP`) as in the calmer stock (`CVX`) so shared sector swings still cancel out to \$0.

---

## 3. The Math Behind the Model

### Step 1: Log-Price Regression (Hedge Ratio & Spread)
Inside the **training window only**, we take natural logarithms of Adjusted Close prices (so differences measure percentage moves on a common scale, and corporate actions like splits/dividends do not create artificial jumps) and fit OLS:

$$\ln(P_{A,t}) = \alpha + \beta \ln(P_{B,t}) + s_t$$

- $\beta$ (**hedge ratio**): percentage sensitivity of Stock A to Stock B.
- $\alpha$ (**intercept**): baseline price-level offset between the two tickers.
- $s_t = \ln(P_{A,t}) - (\alpha + \beta \ln(P_{B,t}))$ (**spread**): the cumulative mispricing gap on day $t$.
  - *Why log prices instead of single-day returns?* Because $\ln(P_t) = \ln(P_0) + \sum_{k=1}^{t} r_k$ is the **running total** of past daily log returns. Single-day returns forget yesterday's gap and cannot tell whether a spread has actually reverted to equilibrium.

### Step 2: Engle–Granger Two-Step Cointegration Test
To test whether $s_t$ is genuinely mean-reverting (stationary) rather than a drifting random walk, we run a second regression on the spread itself (Augmented Dickey–Fuller test on the residuals):

$$\Delta s_t = c + \lambda s_{t-1} + \text{lagged terms} + u_t$$

- **Null hypothesis ($\lambda = 0$):** Yesterday's spread has zero pull on today's change (no leash).
- **Mean reversion ($\lambda < 0$):** Positive spreads tend to fall back down; negative spreads tend to rise back up.
- Because Step 1 already estimated $(\alpha, \beta)$ to minimize residual variance, standard ADF cutoffs are too lenient. We use `statsmodels.tsa.stattools.coint`, which applies stricter **Engle–Granger / MacKinnon critical values**, and require **`eg_pvalue < 0.05`**.

### Step 3: Mean-Reversion Half-Life
Using that same pull-back slope $\lambda$ (where $1 + \lambda$ is the fraction of the gap remaining after 1 day), the number of trading days required for a stretched spread to decay halfway back to zero solves $(1 + \lambda)^{t_{1/2}} = 0.5$:

$$t_{1/2} = \frac{-\ln(2)}{\ln(1 + \lambda)}$$

For example, if 5% of the gap disappears each day ($\lambda = -0.05$), then $t_{1/2} \approx 13.5$ trading days. We filter for **`3 <= half_life <= 60` days** (excluding ultra-noisy 1-day microstructure bounce and overly slow spreads).

### Step 4: Out-of-Sample Z-Score & Trading State Machine
On the **unseen test split**, we compute $s_t$ using the **frozen** training $(\alpha, \beta)$ and standardize it using the **frozen** training spread mean and standard deviation $(\mu_{\text{train}}, \sigma_{\text{train}})$:

$$z_t = \frac{s_t - \mu_{\text{train}}}{\sigma_{\text{train}}}$$

| Rule | Condition | Action |
|---|---|---|
| **Enter Short Spread** (`-1`) | $+2.0 \le z_t < +3.5$ (while flat) | Short Stock A, Buy Stock B |
| **Enter Long Spread** (`+1`) | $-3.5 < z_t \le -2.0$ (while flat) | Buy Stock A, Short Stock B |
| **Take Profit** (`0`) | $\lvert z_t \rvert \le 0.5$ (while in trade) | Close both legs (`EXIT_MEAN_REVERSION`) |
| **Stop-Loss** (`0`) | $\lvert z_t \rvert \ge 3.5$ (while in trade) | Close both legs (`EXIT_STOP_LOSS`) & **wait until $\lvert z_t \rvert \le 0.5$** before re-entering |
| **Time-Stop** (`0`) | Held `>= 30` trading days | Close both legs (`EXIT_MAX_HOLDING`) |

### Step 5: Next-Day Execution, Beta-Hedged Sizing & Frictions
1. **No-cheating lag:** Signals computed at day $t-1$'s close set the position held over $(t-1 \to t)$ via `held_pos = target_pos.shift(1)`. Day $t$'s signal never earns day $t$'s return.
2. **Beta-hedged gross-scaled weights:** For active direction $d_t \in \{-1, 0, +1\}$, leg weights normalize total gross exposure to `1.0x` ($|w_A| + |w_B| = 1$):
   $$w_{A,t} = \frac{d_t}{1 + |\beta|}, \qquad w_{B,t} = \frac{-d_t \beta}{1 + |\beta|}$$
3. **Portfolio P&L & Costs:** Because **standard (simple) returns** add linearly across assets in a portfolio on a single date, daily gross return is:
   $$R^{\text{gross}}_t = w_{A,t} r_{A,t} + w_{B,t} r_{B,t}$$
   We then deduct explicit trading fees on leg turnover (`5 bps` one-way) and daily accrued short-borrow fees on the short leg (`50 bps / 252` per day):
   $$R^{\text{net}}_t = R^{\text{gross}}_t - \text{Turnover}_t \cdot \frac{5}{10{,}000} - \text{ShortNotional}_t \cdot \frac{50}{10{,}000 \times 252}$$

---

## 4. Measured Results (Synthetic Lab & Real U.S. Equities)

### A. Offline Synthetic Verification (`python run_demo.py --source synthetic`)
Train: `2019-01-02` → `2021-04-20` (600 days) | Test: `2021-04-21` → `2022-11-01` (400 days)

The bundled dataset encodes 3 known regimes to prove the screener and risk rules behave correctly:

| Pair | Built-In Ground Truth | Return Corr | Hedge $\beta$ | EG p-value | Half-Life | Screen | OOS Gross | OOS Net | Net Sharpe | Max DD | Trades |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `JPM/BAC` | Genuinely cointegrated (~15d HL + 2:1 split) | 0.666 | 0.7356 | 0.0481 | 18.3d | **PASS** | +20.07% | **+19.24%** | 2.12 | -2.31% | 6 (100% win) |
| `XOM/CVX` | Cointegrated in train, breaks regime in test | 0.820 | 0.8862 | 0.0229 | 15.7d | **PASS** | +3.87% | **+3.54%** | 0.78 | -3.37% | 3 (67% win) |
| `KO/PEP` | Correlated random walks (NO cointegration) | 0.562 | 0.7826 | 0.3819 | 40.1d | **FAIL** | — | — | — | — | Rejected upfront |

*Key engineering validation:* When `XOM/CVX` broke regime out of sample, the stop-loss reset guard exited cleanly once at `-3.32%` and stayed flat while the spread drifted past `z = -5`, avoiding a 47-trade whipsaw that otherwise caused `-14.21%` drawdown.

### B. Live U.S. Equities Run (`python run_demo.py --source yahoo`)
12 large-cap stocks across Banks, Energy, and Consumer Staples (18 same-sector pairs)  
Train: `2018-01-02` → `2021-12-31` (1,008 days) | Unseen Test: `2022-01-03` → `2024-12-30` (752 days)  
*(Subject to survivorship bias — surviving large-cap tickers only.)*

- **Selected Pairs Table (Highlights from 18 Screened Pairs):**

| Pair | Sector | Return Corr | Hedge $\beta$ | EG p-value | Half-Life | Screen Result |
|---|---|---:|---:|---:|---:|---|
| **`CVX/COP`** | Energy | 0.846 | 0.5433 | **0.0303** | **23.1d** | **PASS** |
| `XOM/CVX` | Energy | 0.843 | 1.5327 | 0.0975 | 23.3d | FAIL (`p >= 0.05`) |
| `KO/PEP` | Consumer Staples | 0.739 | 0.6865 | 0.0995 | 33.4d | FAIL (`p >= 0.05`) |
| `JPM/BAC` | Banks | **0.934** | 0.9484 | **0.4341** | 61.0d | FAIL (`p >= 0.05`, slow HL) |

- **Unseen Out-of-Sample Result (`CVX/COP`, 2022–2024):**
  - **Gross Return:** `-0.99%` | **Net Return:** `-1.58%` | **Net Sharpe:** `-0.09` | **Max Drawdown:** `-7.04%` | **Trades:** `5` (`60%` win rate).
  - **What happened:** The first trade entered on `2022-03-03` right into the March 2022 global energy shock (`z` spiked to `4.08`), triggered `EXIT_STOP_LOSS` in 4 days (`-6.36%`), and the reset guard kept the strategy safely flat during the broken regime. Later trades in 2024 recovered most of the loss, but frictions left the net result slightly negative.
  - **Research takeaway:** A static cointegrating relationship estimated on 2018–2021 did **not** persist unchanged across the 2022 macro regime shift — motivating rolling walk-forward re-estimation in v2.

---

## 5. Code & Architecture Walkthrough

```text
Equity_Pairs_Trading_Project/
├── src/pairs_poc/
│   ├── __init__.py     # Clean public package exports
│   ├── data.py         # Loads Adj Close (synthetic CSV or cached Yahoo Finance) & train/test split
│   ├── screener.py     # OLS log-price regression, Engle–Granger coint(), half-life, pass/fail table
│   └── backtest.py     # Z-score state machine, stop-loss reset, .shift(1) lag, beta sizing, fees, metrics
├── run_demo.py         # One-command CLI runner + Plotly chart generator (saves HTML to outputs/)
├── app.py              # Interactive 1-file Streamlit explorer with live threshold & fee sliders
├── tests/
│   └── test_poc.py     # 5 unit tests (ground truth, zero leakage, t+1 lag, exact fees, no whipsaw)
├── data/sample/
│   └── synthetic_daily_bars.csv  # Small offline demo dataset (no API key required)
├── pyproject.toml      # Pinned dependencies, pytest, and ruff configuration
└── README.md
```

### What the Automated Tests Prove (`tests/test_poc.py`)
1. `test_screener_finds_real_pair_and_rejects_correlated_trap` — confirms `JPM/BAC` passes with accurate $\beta$ while correlated-but-non-cointegrated `KO/PEP` fails.
2. `test_screener_has_no_future_leakage` — corrupts all future test prices by `50×` and proves training-period screening output is bit-for-bit unchanged.
3. `test_backtest_enforces_next_day_execution_lag` — proves a sudden price jump on Day 5 triggers a signal at Day 5's close while `held_pos[5] == 0` and `gross_return[5] == 0`.
4. `test_backtest_fee_accounting_is_exact` — proves `net_return == gross_return - tx_fee - borrow_fee` to `1e-12` every single day.
5. `test_stop_loss_does_not_whipsaw_reenter` — proves hitting a stop-loss stays flat until the spread resets inside `±0.5`.

---

## 6. Quickstart

```powershell
# 1. Clone and create a virtual environment
git clone https://github.com/ragzey/Equity_Pairs_Trading_Project.git
cd Equity_Pairs_Trading_Project
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install package and dependencies
pip install -e ".[all]"

# 3. Run automated verification suite & linter
pytest -v
ruff check src tests run_demo.py app.py

# 4. Run the offline synthetic demo (prints tables + saves charts to outputs/)
python run_demo.py --source synthetic

# 5. Run on real Yahoo Finance data (2018-2024, cached locally in gitignored data/raw/)
python run_demo.py --source yahoo

# 6. Launch the interactive Streamlit web app
streamlit run app.py
```

---

## 7. Honest Limitations & Planned v2 Extensions

### Disclosed Limitations (v1)
- **Survivorship Bias (Yahoo Finance):** The 12-ticker universe consists of surviving large-cap U.S. equities rather than point-in-time historical index constituents (delisted/failed firms are absent).
- **Short-Borrow Assumption:** Shorting costs are modeled with a flat annual rate (`50 bps/yr` general collateral assumption) rather than historical locate availability or hard-to-borrow fee feeds.
- **Static Single Split:** Parameters are fit once on a multi-year training period rather than periodically refreshed.

### Planned v2 Roadmap
- **Rolling Walk-Forward Engine:** Re-screen and re-estimate $(\alpha, \beta)$ every quarter (`63` trading days) on a rolling `252`-day formation window.
- **Multiple-Testing Control:** Add Benjamini–Hochberg False Discovery Rate (FDR) adjustment when scaling to a larger universe (`100+` pairs).
- **Multi-Pair Portfolio Risk Caps:** Aggregate overlapping pairs with single-ticker, sector, and liquidity (ADV participation) caps.
- **Reference Distance Baseline:** Compare Engle–Granger cointegration head-to-head against the Gatev, Goetzmann, & Rouwenhorst (2006) normalized-price distance method.

---

## References
- Engle, R. F., & Granger, C. W. J. (1987). *Co-Integration and Error Correction: Representation, Estimation, and Testing*. Econometrica.
- Gatev, E., Goetzmann, W. N., & Rouwenhorst, K. G. (2006). *Pairs Trading: Performance of a Relative-Value Arbitrage Rule*. Review of Financial Studies.
- `statsmodels` Engle–Granger cointegration documentation: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.coint.html
