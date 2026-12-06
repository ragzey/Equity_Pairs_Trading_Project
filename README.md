# Equity Pairs Trading — Research Screener & Backtest

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/Tests-5%20passing-brightgreen)

A clean, readable Python proof of concept that screens same-sector U.S. stock pairs for **cointegration** on past training years, then paper-trades them on unseen test years after trading and short-borrowing fees.

> **Disclaimer:** This is an educational research tool and paper-trading simulator — **not** a live trading bot or a claim of guaranteed alpha. Historical cointegration does not guarantee future convergence.

---

## Table of Contents

1. [What This Project Does](#1-what-this-project-does)
2. [The Intuition (Plain English & Concrete Examples)](#2-the-intuition-plain-english--concrete-examples)
3. [The Math (Step by Step, No Black Boxes)](#3-the-math-step-by-step-no-black-boxes)
4. [Measured Results (Synthetic Lab & Real U.S. Stocks)](#4-measured-results-synthetic-lab--real-us-stocks)
5. [The Model & Code Walkthrough](#5-the-model--code-walkthrough)
6. [Quickstart](#6-quickstart)
7. [Honest Limitations & Future v2 Ideas](#7-honest-limitations--future-v2-ideas)

---

## 1. What This Project Does

```mermaid
flowchart LR
    A["1. Load Daily Adj Close Prices (Synthetic Demo or Yahoo Finance)"] --> B["2. Split Past vs. Future (Train vs. Unseen Test)"]
    B --> C["3. Screen Same-Sector Pairs on Train Only (Cointegration + Half-Life)"]
    C --> D["4. Freeze Rules & Trade Unseen Test (Z-Score + Next-Day Lag + Fees)"]
    D --> E["5. Compare Gross vs. Net Returns, Trade Log & Charts"]
```

Instead of hiding everything inside a massive black box, the entire core model lives in **~350 lines across 3 small Python files** (`data.py`, `screener.py`, `backtest.py`) so every financial decision can be inspected and audited:
- **Only compares same-sector stocks** (Banks, Energy, Consumer Staples) so we aren't mining random unrelated pairs.
- **Strictly separates past from future:** pairs, hedge ratios, and Z-score baselines are learned **only** on the training years, and trading signals are lagged by 1 day (`.shift(1)`) so we never trade on a price before seeing it.
- **Deducts real-world frictions:** compares **Gross** returns (before fees) against **Net** returns after trading fees (`5 bps` one-way) and short-borrowing fees (`50 bps/year`).
- **Runs offline out of the box:** ships with a small synthetic demo dataset (`data/sample/`) so anyone can clone and verify the project with zero API keys.

---

## 2. The Intuition (Plain English & Concrete Examples)

### A. The "Person Walking a Dog on a Leash" Idea
Imagine two similar companies in the same industry — like **Chevron (`CVX`)** and **ConocoPhillips (`COP`)**, or **Coke (`KO`)** and **Pepsi (`PEP`)**. Because both react to the same economy and industry shocks, their prices often behave like a person walking a dog on a leash:
- You cannot predict where either stock will be next month.
- **However**, if the leash is real, they rarely stay far apart for long.

When Stock A suddenly surges ahead of Stock B (the leash stretches), you bet they will snap back together:
- **Buy** the lagging ("cheap") stock and **short-sell** the surging ("expensive") stock at the same time.
- Because you are long one stock and short a peer in the same sector, broad market crashes or rallies mostly cancel out — you are betting purely on the **gap between the two stocks**.

---

### B. Why We Regress **Log Prices**, Not Single-Day Returns

Think of two runners on a track:
- **Daily Return** = how fast they ran *this minute* (**speed**).
- **Price** = where they actually are on the track (**position**).

If Runner A runs 10 m/min and Runner B runs 11 m/min, their **speeds** (daily returns) look almost identical — yet after an hour they are **60 meters apart** and drifting farther apart forever!

Even more practically, look at a 3-day example if you tried to trade off **today's daily return gap** (`ret_A - ret_B`):

| Day | Stock A Move | Stock B Move | Today's Return Gap | **Total Price Gap (Log Prices)** |
|---|---|---|---|---|
| **Monday** | +2% (\$102) | +6% (\$106) | **-4%** (Enter: Buy A, Short B) | **-4%** (Enter: Buy A, Short B) |
| **Tuesday** | 0% (\$102) | 0% (\$106) | **0%** *(Looks closed?!)* | **-4%** *(Still stretched — hold!)* |
| **Wednesday** | +4% (\$106.08) | 0% (\$106) | +4% | **0%** *(Actually snapped back — take profit!)* |

- Single-day returns **forget yesterday's gap** (on a quiet Tuesday, `ret_A - ret_B = 0%` even though A is still 4% behind B and you made \$0!).
- **Log prices** (`np.log(price)`) are literally the **running total** of all past daily log returns ($\ln P_t = \ln P_0 + r_1 + r_2 + \dots + r_t$). They put both stocks on a **percentage scale** AND remember the full cumulative gap.
- *Seen in our real Yahoo Finance run:* `JPM/BAC` had **93.4% daily return correlation**, yet **failed cointegration (`p = 0.434`)** because their cumulative price gap drifted apart over time.

---

### C. Why the Hedge Ratio ($\beta$) Does Not Need to Equal 1

If we only kept pairs where $\beta = 1$, we would throw away great same-sector pairs simply because one company is more volatile ("amplified") than the other!

Take **Chevron (`CVX`)** vs. **ConocoPhillips (`COP`)** (which had $\beta \approx 0.54$ in our real 2018–2021 run):
- When oil jumps, **ConocoPhillips (`COP`, wilder)** might move **+20%**, while **Chevron (`CVX`, calmer)** moves **+10%** (half as much → $\beta = 0.50$).
- If you wrongly put equal dollars (+\$100 `CVX`, -\$100 `COP`), an oil rally gives `+$10 - $20 = -$10` — you aren't hedged!
- Instead, put **more money in the calmer stock** and **half as much in the wilder stock** (+\$100 `CVX`, -\$50 `COP`):
  - `CVX` (+10% on \$100) = **+\$10**
  - `COP` (+20% on -\$50) = **-\$10**
  - **Net oil impact = \$0!** ✅

*(Quick shortcut: in `spread = 1 × log(A) - beta × log(B)`, the numbers right in front of A and B — **`1`** and **`-beta`** — tell you the exact dollar ratio!)*

---

## 3. The Math (Step by Step, No Black Boxes)

### Step 1: Find the Normal Price Rule & Daily Gap (`spread`)
On the **training years only**, we fit a straight line between the two stocks' log Adjusted Close prices (`np.polyfit` in `screener.py`):

$$\ln(P_{A,t}) = \alpha + \beta \cdot \ln(P_{B,t}) + \text{spread}_t$$

- **`beta` ($\beta$):** Hedge ratio — when Stock B moves 1%, Stock A normally moves $\beta\%$.
- **`alpha` ($\alpha$):** Starting price-level offset (accounts for different share prices).
- **`spread` ($\text{spread}_t = \ln P_{A,t} - (\alpha + \beta \ln P_{B,t})$):** Today's actual position minus expected position.
  - `spread > 0` → Stock A looks **too expensive** relative to Stock B.
  - `spread < 0` → Stock A looks **too cheap** relative to Stock B.

### Step 2: The Engle–Granger Two-Step Cointegration Test (Regression on the Errors)
Once Step 1 gives us the daily errors (`spread`), Step 2 runs a **second regression on those errors**:

$$\text{Today's Change in Error } (s_t - s_{t-1}) = c + \lambda \cdot (\text{Yesterday's Error } s_{t-1}) + \text{noise}$$

Look at what the slope **`lambda` ($\lambda$)** tells us with a simple example:
- **Real leash (`lambda < 0`, e.g., `-0.50`):**
  - Yesterday's error was **`+10`** → today's change is `-0.50 × (+10) = -5` (pulled **down** toward 0).
  - Yesterday's error was **`-8`** → today's change is `-0.50 × (-8) = +4` (pulled **up** toward 0).
- **No leash (`lambda ≈ 0`, random walk):**
  - Yesterday's error has zero pull on today — today's move is just a 50/50 coin flip.

`statsmodels.tsa.stattools.coint(y, x)` calculates:
- **`eg_tstat`:** Signal-to-noise ratio measuring how confidently $\lambda$ is below zero.
- **`eg_pvalue`:** Chance that two totally random stocks would look this mean-reverting by pure luck. We require **`eg_pvalue < 0.05`**.
- *Why `coint()` instead of a plain Dickey–Fuller test?* Because Step 1 intentionally chose $(\alpha, \beta)$ to squash the errors as flat as possible, random pairs look slightly more mean-reverting than they truly are. `coint()` uses stricter Engle–Granger critical values (roughly `-3.34` instead of `-2.86` at the 5% level) to stop random pairs from sneaking through.

### Step 3: Mean-Reversion Speed (Half-Life)
Using that same pull-back slope $\lambda$, if **5%** of the gap disappears every day ($\lambda = -0.05$), then **95%** (`1 + lam = 0.95`) remains each day:
- Day 0: `100%` → Day 1: `95%` → Day 2: `90.25%` → ... → Day $k$: `(0.95)^k`.

Solving $(1 + \lambda)^{t_{1/2}} = 0.50$ gives the exact **half-life in trading days**:

$$t_{1/2} = \frac{-\ln(2)}{\ln(1 + \lambda)}$$

For $\lambda = -0.05$, $t_{1/2} \approx 13.5$ days. We require **`3 <= half_life <= 60` days** (too fast = daily bounce noise; too slow = capital stuck for months).

### Step 4: Z-Score Trading Rules (On Unseen Test Years)
On the **unseen test split**, we **freeze** $(\alpha, \beta, \mu_{\text{train}}, \sigma_{\text{train}})$ from training and measure how many "normal wiggle sizes" away from zero today's gap is:

$$z_t = \frac{\text{spread}_t - \mu_{\text{train}}}{\sigma_{\text{train}}}$$

| Signal | Rule | What We Do |
|---|---|---|
| **Enter Short Spread (`-1`)** | $+2.0 \le z_t < +3.5$ (while flat) | Short Stock A, Buy Stock B |
| **Enter Long Spread (`+1`)** | $-3.5 < z_t \le -2.0$ (while flat) | Buy Stock A, Short Stock B |
| **Take Profit (`0`)** | $\lvert z_t \rvert \le 0.5$ (in trade) | Close both legs (`EXIT_MEAN_REVERSION`) |
| **Stop-Loss (`0`)** | $\lvert z_t \rvert \ge 3.5$ (in trade) | Close both legs (`EXIT_STOP_LOSS`) & **stay flat until $\lvert z_t \rvert \le 0.5$** |
| **Time-Stop (`0`)** | Held `>= 30` days | Close both legs (`EXIT_MAX_HOLDING`) |

### Step 5: No-Cheating Lag, Beta Sizing & Real-World Fees
1. **Next-Day Execution (`.shift(1)`):** A signal seen at Monday's 4:00 PM close cannot earn Monday's move — `held_pos = target_pos.shift(1)` ensures Monday's decision is held over **Monday close → Tuesday close**.
2. **Beta-Hedged Dollar Weights:** For active direction $d_t \in \{-1, 0, +1\}$, scale `1` and `-beta` so total gross exposure $|w_A| + |w_B| = 100\%$:
   $$w_{A,t} = \frac{d_t}{1 + |\beta|}, \qquad w_{B,t} = \frac{-d_t \beta}{1 + |\beta|}$$
3. **Standard Returns for Portfolio P&L + Explicit Fees:**
   - Standard (simple) returns (`pct_change()`) add cleanly **across stocks** on a single day (whereas log returns add across time). Daily gross return is $R^{\text{gross}}_t = w_{A,t} r_{A,t} + w_{B,t} r_{B,t}$.
   - Subtract **trading fees** (`5 bps = 0.05%`) whenever weights change on entry/exit, and **short-borrow fees** (`50 bps / 252` per day) on whichever leg is shorted:
   $$R^{\text{net}}_t = R^{\text{gross}}_t - \text{tx\_fee}_t - \text{borrow\_fee}_t$$

---

## 4. Measured Results (Synthetic Lab & Real U.S. Stocks)

### A. Offline Synthetic Verification (`python run_demo.py --source synthetic`)
Train: `2019-01-02` → `2021-04-20` (600 days) | Test: `2021-04-21` → `2022-11-01` (400 days)

The bundled synthetic dataset includes 3 built-in test cases with known ground truth:

| Pair | Built-In Ground Truth | Return Corr | Hedge $\beta$ | EG p-value | Half-Life | Screen | OOS Gross | OOS Net | Net Sharpe | Max DD | Trades |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `JPM/BAC` | Truly cointegrated (~15d HL + 2:1 split) | 0.666 | 0.7356 | 0.0481 | 18.3d | **PASS** | +20.07% | **+19.24%** | 2.12 | -2.31% | 6 (100% win) |
| `XOM/CVX` | Cointegrated in train, breaks in test | 0.820 | 0.8862 | 0.0229 | 15.7d | **PASS** | +3.87% | **+3.54%** | 0.78 | -3.37% | 3 (67% win) |
| `KO/PEP` | Correlated random walks (NO leash) | 0.562 | 0.7826 | 0.3819 | 40.1d | **FAIL** | — | — | — | — | Rejected upfront |

*Real bug caught & fixed during testing:* Before adding the stop-loss reset guard (`waiting_for_reset`), `XOM/CVX` stopped out on the regime break and immediately re-entered the next day while `z` was still below `-3.5`, causing **47 whipsaw trades** (`-1.92%` net, `-14.21%` max drawdown). Requiring `|z| <= 0.5` before re-entering cut it to **3 clean trades** (`+3.54%` net, `-3.37%` max drawdown).

### B. Real U.S. Equities Run (`python run_demo.py --source yahoo`)
12 large-cap stocks across Banks, Energy, and Consumer Staples (18 same-sector pairs)  
Train: `2018-01-02` → `2021-12-31` (1,008 days) | Unseen Test: `2022-01-03` → `2024-12-30` (752 days)  
*(Subject to survivorship bias — surviving large-cap tickers only.)*

| Pair | Sector | Return Corr | Hedge $\beta$ | EG p-value | Half-Life | Screen |
|---|---|---:|---:|---:|---:|---|
| **`CVX/COP`** | Energy | 0.846 | 0.5433 | **0.0303** | **23.1d** | **PASS** |
| `XOM/CVX` | Energy | 0.843 | 1.5327 | 0.0975 | 23.3d | FAIL (`p >= 0.05`) |
| `KO/PEP` | Consumer Staples | 0.739 | 0.6865 | 0.0995 | 33.4d | FAIL (`p >= 0.05`) |
| `JPM/BAC` | Banks | **0.934** | 0.9484 | **0.4341** | 61.0d | FAIL (`p >= 0.05`, slow HL) |

- **Unseen Out-of-Sample Result (`CVX/COP`, 2022–2024):**
  - **Gross:** `-0.99%` | **Net:** `-1.58%` | **Net Sharpe:** `-0.09` | **Max Drawdown:** `-7.04%` | **Trades:** `5` (`60%` win rate).
  - **What happened:** Trade #1 entered on `2022-03-03` right into the March 2022 energy shock (`z` spiked to `4.08`), stopped out cleanly in 4 days (`-6.36%`), and stayed safely flat while the relationship stayed broken. Later trades in 2024 recovered most of the loss, but trading + borrow fees kept net return slightly negative.
  - **Key takeaway:** Static cointegration estimated over 2018–2021 did not survive the 2022 macro regime shift — demonstrating honestly why real quant desks re-estimate relationships dynamically and control frictions carefully.

---

## 5. The Model & Code Walkthrough

```text
Equity_Pairs_Trading_Project/
├── src/pairs_poc/
│   ├── __init__.py     # Clean public package exports
│   ├── data.py         # Loads daily Adj Close panel (synthetic CSV or cached Yahoo Finance) + train/test split
│   ├── screener.py     # Log-price OLS, Engle-Granger coint(), half-life, and explainable pass/fail table
│   └── backtest.py     # Frozen-param Z-score state machine, .shift(1) lag, beta sizing, fees, trade log & metrics
├── run_demo.py         # One-command CLI runner + saves interactive Plotly HTML charts to outputs/
├── app.py              # Optional 1-file Streamlit explorer with live threshold & fee sliders
├── tests/
│   └── test_poc.py     # 5 automated tests verifying the core quant guarantees
├── data/sample/
│   └── synthetic_daily_bars.csv  # Small offline demo dataset (no API key needed)
├── pyproject.toml      # Dependencies, pytest, and ruff configuration
├── LICENSE             # MIT License
└── README.md
```

### How Each Module Connects
1. **`src/pairs_poc/data.py`** — Defines the 12-stock universe across 3 sectors (`18` same-sector pairs), loads a clean `(date × ticker)` Adjusted Close panel (already split- and dividend-adjusted), and cuts it chronologically into `(train, test)`.
2. **`src/pairs_poc/screener.py`** — Loops through same-sector pairs on `train` only, fits `beta, alpha = np.polyfit(log_b, log_a, 1)`, runs `coint(log_a, log_b)`, estimates `half_life`, computes `return_corr` for comparison, and freezes `spread_mean` and `spread_std`.
3. **`src/pairs_poc/backtest.py`** — Applies the frozen parameters to `test`, runs the Z-score state machine (with stop-loss reset guard), shifts target positions by 1 day (`held_pos = target_pos.shift(1)`), scales leg weights by `1 / (1 + |beta|)` and `-beta / (1 + |beta|)`, deducts `tx_fee` + `borrow_fee`, and builds the trade log & risk metrics.
4. **`tests/test_poc.py`** — 5 focused tests verifying:
   - Real cointegrated pair passes (`JPM/BAC`) while correlated random-walk trap fails (`KO/PEP`).
   - Corrupting future test prices by `50×` leaves training screening output identical (zero leakage).
   - A sudden jump on Day 5 triggers `ENTER_SHORT` at Day 5 close while `held_pos[5] == 0` and `gross_return[5] == 0` (no same-day cheating).
   - `net_return == gross_return - tx_fee - borrow_fee` to machine precision every day.
   - Hitting a stop-loss stays flat until the spread resets inside `±0.5` (no whipsaw).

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

# 3. Run automated tests & linter
pytest -v
ruff check src tests run_demo.py app.py

# 4. Run the offline synthetic demo (prints tables + saves interactive HTML charts in outputs/)
python run_demo.py --source synthetic

# 5. Run on real Yahoo Finance data (2018-2024, cached locally in gitignored data/raw/)
python run_demo.py --source yahoo

# 6. Launch the interactive Streamlit explorer
streamlit run app.py
```

---

## 7. Honest Limitations & Future v2 Ideas

### Disclosed Limitations (v1)
- **Survivorship Bias (Yahoo Finance):** The 12-stock list uses today's surviving large-cap companies rather than point-in-time historical constituents (failed/delisted companies are not included).
- **Flat Short-Borrow Fee:** Assumes a flat `50 bps/year` general collateral borrow fee rather than historical broker locate data.
- **Single Static Split:** Fits parameters once on the training years rather than updating them periodically.

### Planned v2 Extensions
- **Rolling Walk-Forward Engine:** Re-screen and re-estimate $(\alpha, \beta)$ every quarter (`63` trading days) using a rolling `252`-day formation window.
- **Multiple-Testing Control:** Add Benjamini–Hochberg False Discovery Rate (FDR) adjustment when scaling to `100+` pairs.
- **Portfolio Risk Caps:** Combine overlapping pairs with gross exposure, single-ticker, sector, and ADV liquidity caps.
- **Distance-Method Baseline:** Benchmark Engle–Granger against the classic Gatev, Goetzmann, & Rouwenhorst (2006) normalized-price distance method.
