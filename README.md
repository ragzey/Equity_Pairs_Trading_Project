# Equity Pairs Trading — Research Screener & Backtest (Proof of Concept)

A clean, readable Python proof of concept that screens same-sector U.S. equity pairs for cointegration on past data and evaluates a pre-specified Z-score paper-trading rule out of sample after trading and short-borrowing fees.

> **Disclaimer:** This is an educational research tool and paper-trading simulation — not an automated trading system or proof of persistent market edge.

## How the Strategy Works (Plain English)

1. **Same-Sector Pairing:** Only compare economically similar stocks (Banks, Energy, Consumer Staples) so we aren't mining random unrelated tickers.
2. **Cointegration Screen (Training Period Only):** Unlike simple return correlation, the Engle–Granger test checks whether two stocks' log prices stay "tethered on a leash" (`p < 0.05`) and estimates the **hedge ratio** ($\beta$) and **mean-reversion half-life** (`3–60 days`).
3. **Z-Score Signal (Unseen Test Period):** Freezing the training hedge ratio, mean, and standard deviation:
   - Enter when $|z| \ge 2.0$ (buy the cheap stock, short $\beta$ units of the expensive stock)
   - Take profit when $|z| \le 0.5$
   - Stop-loss when $|z| \ge 3.5$ or after `30` trading days
4. **No Look-Ahead & Explicit Frictions:** Signals from close `t-1` are held over `(t-1 -> t)` via `.shift(1)`. Every backtest compares **Gross** returns against **Net** returns after `5 bps` one-way trading fees and `50 bps/year` short-borrow fees.

## Project Structure (~350 Lines of Core Code)

```text
src/pairs_poc/
  data.py        # Loads Adj Close (bundled synthetic demo or cached Yahoo Finance)
  screener.py    # Engle-Granger cointegration, OLS hedge ratio, and half-life on train data
  backtest.py    # Frozen-parameter Z-score state machine, beta sizing, fees, and trade log
run_demo.py      # One-command CLI runner + saves interactive Plotly HTML charts to outputs/
app.py           # Optional 1-file Streamlit explorer
tests/test_poc.py
data/sample/     # Small synthetic dataset (runs offline with zero API keys)
```

## Quickstart

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[all]"

# Run automated tests
pytest -v

# Run the offline synthetic demo (prints tables + saves interactive charts in outputs/)
python run_demo.py --source synthetic

# Or run on live Yahoo Finance data (2018-2024, cached locally in gitignored data/raw/)
python run_demo.py --source yahoo

# Optional: open the interactive browser app
streamlit run app.py
```

## Honest Limitations (Disclosed Upfront)

- **Survivorship Bias (Yahoo Finance):** The 12-stock list reflects surviving large-cap tickers rather than point-in-time historical constituents.
- **Short-Borrow Assumption:** Modeled as a flat annual rate (`50 bps/yr` default) rather than historical locate/hard-to-borrow feeds.
- **Single Train/Test Split (v1):** This PoC uses one chronological train/test split for clarity. Natural v2 extensions include rolling walk-forward re-estimation, multi-pair portfolio risk caps, and Benjamini–Hochberg multiple-testing adjustments.
