# Synthetic Sample Dataset (`data/sample/`)

This folder holds a small, self-contained synthetic daily equity dataset (`synthetic_daily_bars.csv`, 1,000 trading days, 6 tickers) so anyone cloning this repository can run the screener, backtest, and tests **offline with zero API keys**.

## Built-In Learning Cases

1. **Banks (`JPM`, `BAC`)** — Genuinely cointegrated pair (mean-reverts with a ~15-day half-life), plus simulated dividends and a 2-for-1 split on `BAC`.
2. **Energy (`XOM`, `CVX`)** — Cointegrated during the training window, then breaks regime during the test period (shows how stop-losses protect against broken pairs).
3. **Consumer Staples (`KO`, `PEP`)** — High daily return correlation (~0.6–0.7), but **not** cointegrated (demonstrates why correlation alone is a trap).
