"""Step 2: Screen same-sector pairs for cointegration strictly on training-period prices.

Key idea ("person walking a dog on a leash"):
    - Correlation only asks if two stocks move in the same direction on the same days.
    - Cointegration (Engle-Granger) asks if the gap between their log prices stays
      tethered to a stable equilibrium over time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from pairs_poc.data import get_candidate_pairs


def estimate_half_life(spread: pd.Series) -> float:
    """Estimate how many trading days it takes a stretched spread to revert halfway to its mean.

    Fits the discrete mean-reversion model:
        spread[t] - spread[t-1] = c + lambda * spread[t-1] + error
    When -1 < lambda < 0, half_life = -ln(2) / ln(1 + lambda).
    Returns inf if the spread is constant, non-finite, or not mean-reverting (lambda >= 0).
    """
    aligned = pd.DataFrame({"lag": spread.shift(1), "delta": spread.diff()}).dropna()
    if len(aligned) < 10:
        return float("inf")

    lag_arr = aligned["lag"].to_numpy(dtype=float)
    delta_arr = aligned["delta"].to_numpy(dtype=float)
    if not (np.isfinite(lag_arr).all() and np.isfinite(delta_arr).all()):
        return float("inf")
    if float(np.std(lag_arr, ddof=1)) <= 1e-12:
        return float("inf")

    try:
        lam, _ = np.polyfit(lag_arr, delta_arr, 1)
    except np.linalg.LinAlgError:
        return float("inf")

    if not np.isfinite(lam) or lam >= 0.0 or (1.0 + lam) <= 0.0:
        return float("inf")
    return float(-np.log(2.0) / np.log(1.0 + lam))


def _format_half_life_reason(half_life: float, min_hl: float, max_hl: float) -> str:
    """Format half-life with enough decimals so boundary rejections never look contradictory."""
    if not np.isfinite(half_life):
        hl_text = "inf"
    elif abs(half_life - min_hl) < 0.05 or abs(half_life - max_hl) < 0.05:
        hl_text = f"{half_life:.2f}d"
    else:
        hl_text = f"{half_life:.1f}d"
    return f"half_life={hl_text} outside [{min_hl:.0f}, {max_hl:.0f}]"


def screen_pairs(
    train_prices: pd.DataFrame,
    *,
    max_pvalue: float = 0.05,
    min_half_life: float = 3.0,
    max_half_life: float = 60.0,
) -> pd.DataFrame:
    """Screen all same-sector pairs using ONLY `train_prices` and return an explainable table.

    Returns one row per candidate pair with:
      - hedge_ratio (beta) and intercept (alpha) from OLS on log prices (full float precision)
      - eg_pvalue from the Engle-Granger cointegration test
      - half_life_days (estimated snap-back speed)
      - return_corr (daily return correlation, shown for comparison against cointegration!)
      - spread_mean and spread_std (frozen training stats used later for out-of-sample Z-scores)
      - passed (bool) and reason (plain-English pass/fail explanation)
    """
    prices_sorted = train_prices.sort_index()
    candidate_pairs = get_candidate_pairs(prices_sorted.columns)
    if not candidate_pairs:
        return pd.DataFrame()

    # Validate finiteness and strict positivity only on columns actually participating in pairs.
    used_cols = sorted({t for _, a, b in candidate_pairs for t in (a, b)})
    used_vals = prices_sorted[used_cols].to_numpy(dtype=float)
    non_null = used_vals[~np.isnan(used_vals)]
    if non_null.size > 0 and (not np.isfinite(non_null).all() or (non_null <= 0).any()):
        raise ValueError("All candidate stock prices must be finite and strictly positive.")

    log_prices = np.log(prices_sorted[used_cols])
    rows: list[dict[str, object]] = []

    for sector, stock_a, stock_b in candidate_pairs:
        pair_df = log_prices[[stock_a, stock_b]].dropna()
        if len(pair_df) < 60:
            continue

        y = pair_df[stock_a]
        x = pair_df[stock_b]

        # Reject frozen/constant stock legs before regression so dead tickers can never PASS.
        if float(x.std(ddof=1)) <= 1e-12 or float(y.std(ddof=1)) <= 1e-12:
            rows.append(
                {
                    "pair": f"{stock_a}/{stock_b}",
                    "sector": sector,
                    "stock_a": stock_a,
                    "stock_b": stock_b,
                    "n_obs": len(pair_df),
                    "return_corr": 0.0,
                    "hedge_ratio": 0.0,
                    "intercept": 0.0,
                    "eg_tstat": 0.0,
                    "eg_pvalue": 1.0,
                    "half_life_days": float("inf"),
                    "spread_mean": 0.0,
                    "spread_std": 0.0,
                    "passed": False,
                    "reason": "constant price series (zero variance)",
                }
            )
            continue

        # 1) OLS regression: log(A) = alpha + beta * log(B) + spread
        beta, alpha = np.polyfit(x.to_numpy(), y.to_numpy(), 1)
        beta_f = float(beta)
        alpha_f = float(alpha)
        spread = y - (alpha_f + beta_f * x)
        spread_mean = float(spread.mean())
        spread_std = float(spread.std(ddof=1))

        # 2) Daily return correlation (shown alongside cointegration to highlight the difference)
        corr_raw = y.diff().corr(x.diff())
        return_corr = float(corr_raw) if pd.notna(corr_raw) and np.isfinite(corr_raw) else 0.0

        # Reject collinear/zero-variance spreads (untradeable because z-score divides by std).
        if not np.isfinite(spread_std) or spread_std <= 1e-12:
            rows.append(
                {
                    "pair": f"{stock_a}/{stock_b}",
                    "sector": sector,
                    "stock_a": stock_a,
                    "stock_b": stock_b,
                    "n_obs": len(pair_df),
                    "return_corr": round(return_corr, 3),
                    "hedge_ratio": beta_f,
                    "intercept": alpha_f,
                    "eg_tstat": 0.0,
                    "eg_pvalue": 1.0,
                    "half_life_days": float("inf"),
                    "spread_mean": spread_mean,
                    "spread_std": 0.0,
                    "passed": False,
                    "reason": "zero spread variance (collinear legs)",
                }
            )
            continue

        # 3) Engle-Granger cointegration test (null hypothesis: NO cointegration)
        try:
            eg_tstat_raw, eg_pvalue_raw, _ = coint(y, x)
            eg_tstat = float(eg_tstat_raw)
            eg_pvalue = float(eg_pvalue_raw)
        except ValueError:
            eg_tstat = 0.0
            eg_pvalue = 1.0

        # 4) Mean-reversion speed (half-life in trading days)
        half_life = estimate_half_life(spread)

        # 5) Transparent fail-closed pass/fail checks
        reasons: list[str] = []
        if not np.isfinite(eg_pvalue) or eg_pvalue >= max_pvalue:
            p_str = "nan" if not np.isfinite(eg_pvalue) else f"{eg_pvalue:.3f}"
            reasons.append(f"p={p_str} >= {max_pvalue}")
        if not np.isfinite(beta_f) or beta_f <= 0.0:
            reasons.append(f"beta={beta_f:.2f} <= 0")
        if not (min_half_life <= half_life <= max_half_life):
            reasons.append(_format_half_life_reason(half_life, min_half_life, max_half_life))

        passed = len(reasons) == 0
        rows.append(
            {
                "pair": f"{stock_a}/{stock_b}",
                "sector": sector,
                "stock_a": stock_a,
                "stock_b": stock_b,
                "n_obs": len(pair_df),
                "return_corr": round(return_corr, 3),
                "hedge_ratio": beta_f,
                "intercept": alpha_f,
                "eg_tstat": round(eg_tstat, 3) if np.isfinite(eg_tstat) else 0.0,
                "eg_pvalue": round(eg_pvalue, 4) if np.isfinite(eg_pvalue) else 1.0,
                "half_life_days": round(half_life, 1) if np.isfinite(half_life) else float("inf"),
                "spread_mean": spread_mean,
                "spread_std": spread_std,
                "passed": passed,
                "reason": "PASS" if passed else "; ".join(reasons),
            }
        )

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values(["passed", "eg_pvalue"], ascending=[False, True]).reset_index(
        drop=True
    )
