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
    Returns inf if the spread is not mean-reverting (lambda >= 0).
    """
    aligned = pd.DataFrame({"lag": spread.shift(1), "delta": spread.diff()}).dropna()
    if len(aligned) < 10:
        return float("inf")

    lam, _ = np.polyfit(aligned["lag"].to_numpy(), aligned["delta"].to_numpy(), 1)
    if lam >= 0.0 or (1.0 + lam) <= 0.0:
        return float("inf")
    return float(-np.log(2.0) / np.log(1.0 + lam))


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
    if (train_prices.dropna(how="all") <= 0).any().any():
        raise ValueError("All stock prices must be strictly positive before taking logarithms.")

    log_prices = np.log(train_prices)
    candidate_pairs = get_candidate_pairs(train_prices.columns)
    rows: list[dict[str, object]] = []

    for sector, stock_a, stock_b in candidate_pairs:
        pair_df = log_prices[[stock_a, stock_b]].dropna()
        if len(pair_df) < 60:
            continue

        y = pair_df[stock_a]
        x = pair_df[stock_b]

        # 1) OLS regression: log(A) = alpha + beta * log(B) + spread
        beta, alpha = np.polyfit(x.to_numpy(), y.to_numpy(), 1)
        beta_f = float(beta)
        alpha_f = float(alpha)
        spread = y - (alpha_f + beta_f * x)

        # 2) Engle-Granger cointegration test (null hypothesis: NO cointegration)
        eg_tstat, eg_pvalue, _ = coint(y, x)

        # 3) Mean-reversion speed (half-life in trading days)
        half_life = estimate_half_life(spread)

        # 4) Daily return correlation (shown alongside cointegration to highlight the difference)
        return_corr = float(y.diff().corr(x.diff()))

        # 5) Transparent pass/fail checks
        reasons: list[str] = []
        if eg_pvalue >= max_pvalue:
            reasons.append(f"p={eg_pvalue:.3f} >= {max_pvalue}")
        if beta_f <= 0.0:
            reasons.append(f"beta={beta_f:.2f} <= 0")
        if not (min_half_life <= half_life <= max_half_life):
            hl_text = "inf" if not np.isfinite(half_life) else f"{half_life:.1f}d"
            reasons.append(
                f"half_life={hl_text} outside [{min_half_life:.0f}, {max_half_life:.0f}]"
            )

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
                "eg_tstat": round(float(eg_tstat), 3),
                "eg_pvalue": round(float(eg_pvalue), 4),
                "half_life_days": round(half_life, 1) if np.isfinite(half_life) else float("inf"),
                "spread_mean": float(spread.mean()),
                "spread_std": float(spread.std(ddof=1)),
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
