"""Research Agents: (1) Pair Discovery Agent and (2) Outlier Risk Agent.

Design guardrails:
    1. Both agents run strictly on TRAINING-PERIOD data (zero access to unseen test prices).
    2. Default mode is 100% offline/deterministic (no API key required to clone and run).
    3. Optional Live LLM mode (Gemini or OpenAI) lets an LLM propose additional economic
       pair ideas or fundamental risk notes — clearly tagged with an LLM knowledge-cutoff
       disclosure so out-of-sample integrity stays transparent.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests
from statsmodels.tsa.stattools import coint

from pairs_poc.data import SECTORS, SUB_INDUSTRIES, TICKER_TO_SECTOR
from pairs_poc.screener import screen_pairs

# Active Gemini model (gemini-2.0-flash was retired June 2026).
GEMINI_MODEL = "gemini-2.5-flash"
OPENAI_MODEL = "gpt-4o-mini"

# Curated sub-industry economic rationales (used by the built-in Pair Discovery Agent).
_SUB_INDUSTRY_THESIS: dict[str, str] = {
    "Diversified Money-Center Banks": (
        "Direct money-center banking peers exposed to the same yield-curve, net-interest-margin, "
        "consumer-credit, and Federal Reserve capital cycles."
    ),
    "Investment Banking & Capital Markets": (
        "Closest Wall Street investment-banking and wealth-management rivals driven by M&A deal "
        "volumes, trading volatility, and equity underwriting cycles."
    ),
    "Super-Regional Banks": (
        "Comparable U.S. super-regional commercial banks sharing regional deposit-cost, loan-"
        "growth, and commercial real-estate credit sensitivities."
    ),
    "Integrated Oil & Gas Supermajors": (
        "The two canonical U.S. integrated oil supermajors sharing global crude, LNG, upstream "
        "capex, and downstream refining economics."
    ),
    "Upstream Exploration & Production": (
        "Pure-play U.S. upstream oil & gas producers with direct earnings leverage to WTI crude, "
        "natural gas, and shale drilling costs."
    ),
    "Oil Refining & Marketing": (
        "Direct U.S. refining peers whose margins move tightly with gasoline/diesel crack spreads "
        "and refinery utilization rates."
    ),
    "Beverages & Packaged Snacks": (
        "Global consumer staples brands facing the same grocery shelf competition, input-cost "
        "inflation, and defensive valuation multiples."
    ),
    "Household & Personal Products": (
        "Defensive household-goods leaders competing across identical retail channels with shared "
        "pulp, resin, and packaging cost cycles."
    ),
    "Staples & Warehouse Retail": (
        "Scale-advantaged U.S. value retailers competing for the same grocery and household-"
        "essentials shopper wallet."
    ),
}

# Known structural / business-model outlier risks that can snap a historical leash.
_COMPANY_RISK_NOTES: dict[str, str] = {
    "PEP": (
        "PepsiCo earns over half its revenue from snacks (Frito-Lay), unlike pure beverage peers."
    ),
    "KO": "Coca-Cola is a pure-play beverage concentrate model with high non-U.S. FX exposure.",
    "WFC": "Wells Fargo carries unique regulatory/asset-cap overhang compared with peers.",
    "C": "Citigroup has heavier international/restructuring exposure than domestic U.S. banks.",
    "USB": (
        "Super-regional banks face higher deposit-beta and CRE concentration risk on rate shocks."
    ),
    "PNC": (
        "Regional commercial lending & deposit repricing can diverge sharply during bank stress."
    ),
    "GS": "Heavy trading/dealmaking revenue creates abrupt quarterly earnings swings.",
    "MS": "Large wealth-management franchise buffers earnings differently than pure IB peers.",
    "CVX": "Integrated refining/downstream cushion & mega-M&A (e.g., Hess) can distort spreads.",
    "XOM": "Scale, Guyana growth, and M&A activity (e.g., Pioneer) can create multi-year drift.",
    "COP": "Pure upstream E&P has higher crude-price beta and no refining hedge during oil drops.",
    "EOG": "Shale-focused upstream producer sensitive to Permian differentials and natural gas.",
    "SLB": "Oilfield services lags upstream capex cycles and has high international exposure.",
    "MPC": "Refiners suffer sudden crack-spread and turnaround/outage shocks.",
    "VLO": "Independent refiner exposed to Gulf Coast crack spreads and renewable-diesel policy.",
    "PSX": "Midstream & chemicals segments dilute pure refining exposure relative to MPC/VLO.",
    "COST": (
        "Membership-fee model and premium valuation multiple can decouple from traditional retail."
    ),
    "WMT": "Scale grocery/e-commerce mix reacts differently to consumer trade-down cycles.",
}


@dataclass(frozen=True)
class PairSuggestion:
    """One candidate pair proposed by the Pair Discovery Agent for the user to inspect."""

    pair: str
    stock_a: str
    stock_b: str
    sector: str
    sub_industry: str
    thesis: str
    preview_corr: float
    preview_beta: float
    preview_pvalue: float
    preview_half_life: float
    preview_passed: bool
    agent_mode: str = "Built-in Research Agent"


@dataclass(frozen=True)
class RiskFlag:
    """Single outlier risk detected by the Outlier Risk Agent."""

    category: str
    severity: str  # "LOW", "MEDIUM", or "HIGH"
    title: str
    detail: str


@dataclass(frozen=True)
class RiskReport:
    """Full outlier risk assessment produced strictly from training data + structural factors."""

    pair: str
    overall_level: str  # "LOW", "MEDIUM", or "HIGH"
    risk_score: int     # 0 to 100
    summary: str
    flags: tuple[RiskFlag, ...]
    agent_mode: str = "Built-in Risk Agent"


def _clean_text(value: object, fallback: str = "") -> str:
    """Convert JSON string fields safely without turning None into literal 'None'."""
    if value is None:
        return fallback
    text = str(value).strip()
    return text if text else fallback


def _focus_matches(focus_note: str, searchable: str) -> bool:
    """Token/stem match so keywords like 'refiners' or 'investment banks' match naturally."""
    tokens = re.findall(r"[a-z0-9]+", focus_note.lower())
    if not tokens:
        return False
    target = searchable.lower()
    for tok in tokens:
        stem = tok
        if len(stem) > 5 and stem.endswith("ers"):
            stem = stem[:-3]
        elif len(stem) > 4 and stem.endswith("es"):
            stem = stem[:-2]
        elif len(stem) > 3 and stem.endswith("s"):
            stem = stem[:-1]
        if stem not in target:
            return False
    return True


def _call_llm_json(
    prompt: str,
    *,
    provider: str,
    api_key: str,
    timeout_s: int = 20,
) -> dict[str, object] | list[object] | None:
    """Minimal dependency-free JSON call to Gemini or OpenAI REST APIs (header auth)."""
    key = api_key.strip()
    if not key:
        return None

    try:
        if provider == "gemini":
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{GEMINI_MODEL}:generateContent"
            )
            headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.2,
                    "responseMimeType": "application/json",
                },
            }
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
            resp.raise_for_status()
            text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)

        if provider == "openai":
            url = "https://api.openai.com/v1/chat/completions"
            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
            payload = {
                "model": OPENAI_MODEL,
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "Return valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
            }
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"]
            return json.loads(text)
    except Exception:  # noqa: BLE001
        return None
    return None


def _resolve_api_key(provider: str, api_key: str | None) -> str:
    if api_key and api_key.strip():
        return api_key.strip()
    if provider == "gemini":
        return os.environ.get("GEMINI_API_KEY", "").strip()
    if provider == "openai":
        return os.environ.get("OPENAI_API_KEY", "").strip()
    return ""


def _build_thesis(stock_a: str, stock_b: str, sector: str) -> tuple[str, str]:
    sub_a = SUB_INDUSTRIES.get(stock_a, sector)
    sub_b = SUB_INDUSTRIES.get(stock_b, sector)
    if sub_a == sub_b:
        thesis = _SUB_INDUSTRY_THESIS.get(
            sub_a,
            f"Close {sector} peers operating in the same {sub_a} sub-industry.",
        )
        return sub_a, thesis
    return (
        f"{sub_a} vs. {sub_b}",
        f"Cross-sub-industry {sector} pair ({sub_a} vs. {sub_b}) sharing sector macro drivers.",
    )


def discover_candidate_pairs(
    train_prices: pd.DataFrame,
    *,
    screened_df: pd.DataFrame | None = None,
    sector_filter: str = "All",
    focus_note: str = "",
    max_suggestions: int = 6,
    llm_provider: str = "none",
    api_key: str | None = None,
) -> list[PairSuggestion]:
    """Agent 1: Propose economically linked pairs inside Banks, Energy, and Consumer Staples.

    Uses strictly `train_prices` (zero access to test data) to combine economic similarity
    (same sub-industry + focus alignment) with training-period cointegration screening.
    """
    if max_suggestions <= 0:
        return []

    screened = screened_df.copy() if screened_df is not None else screen_pairs(train_prices)
    if screened.empty:
        return []

    if sector_filter != "All":
        screened = screened.loc[screened["sector"] == sector_filter].copy()
        if screened.empty:
            return []

    # Optional Live LLM discretion: ask LLM to select & justify top economic pairs from the pool.
    resolved_key = _resolve_api_key(llm_provider, api_key)
    if llm_provider in ("gemini", "openai") and resolved_key:
        allowed_sectors = (
            {sector_filter: SECTORS[sector_filter]}
            if sector_filter in SECTORS
            else SECTORS
        )
        available_in_train = {
            sec: [t for t in tks if t in train_prices.columns]
            for sec, tks in allowed_sectors.items()
        }
        focus_text = focus_note.strip() or "best economic substitutes across sectors"
        train_end_str = (
            train_prices.index.max().strftime("%Y-%m-%d")
            if not train_prices.empty
            else "the training end date"
        )
        prompt = (
            "You are an equity pairs-trading research analyst.\n"
            f"Allowed industries & tickers: {json.dumps(available_in_train)}.\n"
            f"User focus preference: '{focus_text}'.\n"
            f"Select up to {max_suggestions} SAME-INDUSTRY pairs strictly from the allowed tickers "
            "that have the strongest economic reason to move together. Do NOT forecast future "
            f"returns or cite price outcomes after {train_end_str}.\n"
            'Return JSON: {"pairs": [{"stock_a": "XOM", "stock_b": "CVX", '
            '"thesis": "One concise sentence explaining their shared economic drivers."}]}'
        )
        llm_out = _call_llm_json(prompt, provider=llm_provider, api_key=resolved_key)
        if isinstance(llm_out, dict) and isinstance(llm_out.get("pairs"), list):
            lookup = {row["pair"]: row for _, row in screened.iterrows()}
            rev_lookup = {
                f"{row['stock_b']}/{row['stock_a']}": row for _, row in screened.iterrows()
            }
            llm_suggestions: list[PairSuggestion] = []
            seen: set[str] = set()
            for item in llm_out["pairs"]:
                if not isinstance(item, dict):
                    continue
                a = _clean_text(item.get("stock_a")).upper()
                b = _clean_text(item.get("stock_b")).upper()
                row = lookup.get(f"{a}/{b}")
                if row is None:
                    row = rev_lookup.get(f"{a}/{b}")
                if row is None or str(row["pair"]) in seen:
                    continue
                seen.add(str(row["pair"]))
                sub_label, _ = _build_thesis(
                    str(row["stock_a"]), str(row["stock_b"]), str(row["sector"])
                )
                thesis_text = _clean_text(item.get("thesis"), "Same-sector economic peers.")
                llm_suggestions.append(
                    PairSuggestion(
                        pair=str(row["pair"]),
                        stock_a=str(row["stock_a"]),
                        stock_b=str(row["stock_b"]),
                        sector=str(row["sector"]),
                        sub_industry=sub_label,
                        thesis=thesis_text,
                        preview_corr=float(row["return_corr"]),
                        preview_beta=float(row["hedge_ratio"]),
                        preview_pvalue=float(row["eg_pvalue"]),
                        preview_half_life=float(row["half_life_days"]),
                        preview_passed=bool(row["passed"]),
                        agent_mode=f"Live LLM Agent ({llm_provider.title()})",
                    )
                )
            if llm_suggestions:
                return llm_suggestions[:max_suggestions]

    # Built-in deterministic Pair Discovery Agent (zero API key required).
    focus_clean = focus_note.strip()
    scored_rows: list[tuple[float, PairSuggestion]] = []

    for _, row in screened.iterrows():
        stock_a = str(row["stock_a"])
        stock_b = str(row["stock_b"])
        sector = str(row["sector"])
        sub_label, thesis = _build_thesis(stock_a, stock_b, sector)

        sub_a = SUB_INDUSTRIES.get(stock_a)
        sub_b = SUB_INDUSTRIES.get(stock_b)
        same_sub = sub_a is not None and sub_a == sub_b
        passed = bool(row["passed"])
        pval = float(row["eg_pvalue"])
        corr = float(row["return_corr"])

        # Priority score blends economic similarity (same sub-industry) + training stats.
        score = 0.0
        if same_sub:
            score += 3.0
        if passed:
            score += 4.0
        if np.isfinite(pval):
            score += max(0.0, 1.0 - pval) * 2.0
        if np.isfinite(corr):
            score += max(0.0, corr) * 0.5

        if focus_clean:
            searchable = f"{sector} {sub_label} {stock_a} {stock_b} {thesis}"
            if _focus_matches(focus_clean, searchable):
                score += 5.0

        suggestion = PairSuggestion(
            pair=str(row["pair"]),
            stock_a=stock_a,
            stock_b=stock_b,
            sector=sector,
            sub_industry=sub_label,
            thesis=thesis,
            preview_corr=corr,
            preview_beta=float(row["hedge_ratio"]),
            preview_pvalue=pval,
            preview_half_life=float(row["half_life_days"]),
            preview_passed=passed,
        )
        scored_rows.append((score, suggestion))

    scored_rows.sort(key=lambda item: (-item[0], item[1].preview_pvalue))

    # When viewing all 3 industries without a keyword filter, ensure each industry is
    # represented first before filling remaining slots by overall score.
    if sector_filter == "All" and not focus_clean and max_suggestions >= 3:
        picked: list[PairSuggestion] = []
        used_pairs: set[str] = set()
        for sec in SECTORS:
            for _, sug in scored_rows:
                if sug.sector == sec and sug.pair not in used_pairs:
                    picked.append(sug)
                    used_pairs.add(sug.pair)
                    break
        for _, sug in scored_rows:
            if len(picked) >= max_suggestions:
                break
            if sug.pair not in used_pairs:
                picked.append(sug)
                used_pairs.add(sug.pair)
        return picked[:max_suggestions]

    return [item[1] for item in scored_rows[:max_suggestions]]


def assess_outlier_risks(
    train_prices: pd.DataFrame,
    pair_row: pd.Series | dict[str, object],
    *,
    llm_provider: str = "none",
    api_key: str | None = None,
) -> RiskReport:
    """Agent 2: Identify quantitative & business-model outlier risks that could break the pair.

    Strictly operates on `train_prices` ONLY — never touches the unseen test period.
    """
    stock_a = str(pair_row["stock_a"])
    stock_b = str(pair_row["stock_b"])
    pair_name = f"{stock_a}/{stock_b}"
    alpha = float(pair_row["intercept"])
    beta = float(pair_row["hedge_ratio"])
    spread_mean = float(pair_row["spread_mean"])
    spread_std = float(pair_row["spread_std"])

    if not all(np.isfinite(v) for v in (alpha, beta, spread_mean, spread_std)):
        raise ValueError(f"Non-finite frozen parameters provided for {pair_name}.")

    raw_pair = train_prices[[stock_a, stock_b]].dropna().sort_index()
    if raw_pair.empty:
        raise ValueError(f"No overlapping training prices available for {pair_name}.")
    vals = raw_pair.to_numpy(dtype=float)
    if not (np.isfinite(vals).all() and (vals > 0).all()):
        raise ValueError(f"Non-finite or non-positive training prices found for {pair_name}.")
    df = np.log(raw_pair)
    y = df[stock_a]
    x = df[stock_b]
    spread = y - (alpha + beta * x)

    flags: list[RiskFlag] = []
    score = 0

    # --- Quantitative Check 1: Hedge Ratio Drift (1st half vs 2nd half of training) ---
    mid = len(df) // 2
    if mid >= 40:
        x1, y1 = x.iloc[:mid], y.iloc[:mid]
        x2, y2 = x.iloc[mid:], y.iloc[mid:]
        if float(x1.std(ddof=1)) <= 1e-12 or float(x2.std(ddof=1)) <= 1e-12:
            score += 30
            flags.append(
                RiskFlag(
                    category="Hedge Ratio Drift",
                    severity="HIGH",
                    title="Frozen / zero-variance price leg detected",
                    detail=(
                        f"{stock_b} had flat prices in at least half of training, making the "
                        "hedge ratio undefined."
                    ),
                )
            )
        else:
            beta_first, _ = np.polyfit(x1.to_numpy(), y1.to_numpy(), 1)
            beta_second, _ = np.polyfit(x2.to_numpy(), y2.to_numpy(), 1)
            rel_drift = abs(beta_second - beta_first) / max(abs(beta_first), 1e-6)
            if beta_second <= 0.0:
                score += 30
                flags.append(
                    RiskFlag(
                        category="Hedge Ratio Drift",
                        severity="HIGH",
                        title=(
                            f"Non-positive recent hedge ratio "
                            f"({beta_first:.2f} → {beta_second:.2f})"
                        ),
                        detail=(
                            "In the second half of training, the two stocks stopped moving in "
                            "the same direction (beta <= 0) — not a valid substitute hedge."
                        ),
                    )
                )
            elif rel_drift >= 0.35:
                score += 30
                flags.append(
                    RiskFlag(
                        category="Hedge Ratio Drift",
                        severity="HIGH",
                        title=f"Unstable hedge ratio ({beta_first:.2f} → {beta_second:.2f})",
                        detail=(
                            f"Beta shifted by {rel_drift:.0%} between the first and second half "
                            "of training. A drifting hedge ratio can fail to neutralize swings."
                        ),
                    )
                )
            elif rel_drift >= 0.20:
                score += 15
                flags.append(
                    RiskFlag(
                        category="Hedge Ratio Drift",
                        severity="MEDIUM",
                        title=f"Moderate hedge ratio drift ({beta_first:.2f} → {beta_second:.2f})",
                        detail=(
                            f"Beta changed by {rel_drift:.0%} across training; monitor for "
                            "volatility regime shifts between the two legs."
                        ),
                    )
                )

    # --- Quantitative Check 2: Recent Regime Decay (most recent half of training) ---
    if mid >= 60:
        y_rec, x_rec = y.iloc[mid:], x.iloc[mid:]
        if float(y_rec.std(ddof=1)) <= 1e-12 or float(x_rec.std(ddof=1)) <= 1e-12:
            score += 25
            flags.append(
                RiskFlag(
                    category="Recent Regime Decay",
                    severity="HIGH",
                    title="Recent half contains a frozen/constant price leg",
                    detail="Cannot verify recent cointegration when one leg stopped moving.",
                )
            )
        else:
            rec_beta, rec_alpha = np.polyfit(x_rec.to_numpy(), y_rec.to_numpy(), 1)
            rec_resid = y_rec - (rec_alpha + rec_beta * x_rec)
            if float(rec_resid.std(ddof=1)) <= 1e-12:
                recent_pval = 1.0
            else:
                try:
                    _, recent_pval_raw, _ = coint(y_rec, x_rec)
                    recent_pval = float(recent_pval_raw)
                except ValueError:
                    recent_pval = 1.0

            if not np.isfinite(recent_pval) or recent_pval >= 0.20:
                score += 25
                p_txt = "nan" if not np.isfinite(recent_pval) else f"{recent_pval:.2f}"
                flags.append(
                    RiskFlag(
                        category="Recent Regime Decay",
                        severity="HIGH",
                        title=f"Leash weakened recently (recent p = {p_txt})",
                        detail=(
                            "Even if the full multi-year window looked tied together, the more "
                            "recent half of training shows weak mean reversion — it may already "
                            "be decoupling."
                        ),
                    )
                )
            elif recent_pval >= 0.10:
                score += 12
                flags.append(
                    RiskFlag(
                        category="Recent Regime Decay",
                        severity="MEDIUM",
                        title=f"Borderline recent cointegration (recent p = {recent_pval:.2f})",
                        detail=(
                            "Mean reversion was weaker in the second half of training than earlier."
                        ),
                    )
                )

    # --- Quantitative Check 3: Fat-Tail / Single-Day Spread Shock Risk ---
    spread_changes = spread.diff().dropna()
    change_std = float(spread_changes.std(ddof=1)) if len(spread_changes) > 10 else 0.0
    if change_std > 1e-12:
        shock_z = (spread_changes / change_std).abs()
        n_extreme = int((shock_z >= 4.0).sum())
        max_shock = float(shock_z.max())
        if n_extreme >= 3 or max_shock >= 6.0:
            score += 25
            flags.append(
                RiskFlag(
                    category="Tail / Shock Risk",
                    severity="HIGH",
                    title=f"{n_extreme} extreme 4σ+ spread jumps (max {max_shock:.1f}σ)",
                    detail=(
                        "Sudden single-day spread gaps (earnings surprises, bank stress, or oil "
                        "shocks) can jump right past a stop-loss before you can exit."
                    ),
                )
            )
        elif n_extreme >= 1:
            score += 12
            flags.append(
                RiskFlag(
                    category="Tail / Shock Risk",
                    severity="MEDIUM",
                    title=f"{n_extreme} historical 4σ+ jump(s) (max {max_shock:.1f}σ)",
                    detail="Occasional sharp single-day spread shocks observed during training.",
                )
            )

    # --- Quantitative Check 4: Stretched at End of Training ---
    if spread_std > 1e-12 and not spread.empty:
        end_z = float((spread.iloc[-1] - spread_mean) / spread_std)
        if abs(end_z) >= 2.5:
            score += 20
            flags.append(
                RiskFlag(
                    category="Stretched Start",
                    severity="HIGH",
                    title=f"Already stretched at training end (Z = {end_z:+.2f})",
                    detail=(
                        "The spread finished the training window far from equilibrium — entering "
                        "immediately risks catching a falling knife."
                    ),
                )
            )
        elif abs(end_z) >= 1.75:
            score += 10
            flags.append(
                RiskFlag(
                    category="Stretched Start",
                    severity="MEDIUM",
                    title=f"Moderately stretched entering test (Z = {end_z:+.2f})",
                    detail="Spread sits near the entry band as the test period begins.",
                )
            )

    # --- Structural / Business-Model Asymmetry Checks ---
    sub_a = SUB_INDUSTRIES.get(stock_a)
    sub_b = SUB_INDUSTRIES.get(stock_b)
    if sub_a and sub_b and sub_a != sub_b:
        score += 15
        flags.append(
            RiskFlag(
                category="Business-Model Asymmetry",
                severity="MEDIUM",
                title=f"Different sub-industries ({sub_a} vs. {sub_b})",
                detail=(
                    f"{stock_a} and {stock_b} belong to the same broad sector but different "
                    "sub-industries, so sector-wide shocks can hit them unevenly."
                ),
            )
        )

    company_notes = [
        f"{sym}: {_COMPANY_RISK_NOTES[sym]}"
        for sym in (stock_a, stock_b)
        if sym in _COMPANY_RISK_NOTES
    ]
    if company_notes:
        flags.append(
            RiskFlag(
                category="Structural Fundamentals",
                severity="LOW",
                title="Company-specific drivers to watch",
                detail=" ".join(company_notes),
            )
        )

    # --- Optional Live LLM Outlier-Risk Enrichment ---
    agent_mode = "Built-in Risk Agent"
    resolved_key = _resolve_api_key(llm_provider, api_key)
    if llm_provider in ("gemini", "openai") and resolved_key:
        sector = TICKER_TO_SECTOR.get(stock_a, "Equities")
        prompt = (
            f"You are a risk analyst reviewing a U.S. equity pairs trade between {stock_a} and "
            f"{stock_b} ({sector}). Based ONLY on business-model, M&A, regulatory, or macro "
            "asymmetry (do NOT forecast stock prices), list 2 specific outlier risks that could "
            "permanently break their historical price relationship.\n"
            'Return JSON: {"risks": [{"title": "Short title", "detail": "1 concise sentence."}]}'
        )
        llm_out = _call_llm_json(prompt, provider=llm_provider, api_key=resolved_key)
        if isinstance(llm_out, dict) and isinstance(llm_out.get("risks"), list):
            added_llm = 0
            for item in llm_out["risks"][:2]:
                if not isinstance(item, dict):
                    continue
                title_txt = _clean_text(item.get("title"))
                if not title_txt:
                    continue
                detail_txt = _clean_text(item.get("detail"), "Monitor structural divergence risk.")
                flags.append(
                    RiskFlag(
                        category="LLM Fundamental Note",
                        severity="MEDIUM",
                        title=title_txt,
                        detail=f"{detail_txt} (LLM note — subject to model knowledge cutoff.)",
                    )
                )
                added_llm += 1
            if added_llm > 0:
                agent_mode = f"Hybrid Risk Agent (Quant + {llm_provider.title()})"

    score = min(score, 100)
    if score >= 45:
        overall = "HIGH"
        summary = (
            f"High structural/outlier break risk (score {score}/100): multiple warning signs "
            "detected during training before touching the test year."
        )
    elif score >= 20:
        overall = "MEDIUM"
        summary = (
            f"Moderate outlier risk (score {score}/100): keep strict stop-losses active and watch "
            "the flagged drivers below."
        )
    else:
        overall = "LOW"
        summary = (
            f"Low quantitative outlier risk (score {score}/100): hedge ratio and spread behavior "
            "remained relatively stable across training."
        )

    return RiskReport(
        pair=pair_name,
        overall_level=overall,
        risk_score=score,
        summary=summary,
        flags=tuple(flags),
        agent_mode=agent_mode,
    )
