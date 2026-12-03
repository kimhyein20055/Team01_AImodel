"""
peer_finder.py
--------------
Find stocks in the same category as the user's stock and pick the best pair partner.

Step 1: candidate search  - same industry first, then the rest of the same sector
Step 2: pair ranking      - correlation of hourly log returns + Engle-Granger cointegration test
Step 3: best peer         - the candidate whose spread is most likely to be mean-reverting
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from src.data_loader import PROJECT_ROOT, get_sector_industry
from src.spread import estimate_hedge_ratio, compute_spread, half_life

UNIVERSE_PATH = PROJECT_ROOT / "data" / "sector_tickers.json"


@dataclass
class PeerGroup:
    """Category information and peer candidates for one target ticker."""

    target: str
    sector: Optional[str]
    industry: Optional[str]
    candidates: List[str]


def load_universe(path: Path = UNIVERSE_PATH) -> Dict[str, Dict[str, List[str]]]:
    """Load the curated sector -> industry -> tickers universe (keys starting with '_' are comments)."""
    with open(path, "r", encoding="utf-8") as universe_file:
        raw_universe = json.load(universe_file)
    return {sector: industries for sector, industries in raw_universe.items() if not sector.startswith("_")}


def find_peer_group(
    target: str,
    universe: Optional[Dict[str, Dict[str, List[str]]]] = None,
    max_candidates: int = 10,
    allow_online_lookup: bool = True,
) -> PeerGroup:
    """
    Return the category of `target` and a list of peer candidates.

    Search order:
      1) target listed in the curated universe -> same industry, then same sector
      2) target not listed -> ask yfinance for its sector and use that sector's tickers
    """
    target = target.upper()
    universe = universe or load_universe()

    # ---- Block 1: look for the target inside the curated universe ----
    for sector_name, industries in universe.items():
        for industry_name, industry_tickers in industries.items():
            if target in industry_tickers:
                same_industry = [t for t in industry_tickers if t != target]
                same_sector = [
                    t
                    for other_industry, tickers in industries.items()
                    if other_industry != industry_name
                    for t in tickers
                    if t != target
                ]
                candidates = (same_industry + same_sector)[:max_candidates]
                return PeerGroup(target, sector_name, industry_name, candidates)

    # ---- Block 2: unknown ticker -> map it with yfinance sector metadata ----
    sector_name, industry_name = (None, None)
    if allow_online_lookup:
        sector_name, industry_name = get_sector_industry(target)
    if sector_name in universe:
        sector_tickers = [t for tickers in universe[sector_name].values() for t in tickers if t != target]
        return PeerGroup(target, sector_name, industry_name, sector_tickers[:max_candidates])

    return PeerGroup(target, sector_name, industry_name, [])


def rank_pairs(prices: pd.DataFrame, target: str, candidates: List[str]) -> pd.DataFrame:
    """
    Score every (target, candidate) pair.

    Columns of the returned table:
      peer          candidate ticker
      correlation   correlation of hourly log returns (co-movement)
      coint_pvalue  Engle-Granger p-value (lower = spread more likely mean-reverting)
      hedge_ratio   OLS beta of log(target) on log(peer)
      half_life     estimated bars for the spread to revert halfway to its mean
      score         ranking score (higher = better pair)
    """
    log_prices = np.log(prices)
    log_returns = log_prices.diff().dropna()
    pair_rows = []

    for peer in candidates:
        if peer not in prices.columns or peer == target:
            continue
        # co-movement of returns
        return_correlation = log_returns[target].corr(log_returns[peer])
        # cointegration test on log prices (null hypothesis: NO cointegration)
        try:
            _, coint_pvalue, _ = coint(log_prices[target], log_prices[peer])
        except Exception:
            coint_pvalue = 1.0
        # hedge ratio and mean-reversion speed of the resulting spread
        hedge_ratio, intercept = estimate_hedge_ratio(log_prices[target], log_prices[peer])
        # a valid pair must move in the same direction: skip peers with a non-positive hedge ratio
        if hedge_ratio <= 0:
            continue
        pair_spread = compute_spread(log_prices[target], log_prices[peer], hedge_ratio, intercept)
        spread_half_life = half_life(pair_spread)

        # Score: strong cointegration (small p-value) and high correlation are both rewarded
        pair_score = (1.0 - coint_pvalue) * 0.7 + max(return_correlation, 0.0) * 0.3

        pair_rows.append(
            {
                "peer": peer,
                "correlation": round(float(return_correlation), 4),
                "coint_pvalue": round(float(coint_pvalue), 4),
                "hedge_ratio": round(float(hedge_ratio), 4),
                "half_life": round(float(spread_half_life), 1) if np.isfinite(spread_half_life) else np.inf,
                "score": round(float(pair_score), 4),
            }
        )

    if not pair_rows:
        return pd.DataFrame(columns=["peer", "correlation", "coint_pvalue", "hedge_ratio", "half_life", "score"])
    return pd.DataFrame(pair_rows).sort_values("score", ascending=False).reset_index(drop=True)


def select_best_peer(pair_table: pd.DataFrame) -> Optional[str]:
    """Return the top-ranked peer ticker, or None when no candidate is available."""
    if pair_table.empty:
        return None
    return str(pair_table.iloc[0]["peer"])
