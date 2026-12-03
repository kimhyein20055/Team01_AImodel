"""
pipeline.py
-----------
End-to-end pipeline shared by the CLI (cli.py) and the web app (app.py).

    user ticker
      -> peer group (same industry / sector)
      -> hourly prices for the last month
      -> pair ranking (correlation + cointegration) -> best peer
      -> spread & z-score
      -> Chronos forecast of the spread
      -> BUY / SELL / HOLD recommendation
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from src.data_loader import DEFAULT_INTERVAL, DEFAULT_PERIOD, load_prices
from src.forecaster import DEFAULT_MODEL, ForecastResult, build_forecaster
from src.peer_finder import PeerGroup, find_peer_group, rank_pairs, select_best_peer
from src.signal_rules import Recommendation, generate_recommendation
from src.spread import SpreadAnalysis, analyze_pair


@dataclass
class PipelineResult:
    """Everything produced by one run, used for printing and plotting."""

    peer_group: PeerGroup
    prices: pd.DataFrame
    pair_table: pd.DataFrame
    analysis: SpreadAnalysis
    forecast: ForecastResult
    recommendation: Recommendation


def run_pipeline(
    ticker: str,
    peer: Optional[str] = None,
    model_name: str = DEFAULT_MODEL,
    horizon: int = 7,
    period: str = DEFAULT_PERIOD,
    interval: str = DEFAULT_INTERVAL,
    offline: bool = False,
    max_candidates: int = 10,
    entry_z: float = 2.0,
    forecaster=None,
    prices: Optional[pd.DataFrame] = None,
) -> PipelineResult:
    """
    Run the full recommendation pipeline for one ticker.

    peer       : force a specific peer instead of searching automatically
    forecaster : reuse an already-loaded forecaster (the web app caches the model)
    prices     : inject a price table directly (used by tests)
    """
    ticker = ticker.upper()

    # ---- Step 1: category & candidate peers ----
    peer_group = find_peer_group(ticker, max_candidates=max_candidates, allow_online_lookup=not offline)
    candidates = [peer.upper()] if peer else peer_group.candidates
    if not candidates:
        raise ValueError(
            f"No peer candidates found for {ticker}. Add it to data/sector_tickers.json or pass --peer."
        )

    # ---- Step 2: hourly prices for target + candidates ----
    if prices is None:
        prices = load_prices([ticker] + candidates, period=period, interval=interval, offline=offline)
    if ticker not in prices.columns:
        raise ValueError(f"Could not load price data for {ticker} (offline={offline}).")
    if len(prices) < 50:
        raise ValueError(f"Only {len(prices)} aligned bars available; at least 50 are needed.")

    # ---- Step 3: rank pairs and pick the best partner ----
    pair_table = rank_pairs(prices, ticker, candidates)
    best_peer = select_best_peer(pair_table)
    if best_peer is None:
        raise ValueError("No suitable peer found: candidates had no usable data or a non-positive hedge ratio.")
    coint_pvalue = float(pair_table.loc[pair_table["peer"] == best_peer, "coint_pvalue"].iloc[0])

    # ---- Step 4: spread statistics ----
    analysis = analyze_pair(prices, ticker, best_peer)

    # ---- Step 5: AI forecast of the spread ----
    forecaster = forecaster or build_forecaster(model_name)
    forecast = forecaster.forecast(analysis.spread, horizon=horizon)

    # ---- Step 6: recommendation ----
    recommendation = generate_recommendation(analysis, forecast, coint_pvalue=coint_pvalue, entry_z=entry_z)

    return PipelineResult(peer_group, prices, pair_table, analysis, forecast, recommendation)
