"""
spread.py
---------
Statistical core of spread (pair) trading.

Definitions used in this project (A = user's stock, B = peer stock):
    log(A_t) = alpha + beta * log(B_t) + e_t          (OLS regression)
    spread_t = log(A_t) - beta * log(B_t) - alpha     (= residual e_t)
    z_t      = (spread_t - mean(spread)) / std(spread)

Interpretation:
    z >> 0  -> A is expensive relative to B (spread is unusually wide)
    z << 0  -> A is cheap relative to B
Spread trading bets that z will revert back to 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def estimate_hedge_ratio(log_price_a: pd.Series, log_price_b: pd.Series) -> tuple[float, float]:
    """
    Estimate (beta, alpha) of log_price_a = alpha + beta * log_price_b with ordinary least squares.

    beta is the hedge ratio: how many units of B (in log terms) offset one unit of A.
    """
    design_matrix = np.column_stack([np.ones(len(log_price_b)), log_price_b.to_numpy()])
    (alpha, beta), *_ = np.linalg.lstsq(design_matrix, log_price_a.to_numpy(), rcond=None)
    return float(beta), float(alpha)


def compute_spread(
    log_price_a: pd.Series, log_price_b: pd.Series, hedge_ratio: float, intercept: float = 0.0
) -> pd.Series:
    """Return the spread series: log(A) - beta * log(B) - alpha."""
    return (log_price_a - hedge_ratio * log_price_b - intercept).rename("spread")


def zscore(spread: pd.Series) -> pd.Series:
    """Standardize the spread with its full-window mean and standard deviation."""
    spread_std = spread.std(ddof=0)
    if spread_std == 0 or not np.isfinite(spread_std):
        return pd.Series(0.0, index=spread.index, name="zscore")
    return ((spread - spread.mean()) / spread_std).rename("zscore")


def rolling_zscore(spread: pd.Series, window: int = 35) -> pd.Series:
    """
    Z-score that only uses the past `window` bars (no look-ahead).

    35 hourly bars ~= 5 trading days. Used in charts and in the backtest.
    """
    rolling_mean = spread.rolling(window).mean()
    rolling_std = spread.rolling(window).std(ddof=0)
    return ((spread - rolling_mean) / rolling_std).rename("rolling_zscore")


def half_life(spread: pd.Series) -> float:
    """
    Estimate the mean-reversion half-life (in bars) with an AR(1) regression:
        delta_spread_t = lambda * spread_{t-1} + c
        half_life      = -ln(2) / lambda
    Returns np.inf when the spread is not mean-reverting (lambda >= 0).
    """
    lagged_spread = spread.shift(1).dropna()
    spread_change = spread.diff().dropna()
    lagged_spread, spread_change = lagged_spread.align(spread_change, join="inner")
    if len(lagged_spread) < 3:
        return np.inf
    design_matrix = np.column_stack([lagged_spread.to_numpy(), np.ones(len(lagged_spread))])
    (reversion_speed, _), *_ = np.linalg.lstsq(design_matrix, spread_change.to_numpy(), rcond=None)
    if reversion_speed >= 0:
        return np.inf
    return float(-np.log(2) / reversion_speed)


@dataclass
class SpreadAnalysis:
    """All spread statistics for one (A, B) pair, ready for the forecaster and the UI."""

    ticker_a: str
    ticker_b: str
    hedge_ratio: float
    intercept: float
    spread: pd.Series
    zscore: pd.Series
    rolling_zscore: pd.Series
    spread_mean: float
    spread_std: float
    half_life: float

    @property
    def current_z(self) -> float:
        """Latest z-score value (the main input of the trading rule)."""
        return float(self.zscore.iloc[-1])

    @property
    def current_spread(self) -> float:
        """Latest spread value."""
        return float(self.spread.iloc[-1])


def analyze_pair(prices: pd.DataFrame, ticker_a: str, ticker_b: str, rolling_window: int = 35) -> SpreadAnalysis:
    """Run the full spread analysis for columns `ticker_a` and `ticker_b` of a price table."""
    log_price_a = np.log(prices[ticker_a])
    log_price_b = np.log(prices[ticker_b])

    hedge_ratio, intercept = estimate_hedge_ratio(log_price_a, log_price_b)
    pair_spread = compute_spread(log_price_a, log_price_b, hedge_ratio, intercept)

    return SpreadAnalysis(
        ticker_a=ticker_a,
        ticker_b=ticker_b,
        hedge_ratio=hedge_ratio,
        intercept=intercept,
        spread=pair_spread,
        zscore=zscore(pair_spread),
        rolling_zscore=rolling_zscore(pair_spread, rolling_window),
        spread_mean=float(pair_spread.mean()),
        spread_std=float(pair_spread.std(ddof=0)),
        half_life=half_life(pair_spread),
    )
