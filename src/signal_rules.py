"""
signal_rules.py
---------------
Turn the spread statistics (z-score) and the Chronos forecast into a BUY / SELL / HOLD recommendation.

Decision rule (A = user's stock, B = peer):
  1) Statistical trigger : |z| >= entry_z (default 2.0) means the spread is unusually wide.
  2) AI confirmation     : Chronos must predict that the spread moves BACK toward its mean.
                           P(revert) is read from the forecast quantiles at the horizon.
  3) Action              : z >= +entry_z and confirmed -> SELL A / BUY B  (A is relatively expensive)
                           z <= -entry_z and confirmed -> BUY A / SELL B  (A is relatively cheap)
                           trigger but not confirmed   -> HOLD (AI disagrees)
                           watch_z <= |z| < entry_z    -> WATCH
                           otherwise                   -> HOLD

(Named signal_rules.py instead of signal.py to avoid clashing with Python's built-in `signal` module.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.forecaster import ForecastResult
from src.spread import SpreadAnalysis


@dataclass
class Recommendation:
    """Final output shown to the user."""

    action_a: str              # BUY / SELL / HOLD / WATCH for the user's stock
    action_b: str              # opposite leg for the peer stock ("-" when no trade)
    ticker_a: str
    ticker_b: str
    current_z: float
    expected_z: float          # z-score implied by the median forecast at the horizon
    revert_probability: float  # model-implied probability that the spread moves toward its mean
    confidence: str            # High / Medium / Low
    reason: str                # human-readable explanation

    def headline(self) -> str:
        """One-line summary, e.g. 'SELL NVDA / BUY AMD'."""
        if self.action_b == "-":
            return f"{self.action_a} {self.ticker_a}"
        return f"{self.action_a} {self.ticker_a} / {self.action_b} {self.ticker_b}"


def reversion_probability(current_spread: float, spread_mean: float, forecast: ForecastResult) -> float:
    """
    Estimate P(spread at horizon is closer to the mean side than today) from forecast quantiles.

    The quantile values at the horizon describe the forecast CDF F. We interpolate F(current_spread):
      spread above mean -> reverting means going DOWN -> P = F(current_spread)
      spread below mean -> reverting means going UP   -> P = 1 - F(current_spread)
    Values beyond the 0.1 / 0.9 quantiles are clipped to 0.05 / 0.95.
    """
    horizon_quantiles = forecast.quantiles_at_horizon()
    quantile_levels = np.asarray(horizon_quantiles.index, dtype=float)
    quantile_values = np.sort(horizon_quantiles.to_numpy(dtype=float))  # guard against crossing

    if current_spread <= quantile_values[0]:
        cdf_at_current = 0.05
    elif current_spread >= quantile_values[-1]:
        cdf_at_current = 0.95
    else:
        cdf_at_current = float(np.interp(current_spread, quantile_values, quantile_levels))

    return cdf_at_current if current_spread >= spread_mean else 1.0 - cdf_at_current


def generate_recommendation(
    analysis: SpreadAnalysis,
    forecast: ForecastResult,
    coint_pvalue: Optional[float] = None,
    entry_z: float = 2.0,
    watch_z: float = 1.0,
    min_revert_probability: float = 0.6,
) -> Recommendation:
    """Apply the decision rule described in the module docstring."""
    current_z = analysis.current_z
    ticker_a, ticker_b = analysis.ticker_a, analysis.ticker_b

    # ---- Block 1: read the AI forecast ----
    revert_prob = reversion_probability(analysis.current_spread, analysis.spread_mean, forecast)
    expected_z = (
        (forecast.median_at_horizon - analysis.spread_mean) / analysis.spread_std
        if analysis.spread_std > 0
        else 0.0
    )
    ai_confirms = revert_prob >= min_revert_probability
    model_label = forecast.model_name.split("/")[-1]  # e.g. "chronos-bolt-small"
    pair_is_cointegrated = coint_pvalue is None or coint_pvalue < 0.05

    # ---- Block 2: apply the trading rule ----
    action_a, action_b = "HOLD", "-"
    if abs(current_z) >= entry_z and ai_confirms:
        if current_z > 0:
            action_a, action_b = "SELL", "BUY"
            reason = (
                f"{ticker_a} is expensive relative to {ticker_b} (z = {current_z:+.2f}). "
                f"{model_label} expects the spread to narrow (P(revert) = {revert_prob:.0%}, "
                f"expected z after {forecast.horizon}h = {expected_z:+.2f})."
            )
        else:
            action_a, action_b = "BUY", "SELL"
            reason = (
                f"{ticker_a} is cheap relative to {ticker_b} (z = {current_z:+.2f}). "
                f"{model_label} expects the spread to recover (P(revert) = {revert_prob:.0%}, "
                f"expected z after {forecast.horizon}h = {expected_z:+.2f})."
            )
    elif abs(current_z) >= entry_z:
        reason = (
            f"The spread is wide (z = {current_z:+.2f}) but {model_label} does not confirm a reversion "
            f"(P(revert) = {revert_prob:.0%} < {min_revert_probability:.0%}). Wait for confirmation."
        )
    elif abs(current_z) >= watch_z:
        action_a = "WATCH"
        side = "expensive" if current_z > 0 else "cheap"
        reason = (
            f"{ticker_a} is slightly {side} versus {ticker_b} (z = {current_z:+.2f}), "
            f"below the entry threshold of {entry_z:.1f}."
        )
    else:
        reason = f"The spread is close to its average (z = {current_z:+.2f}); no relative mispricing."

    # ---- Block 3: confidence level ----
    if action_a in ("BUY", "SELL") and revert_prob >= 0.75 and pair_is_cointegrated:
        confidence = "High"
    elif action_a in ("BUY", "SELL"):
        confidence = "Medium" if pair_is_cointegrated else "Low"
    else:
        confidence = "-"
    if not pair_is_cointegrated:
        reason += f" Warning: weak cointegration (p = {coint_pvalue:.2f}), the pair may not mean-revert."

    return Recommendation(
        action_a=action_a,
        action_b=action_b,
        ticker_a=ticker_a,
        ticker_b=ticker_b,
        current_z=current_z,
        expected_z=float(expected_z),
        revert_probability=float(revert_prob),
        confidence=confidence,
        reason=reason,
    )
