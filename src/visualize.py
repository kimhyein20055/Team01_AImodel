"""
visualize.py
------------
Plotly figures used by the Streamlit app (and by the optional HTML report of the CLI).
"""

from __future__ import annotations

from typing import List

import pandas as pd
import plotly.graph_objects as go

from src.forecaster import ForecastResult
from src.spread import SpreadAnalysis

# Consistent colors for the two legs of the pair
COLOR_A = "#2563eb"   # user's stock
COLOR_B = "#f97316"   # peer stock
COLOR_AI = "#7c3aed"  # Chronos forecast


def _future_index(last_timestamp: pd.Timestamp, horizon: int) -> pd.DatetimeIndex:
    """Approximate timestamps of future hourly bars (market closures are ignored for display)."""
    return pd.date_range(last_timestamp + pd.Timedelta(hours=1), periods=horizon, freq="h")


def normalized_price_chart(prices: pd.DataFrame, ticker_a: str, ticker_b: str) -> go.Figure:
    """Both prices rebased to 100 at the first bar, so relative moves are comparable."""
    rebased_prices = prices[[ticker_a, ticker_b]] / prices[[ticker_a, ticker_b]].iloc[0] * 100
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=rebased_prices.index, y=rebased_prices[ticker_a], name=ticker_a, line=dict(color=COLOR_A)))
    figure.add_trace(go.Scatter(x=rebased_prices.index, y=rebased_prices[ticker_b], name=ticker_b, line=dict(color=COLOR_B)))
    figure.update_layout(title="Normalized price (start = 100)", yaxis_title="Index", hovermode="x unified", height=360)
    return figure


def zscore_forecast_chart(analysis: SpreadAnalysis, forecast: ForecastResult, entry_z: float = 2.0) -> go.Figure:
    """
    History of the spread z-score plus the Chronos forecast converted into z units.
    Shaded band = 10%-90% forecast interval, dashed line = median forecast.
    """
    future_times = _future_index(analysis.spread.index[-1], forecast.horizon)

    def to_z(values):
        return (values - analysis.spread_mean) / analysis.spread_std

    lower_band = to_z(forecast.quantiles[0.1].to_numpy())
    upper_band = to_z(forecast.quantiles[0.9].to_numpy())
    median_line = to_z(forecast.quantiles[0.5].to_numpy())

    figure = go.Figure()
    figure.add_trace(go.Scatter(x=analysis.zscore.index, y=analysis.zscore, name="z-score", line=dict(color="#111827")))
    # 10-90% band drawn as a filled polygon
    figure.add_trace(
        go.Scatter(
            x=list(future_times) + list(future_times[::-1]),
            y=list(upper_band) + list(lower_band[::-1]),
            fill="toself",
            fillcolor="rgba(124,58,237,0.18)",
            line=dict(width=0),
            name="Chronos 10-90%",
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[analysis.zscore.index[-1]] + list(future_times),
            y=[analysis.current_z] + list(median_line),
            name="Chronos median",
            line=dict(color=COLOR_AI, dash="dash"),
        )
    )
    # trading thresholds
    for level, label in [(entry_z, "SELL A zone"), (-entry_z, "BUY A zone"), (0, "mean")]:
        figure.add_hline(y=level, line=dict(color="#9ca3af", dash="dot"), annotation_text=label, annotation_position="top left")
    figure.update_layout(title="Spread z-score and AI forecast", yaxis_title="z-score", hovermode="x unified", height=420)
    return figure


def pair_ranking_chart(pair_table: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Horizontal bar chart of pair scores (higher = better partner)."""
    top_pairs = pair_table.head(top_n).iloc[::-1]
    figure = go.Figure(
        go.Bar(
            x=top_pairs["score"],
            y=top_pairs["peer"],
            orientation="h",
            marker_color=COLOR_B,
            customdata=top_pairs[["correlation", "coint_pvalue"]],
            hovertemplate="%{y}: score %{x:.3f}<br>corr %{customdata[0]:.2f}, coint p %{customdata[1]:.3f}<extra></extra>",
        )
    )
    figure.update_layout(title="Peer candidates ranked", xaxis_title="Pair score", height=360)
    return figure


def equity_chart(equity_curves: List[pd.Series], names: List[str]) -> go.Figure:
    """Cumulative log-return curves of the backtested strategies."""
    figure = go.Figure()
    for curve, name in zip(equity_curves, names):
        figure.add_trace(go.Scatter(x=curve.index, y=curve, name=name))
    figure.update_layout(title="Backtest: cumulative log return", yaxis_title="log return", hovermode="x unified", height=360)
    return figure
