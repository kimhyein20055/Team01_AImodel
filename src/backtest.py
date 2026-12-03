"""
backtest.py
-----------
Walk-forward backtest of the spread strategy, with and without the Chronos confirmation filter.

Procedure (no look-ahead):
  1) Estimate the hedge ratio on the first `train_ratio` part of the data only.
  2) On the remaining bars, compute a rolling z-score that uses past bars only.
  3) Enter when |z| >= entry_z (optionally only if the forecaster confirms a reversion);
     exit when |z| <= exit_z or after `max_hold` bars.
  4) Profit of one bar = position * (spread_{t+1} - spread_t), where the spread is in log units,
     so it approximates the return of "long A / short beta*B" (position +1) or the reverse (-1).

The comparison "z-score only" vs "z-score + Chronos" shows whether the AI model adds value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.signal_rules import reversion_probability
from src.spread import compute_spread, estimate_hedge_ratio, rolling_zscore


@dataclass
class BacktestResult:
    """Summary statistics and equity curve of one backtest run."""

    strategy_name: str
    num_trades: int
    win_rate: float
    total_return: float      # sum of log returns (after costs)
    equity_curve: pd.Series  # cumulative log return per bar
    trades: pd.DataFrame


def run_backtest(
    prices: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
    forecaster=None,
    train_ratio: float = 0.4,
    zscore_window: int = 35,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    max_hold: int = 21,
    horizon: int = 7,
    min_revert_probability: float = 0.6,
    cost_per_trade: float = 0.001,
) -> BacktestResult:
    """
    Run the walk-forward backtest.

    forecaster : None -> plain z-score strategy; otherwise a ChronosForecaster/BaselineForecaster
                 whose forecast must confirm the reversion before a trade is opened.
    cost_per_trade : round-trip transaction cost in log-return units (0.001 = 0.1%).
    """
    log_price_a = np.log(prices[ticker_a])
    log_price_b = np.log(prices[ticker_b])

    # ---- Block 1: hedge ratio from the training window only ----
    train_size = int(len(prices) * train_ratio)
    hedge_ratio, intercept = estimate_hedge_ratio(log_price_a.iloc[:train_size], log_price_b.iloc[:train_size])
    pair_spread = compute_spread(log_price_a, log_price_b, hedge_ratio, intercept)
    past_only_z = rolling_zscore(pair_spread, zscore_window)

    # ---- Block 2: simulate positions bar by bar on the test window ----
    positions = pd.Series(0.0, index=pair_spread.index)
    trade_rows = []
    current_position, entry_index, entry_spread = 0, None, None

    start_index = max(train_size, zscore_window)
    for bar in range(start_index, len(pair_spread) - 1):
        z_now = past_only_z.iloc[bar]
        if not np.isfinite(z_now):
            continue

        if current_position == 0:
            if abs(z_now) >= entry_z:
                confirmed = True
                if forecaster is not None:
                    history = pair_spread.iloc[: bar + 1]
                    window_mean = float(pair_spread.iloc[bar - zscore_window + 1 : bar + 1].mean())
                    forecast = forecaster.forecast(history, horizon=horizon)
                    revert_prob = reversion_probability(float(history.iloc[-1]), window_mean, forecast)
                    confirmed = revert_prob >= min_revert_probability
                if confirmed:
                    # z > 0: spread too high -> short the spread (sell A, buy B) -> position -1
                    current_position = -1 if z_now > 0 else 1
                    entry_index, entry_spread = bar, float(pair_spread.iloc[bar])
        else:
            holding_bars = bar - entry_index
            if abs(z_now) <= exit_z or holding_bars >= max_hold:
                trade_return = current_position * (float(pair_spread.iloc[bar]) - entry_spread) - cost_per_trade
                trade_rows.append(
                    {
                        "entry_time": pair_spread.index[entry_index],
                        "exit_time": pair_spread.index[bar],
                        "direction": "long spread (BUY A)" if current_position > 0 else "short spread (SELL A)",
                        "bars_held": holding_bars,
                        "return": trade_return,
                    }
                )
                current_position = 0
        positions.iloc[bar] = current_position

    # ---- Block 3: close any open trade at the last bar ----
    if current_position != 0 and entry_index is not None:
        last_bar = len(pair_spread) - 1
        trade_rows.append(
            {
                "entry_time": pair_spread.index[entry_index],
                "exit_time": pair_spread.index[last_bar],
                "direction": "long spread (BUY A)" if current_position > 0 else "short spread (SELL A)",
                "bars_held": last_bar - entry_index,
                "return": current_position * (float(pair_spread.iloc[last_bar]) - entry_spread) - cost_per_trade,
            }
        )

    # ---- Block 4: equity curve and summary ----
    bar_returns = positions.shift(1).fillna(0.0) * pair_spread.diff().fillna(0.0)
    equity_curve = bar_returns.cumsum().rename("equity")
    trades = pd.DataFrame(trade_rows, columns=["entry_time", "exit_time", "direction", "bars_held", "return"])
    num_trades = len(trades)
    total_return = float(trades["return"].sum()) if num_trades else 0.0
    win_rate = float((trades["return"] > 0).mean()) if num_trades else 0.0

    name = "z-score only" if forecaster is None else f"z-score + {getattr(forecaster, 'model_name', 'AI')}"
    return BacktestResult(name, num_trades, win_rate, total_return, equity_curve, trades)


def compare_strategies(prices: pd.DataFrame, ticker_a: str, ticker_b: str, forecaster=None, **kwargs) -> pd.DataFrame:
    """Run the plain and the AI-filtered backtests and return a comparison table."""
    results = [run_backtest(prices, ticker_a, ticker_b, forecaster=None, **kwargs)]
    if forecaster is not None:
        results.append(run_backtest(prices, ticker_a, ticker_b, forecaster=forecaster, **kwargs))
    return pd.DataFrame(
        [
            {
                "strategy": result.strategy_name,
                "trades": result.num_trades,
                "win_rate": round(result.win_rate, 3),
                "total_log_return": round(result.total_return, 4),
            }
            for result in results
        ]
    )
