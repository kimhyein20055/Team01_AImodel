"""
evaluate_forecast.py
--------------------
Model analysis experiment: does Chronos forecast the pair spread better than simple baselines?

Rolling-origin evaluation on the last month of hourly data:
  for each origin t in the evaluation window:
      context  = spread[:t]
      forecast = model.forecast(context, horizon)
      compare with the real spread[t : t + horizon]

Metrics
  MAE        mean absolute error of the median forecast (lower is better)
  coverage   share of real values inside the 10%-90% forecast band (ideal: ~0.80)
  direction  share of origins where the predicted move (up/down at the horizon) was right
  sec/call   average inference time

Usage:
    python scripts/evaluate_forecast.py --ticker NVDA --peer AMD
    python scripts/evaluate_forecast.py --ticker KO --peer PEP --models bolt-tiny bolt-small t5-small baseline-ar1
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow `import src`

from src.data_loader import load_prices
from src.forecaster import build_forecaster
from src.spread import analyze_pair


def evaluate_model(spread: pd.Series, model_name: str, horizon: int, num_origins: int, stride: int) -> dict:
    """Run the rolling-origin evaluation for one model and return its metrics."""
    forecaster = build_forecaster(model_name)
    if hasattr(forecaster, "load"):
        forecaster.load()
    absolute_errors, inside_band, direction_hits, call_times = [], [], [], []

    last_origin = len(spread) - horizon
    origins = range(last_origin - (num_origins - 1) * stride, last_origin + 1, stride)
    for origin in origins:
        context = spread.iloc[:origin]
        actual_future = spread.iloc[origin : origin + horizon].to_numpy()

        start_time = time.perf_counter()
        forecast = forecaster.forecast(context, horizon=horizon)
        call_times.append(time.perf_counter() - start_time)

        median_path = forecast.quantiles[0.5].to_numpy()
        lower_band = forecast.quantiles[0.1].to_numpy()
        upper_band = forecast.quantiles[0.9].to_numpy()

        absolute_errors.extend(np.abs(median_path - actual_future))
        inside_band.extend((actual_future >= lower_band) & (actual_future <= upper_band))
        last_value = float(context.iloc[-1])
        predicted_move = median_path[-1] - last_value
        if predicted_move == 0:  # a flat forecast (e.g. last_value baseline) predicts no direction
            direction_hits.append(np.nan)
        else:
            direction_hits.append(float(np.sign(predicted_move) == np.sign(actual_future[-1] - last_value)))

    return {
        "model": model_name,
        "MAE": float(np.mean(absolute_errors)),
        "coverage_10_90": float(np.mean(inside_band)),
        "direction_acc": float(np.nanmean(direction_hits)) if not np.all(np.isnan(direction_hits)) else np.nan,
        "sec_per_call": float(np.mean(call_times)),
        "origins": len(call_times),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Chronos models and baselines on pair-spread forecasting.")
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--peer", required=True)
    parser.add_argument("--models", nargs="+", default=["bolt-tiny", "bolt-small", "baseline-ar1", "baseline-last_value"])
    parser.add_argument("--horizon", type=int, default=7)
    parser.add_argument("--origins", type=int, default=20, help="number of forecast origins")
    parser.add_argument("--stride", type=int, default=2, help="bars between two origins")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", default=None, help="optional CSV path for the result table")
    arguments = parser.parse_args()

    # ---- Block 1: data and spread ----
    prices = load_prices([arguments.ticker, arguments.peer], offline=arguments.offline)
    analysis = analyze_pair(prices, arguments.ticker.upper(), arguments.peer.upper())
    print(f"Spread {analysis.ticker_a}/{analysis.ticker_b}: {len(analysis.spread)} bars, beta = {analysis.hedge_ratio:.3f}")

    # ---- Block 2: evaluate every model ----
    rows = [
        evaluate_model(analysis.spread, model_name, arguments.horizon, arguments.origins, arguments.stride)
        for model_name in arguments.models
    ]
    result_table = pd.DataFrame(rows).sort_values("MAE")
    print(result_table.round(5).to_string(index=False))

    if arguments.output:
        result_table.to_csv(arguments.output, index=False)
        print(f"Saved to {arguments.output}")


if __name__ == "__main__":
    main()
