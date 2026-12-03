"""
cli.py
------
Command-line demo of the AI spread-trading recommender.

Examples
--------
    python cli.py --ticker NVDA
    python cli.py --ticker KO --peer PEP --model bolt-tiny --horizon 7
    python cli.py --ticker NVDA --backtest
    python cli.py --ticker NVDA --offline        # use data cached in data/cache/
"""

import argparse
import sys

from src.forecaster import DEFAULT_MODEL, MODEL_PRESETS, build_forecaster
from src.pipeline import run_pipeline

DISCLAIMER = "Educational project - NOT financial advice."


def parse_arguments() -> argparse.Namespace:
    """Define and parse command-line options."""
    parser = argparse.ArgumentParser(description="AI-assisted spread trading recommender (Chronos-Bolt).")
    parser.add_argument("--ticker", required=True, help="US stock ticker, e.g. NVDA")
    parser.add_argument("--peer", default=None, help="force a specific peer ticker instead of auto search")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"forecast model: {', '.join(MODEL_PRESETS)} or baseline-ar1 / baseline-last_value",
    )
    parser.add_argument("--horizon", type=int, default=7, help="forecast horizon in hourly bars (7 ~ 1 trading day)")
    parser.add_argument("--entry-z", type=float, default=2.0, help="z-score threshold to open a trade")
    parser.add_argument("--min-revert", type=float, default=0.6, help="minimum P(revert) required by the AI filter")
    parser.add_argument("--offline", action="store_true", help="use cached CSV data only (no network)")
    parser.add_argument("--backtest", action="store_true", help="also run the walk-forward backtest")
    return parser.parse_args()


def print_section(title: str) -> None:
    """Print a simple section header."""
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


def main() -> int:
    arguments = parse_arguments()
    forecaster = build_forecaster(arguments.model)

    # ---- Block 1: run the pipeline ----
    print(f"Loading data and model ({arguments.model}) for {arguments.ticker.upper()} ...")
    try:
        result = run_pipeline(
            arguments.ticker,
            peer=arguments.peer,
            horizon=arguments.horizon,
            offline=arguments.offline,
            entry_z=arguments.entry_z,
            forecaster=forecaster,
        )
    except ValueError as error:
        print(f"Error: {error}")
        return 1

    group, analysis, recommendation = result.peer_group, result.analysis, result.recommendation

    # ---- Block 2: print the report ----
    print_section("Category")
    print(f"Sector: {group.sector}   Industry: {group.industry}")
    print(f"Data  : {len(result.prices)} hourly bars, {result.prices.index[0]:%Y-%m-%d} -> {result.prices.index[-1]:%Y-%m-%d %H:%M}")

    print_section("Peer ranking (top 5)")
    print(result.pair_table.head(5).to_string(index=False))

    print_section(f"Spread {analysis.ticker_a} vs {analysis.ticker_b}")
    print(f"Hedge ratio (beta): {analysis.hedge_ratio:.3f}")
    print(f"Current z-score   : {analysis.current_z:+.2f}")
    print(f"Half-life         : {analysis.half_life:.1f} bars")

    print_section(f"Spread forecast ({result.forecast.model_name})")
    print(result.forecast.quantiles[[0.1, 0.5, 0.9]].round(5).to_string())

    print_section("RECOMMENDATION")
    print(f">>> {recommendation.headline()}   (confidence: {recommendation.confidence})")
    print(f"P(revert) = {recommendation.revert_probability:.0%}, expected z = {recommendation.expected_z:+.2f}")
    print(recommendation.reason)

    # ---- Block 3: optional backtest ----
    if arguments.backtest:
        from src.backtest import compare_strategies

        print_section("Backtest (walk-forward, last 60% of the month)")
        print(compare_strategies(result.prices, analysis.ticker_a, analysis.ticker_b, forecaster=forecaster, min_revert_probability=arguments.min_revert).to_string(index=False))

    print(f"\n{DISCLAIMER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
