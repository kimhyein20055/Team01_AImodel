"""
Offline unit tests for the statistics, signal rule, backtest and full pipeline.
Run with:  pytest -q
"""

import numpy as np

from src.backtest import compare_strategies, run_backtest
from src.forecaster import BaselineForecaster
from src.peer_finder import find_peer_group, rank_pairs, select_best_peer
from src.pipeline import run_pipeline
from src.signal_rules import generate_recommendation
from src.spread import analyze_pair, estimate_hedge_ratio


def test_hedge_ratio_recovers_true_beta(synthetic_prices):
    beta, _ = estimate_hedge_ratio(np.log(synthetic_prices["AAA"]), np.log(synthetic_prices["BBB"]))
    assert abs(beta - 1.1) < 0.3


def test_best_peer_is_cointegrated_partner(synthetic_prices):
    pair_table = rank_pairs(synthetic_prices, "AAA", ["BBB", "CCC"])
    assert select_best_peer(pair_table) == "BBB"
    assert pair_table.iloc[0]["coint_pvalue"] < 0.05


def test_zscore_is_standardized(synthetic_prices):
    analysis = analyze_pair(synthetic_prices, "AAA", "BBB")
    assert abs(analysis.zscore.mean()) < 1e-6
    assert abs(analysis.zscore.std(ddof=0) - 1) < 1e-6


def test_recommendation_with_wide_spread(synthetic_prices):
    analysis = analyze_pair(synthetic_prices, "AAA", "BBB")
    forecast = BaselineForecaster("ar1").forecast(analysis.spread, horizon=7)
    recommendation = generate_recommendation(analysis, forecast, coint_pvalue=0.01)
    # spread was pushed up at the end -> A expensive -> SELL A / BUY B
    assert analysis.current_z > 2
    assert recommendation.action_a == "SELL"
    assert recommendation.action_b == "BUY"
    assert 0.0 <= recommendation.revert_probability <= 1.0


def test_forecast_shapes(synthetic_prices):
    analysis = analyze_pair(synthetic_prices, "AAA", "BBB")
    forecast = BaselineForecaster("last_value").forecast(analysis.spread, horizon=5)
    assert forecast.quantiles.shape == (5, 9)
    # quantiles must be ordered
    assert (forecast.quantiles.diff(axis=1).iloc[:, 1:] >= 0).all().all()


def test_backtest_runs(synthetic_prices):
    result = run_backtest(synthetic_prices, "AAA", "BBB")
    assert len(result.equity_curve) == len(synthetic_prices)
    table = compare_strategies(synthetic_prices, "AAA", "BBB", forecaster=BaselineForecaster("ar1"))
    assert len(table) == 2


def test_full_pipeline_offline(synthetic_prices):
    result = run_pipeline(
        "AAA", peer="BBB", prices=synthetic_prices, forecaster=BaselineForecaster("ar1"), offline=True
    )
    assert result.recommendation.ticker_b == "BBB"
    assert result.recommendation.action_a in {"BUY", "SELL", "HOLD", "WATCH"}


def test_peer_group_from_universe():
    group = find_peer_group("NVDA", allow_online_lookup=False)
    assert group.industry == "Semiconductors"
    assert "AMD" in group.candidates
    assert "NVDA" not in group.candidates
