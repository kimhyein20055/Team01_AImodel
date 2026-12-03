"""
stock-spread-ai: AI-assisted pair (spread) trading recommender for US stocks.

Pipeline:
    data_loader -> peer_finder -> spread -> forecaster (Chronos) -> signal -> (backtest)
"""

__version__ = "0.1.0"
