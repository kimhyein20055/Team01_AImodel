"""
cache_data.py
-------------
Download hourly prices for demo tickers and their peers into data/cache/ so the
app and the CLI can later run with --offline (e.g. during the live presentation).

Usage:
    python scripts/cache_data.py --tickers NVDA KO JPM XOM
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow `import src`

from src.data_loader import CACHE_DIR, load_prices
from src.peer_finder import find_peer_group


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache 1 month of hourly prices for offline demos.")
    parser.add_argument("--tickers", nargs="+", default=["NVDA", "KO", "JPM", "XOM"])
    parser.add_argument("--max-candidates", type=int, default=10)
    arguments = parser.parse_args()

    for ticker in arguments.tickers:
        # download the ticker together with all of its peer candidates
        peer_group = find_peer_group(ticker, max_candidates=arguments.max_candidates)
        prices = load_prices([ticker] + peer_group.candidates, offline=False, use_cache=True)
        print(f"{ticker}: cached {prices.shape[1]} tickers x {prices.shape[0]} hourly bars")

    print(f"Files saved in {CACHE_DIR}")


if __name__ == "__main__":
    main()
