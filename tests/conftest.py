"""
Shared pytest fixtures: SYNTHETIC hourly prices (no network needed).

AAA and BBB are built to be cointegrated (AAA follows BBB plus a mean-reverting gap),
CCC is an independent random walk. This lets us check that the pipeline picks the right peer.
"""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_prices() -> pd.DataFrame:
    random_generator = np.random.default_rng(seed=42)
    num_bars = 150  # ~1 month of hourly bars
    timestamps = pd.date_range("2026-11-02 09:30", periods=num_bars, freq="h", tz="America/New_York")

    # common driver (random walk in log space)
    log_b = np.log(100) + np.cumsum(random_generator.normal(0, 0.004, num_bars))

    # mean-reverting AR(1) gap between A and B -> cointegration
    gap = np.zeros(num_bars)
    for bar in range(1, num_bars):
        gap[bar] = 0.85 * gap[bar - 1] + random_generator.normal(0, 0.004)
    gap[-3:] += 0.03  # push the spread wide at the end so a signal can trigger
    log_a = 0.2 + 1.1 * log_b + gap

    # unrelated stock
    log_c = np.log(50) + np.cumsum(random_generator.normal(0, 0.006, num_bars))

    return pd.DataFrame({"AAA": np.exp(log_a), "BBB": np.exp(log_b), "CCC": np.exp(log_c)}, index=timestamps)
