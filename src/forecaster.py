"""
forecaster.py
-------------
Wrapper around the pre-trained Amazon Chronos / Chronos-Bolt time-series foundation models.

Model source code : https://github.com/amazon-science/chronos-forecasting
Pre-trained weights: https://huggingface.co/amazon (downloaded automatically on first use)

Input  : 1-D context series (here: the pair spread, ~140 hourly values)
Output : probabilistic forecast for the next `horizon` steps
         -> quantiles 0.1 ... 0.9 (shape: horizon x 9) and a point forecast (median)

Two model families are supported:
  * Chronos-Bolt (default) - patches the input, normalizes it (instance norm), runs a T5 encoder
                             and a single decoder step that DIRECTLY outputs 9 quantiles for
                             up to 64 future steps. Fast; runs fine on CPU.
  * Chronos (T5)           - scales the input by its mean absolute value, quantizes values into
                             4096 bins (tokens) and samples future tokens autoregressively like a
                             language model; quantiles are computed from the sampled paths.

A simple statistical baseline (no AI) is also provided for comparison and for offline tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# Short names exposed in the CLI / UI -> HuggingFace model ids
MODEL_PRESETS: Dict[str, str] = {
    "bolt-tiny": "amazon/chronos-bolt-tiny",    # ~9M parameters
    "bolt-mini": "amazon/chronos-bolt-mini",    # ~21M parameters
    "bolt-small": "amazon/chronos-bolt-small",  # ~48M parameters (default)
    "bolt-base": "amazon/chronos-bolt-base",    # ~205M parameters
    "t5-tiny": "amazon/chronos-t5-tiny",        # original Chronos, ~8M parameters
    "t5-small": "amazon/chronos-t5-small",      # original Chronos, ~46M parameters
}
DEFAULT_MODEL = "bolt-small"

# Quantile levels the official Chronos-Bolt models are trained on
QUANTILE_LEVELS: List[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


@dataclass
class ForecastResult:
    """Probabilistic forecast of a series for `horizon` future steps."""

    model_name: str
    horizon: int
    quantiles: pd.DataFrame          # index: step 1..horizon, columns: 0.1 ... 0.9
    point_forecast: pd.Series        # median forecast (index: step 1..horizon)
    context_length: int
    extra: dict = field(default_factory=dict)

    @property
    def median_at_horizon(self) -> float:
        """Median forecast at the last predicted step."""
        return float(self.point_forecast.iloc[-1])

    def quantiles_at_horizon(self) -> pd.Series:
        """All quantile values at the last predicted step (index = quantile level)."""
        return self.quantiles.iloc[-1]


class ChronosForecaster:
    """
    Lazy-loading Chronos forecaster.

    Example
    -------
    >>> forecaster = ChronosForecaster("bolt-small")
    >>> result = forecaster.forecast(spread_series, horizon=7)
    >>> result.quantiles  # 7 x 9 table of quantile forecasts
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cpu") -> None:
        self.model_name = model_name
        self.model_id = MODEL_PRESETS.get(model_name, model_name)  # also accept full HF ids
        self.device = device
        self._pipeline = None  # loaded on first forecast() call

    def load(self):
        """Download (first time only) and load the pre-trained pipeline."""
        if self._pipeline is None:
            import torch
            from chronos import BaseChronosPipeline

            # BaseChronosPipeline reads the model config and returns the right pipeline class
            # (ChronosBoltPipeline or ChronosPipeline).
            self._pipeline = BaseChronosPipeline.from_pretrained(
                self.model_id,
                device_map=self.device,
                torch_dtype=torch.float32,
            )
        return self._pipeline

    @property
    def is_bolt(self) -> bool:
        """True for Chronos-Bolt models (direct quantile output)."""
        return "bolt" in self.model_id.lower()

    def forecast(self, series: pd.Series, horizon: int = 7) -> ForecastResult:
        """
        Forecast `horizon` future steps of `series`.

        Inference steps:
          1) convert the pandas series into a float32 torch tensor of shape (context_length,)
          2) pipeline.predict_quantiles() -> quantiles (1, horizon, 9) and mean (1, horizon)
          3) wrap the tensors into a pandas table for the rest of the app
        """
        import torch

        pipeline = self.load()

        # ---- Block 1: build the context tensor ----
        context_values = series.dropna().to_numpy(dtype=np.float32)
        context_tensor = torch.tensor(context_values)

        # ---- Block 2: run the pre-trained model ----
        with torch.no_grad():
            quantile_tensor, mean_tensor = pipeline.predict_quantiles(
                context_tensor,
                prediction_length=horizon,
                quantile_levels=QUANTILE_LEVELS,
            )

        # ---- Block 3: tensors -> DataFrame (batch dimension removed) ----
        step_index = pd.RangeIndex(1, horizon + 1, name="step")
        quantile_table = pd.DataFrame(
            quantile_tensor[0].cpu().numpy(), index=step_index, columns=QUANTILE_LEVELS
        )
        point_forecast = quantile_table[0.5].rename("median")

        return ForecastResult(
            model_name=self.model_id,
            horizon=horizon,
            quantiles=quantile_table,
            point_forecast=point_forecast,
            context_length=len(context_values),
            extra={"mean_forecast": mean_tensor[0].cpu().numpy()},
        )


class BaselineForecaster:
    """
    Non-AI baselines used to judge whether Chronos actually adds value.

    method="last_value": tomorrow = today (random walk), spread of quantiles from past volatility
    method="ar1"       : classic AR(1) mean-reversion model fitted on the context
    """

    def __init__(self, method: str = "ar1") -> None:
        if method not in ("last_value", "ar1"):
            raise ValueError("method must be 'last_value' or 'ar1'")
        self.method = method
        self.model_name = f"baseline-{method}"

    def forecast(self, series: pd.Series, horizon: int = 7) -> ForecastResult:
        """Return Gaussian quantile forecasts from a simple statistical model."""
        from statistics import NormalDist

        values = series.dropna().to_numpy(dtype=float)
        step_changes = np.diff(values)
        step_volatility = float(np.std(step_changes)) if len(step_changes) > 1 else 0.0
        last_value = values[-1]

        # ---- Block 1: point forecast ----
        if self.method == "last_value":
            point_path = np.full(horizon, last_value)
            path_std = step_volatility * np.sqrt(np.arange(1, horizon + 1))
        else:
            # fit x_t = c + phi * x_{t-1} + noise
            design_matrix = np.column_stack([values[:-1], np.ones(len(values) - 1)])
            (phi, constant), *_ = np.linalg.lstsq(design_matrix, values[1:], rcond=None)
            phi = float(np.clip(phi, -0.999, 0.999))
            residual_std = float(np.std(values[1:] - (phi * values[:-1] + constant)))
            point_path = np.empty(horizon)
            current_value = last_value
            for step in range(horizon):
                current_value = constant + phi * current_value
                point_path[step] = current_value
            # variance of an AR(1) forecast after h steps
            steps = np.arange(1, horizon + 1)
            path_std = residual_std * np.sqrt((1 - phi ** (2 * steps)) / (1 - phi**2))

        # ---- Block 2: Gaussian quantiles around the point forecast ----
        standard_normal = NormalDist()
        quantile_columns = {
            level: point_path + standard_normal.inv_cdf(level) * path_std for level in QUANTILE_LEVELS
        }
        step_index = pd.RangeIndex(1, horizon + 1, name="step")
        quantile_table = pd.DataFrame(quantile_columns, index=step_index)

        return ForecastResult(
            model_name=self.model_name,
            horizon=horizon,
            quantiles=quantile_table,
            point_forecast=quantile_table[0.5].rename("median"),
            context_length=len(values),
        )


def build_forecaster(model_name: str = DEFAULT_MODEL, device: str = "cpu"):
    """Factory: 'baseline-ar1' / 'baseline-last_value' -> BaselineForecaster, else Chronos."""
    if model_name.startswith("baseline-"):
        return BaselineForecaster(model_name.split("-", 1)[1])
    return ChronosForecaster(model_name, device=device)
