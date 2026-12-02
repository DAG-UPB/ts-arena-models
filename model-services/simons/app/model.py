import logging

logger = logging.getLogger(__name__)

import os
from typing import Any, Dict, List, Union

import numpy as np
import torch
from simons import Simons, forecast_series


class SimonsModel:
    """
    Simons (Abel AI Lab), run with the `simons-forecasting` package.

    The model outputs the nine deciles directly, so nothing is interpolated; the point
    forecast is the median. Each series is forecast from its own history alone, with the
    package defaults and no covariates.
    """

    QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def __init__(self) -> None:
        logger.info("Initializing Simons model...")

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        model_id = os.getenv("MODEL_ID", "abel-lab/Simons-297M")
        revision = os.getenv("MODEL_REVISION") or None
        self.model = Simons.from_pretrained(model_id, device=self.device, revision=revision)
        # On CUDA the model runs under bf16 autocast; GPUs without native bf16 (proteus'
        # Turing cards) run it in fp32 instead.
        self.mixed = self.device == 'cuda' and torch.cuda.is_bf16_supported(including_emulation=False)

        logger.info(
            f"Simons initialized (model={model_id}, revision={revision or 'main'}, device={self.device}, "
            f"mixed={self.mixed})"
        )

    def predict(
        self,
        data: Union[List[Dict[str, Any]], List[List[Dict[str, Any]]]],
        horizon: int,
        freq: str = "h",
    ) -> Dict[str, Any]:
        """
        Forecast one series ([{"ts", "value"}, ...]) or a batch (list of such lists).

        Returns {'forecasts': ..., 'quantiles': ...}, per series in the batch case. The
        model reads values only, so `freq` is not used.
        """
        if not data:
            return {'forecasts': [], 'quantiles': {}}

        is_batch = isinstance(data[0], list)
        series_list = data if is_batch else [data]

        # Missing observations stay NaN: the model treats them as missing, not as zero.
        values = [
            np.array([np.nan if item["value"] is None else float(item["value"]) for item in series], dtype=np.float32)
            for series in series_list
        ]
        # One (horizon, 9) array per series, levels in increasing order.
        out = forecast_series(self.model, values, horizon, mixed=self.mixed)

        forecasts: List[List[float]] = []
        quantiles: List[Dict[str, List[float]]] = []
        for q in out:
            # Sorted per point so the deciles are monotone whatever the model returns.
            deciles = np.sort(np.asarray(q, dtype=np.float64), axis=-1)
            quantiles.append({str(level): deciles[:, j].tolist() for j, level in enumerate(self.QUANTILE_LEVELS)})
            forecasts.append(deciles[:, self.QUANTILE_LEVELS.index(0.5)].tolist())

        if not is_batch:
            return {'forecasts': forecasts[0], 'quantiles': quantiles[0]}
        return {'forecasts': forecasts, 'quantiles': quantiles}
