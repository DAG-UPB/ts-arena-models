import logging

logger = logging.getLogger(__name__)

import math
import os
from typing import Any, Dict, List, Union

import numpy as np
import pandas as pd
import torch
from chronos import Chronos3Pipeline


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _is_daily_or_coarser(freq: str) -> bool:
    # predict_df enables trend differencing for daily or coarser data only.
    try:
        monday = pd.Timestamp("2001-01-01")
        return monday + pd.tseries.frequencies.to_offset(freq) >= pd.Timestamp("2001-01-02")
    except (TypeError, ValueError):
        return False


class Chronos3Model:
    """
    Chronos-3 forecasting model wrapper (Amazon; tiny, mini, small, base, large).

    The native grid (103 levels, 0.001 to 0.999) holds every decile, and the point
    forecast is the native median. Upstream's inference defaults stay on, except
    cross-learning: each series is forecast from its own history only, so a forecast
    does not depend on the other series in the request.
    """

    QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def __init__(self) -> None:
        logger.info("Initializing Chronos-3 model...")

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        model_id = os.getenv("MODEL_ID", "amazon/chronos-3-small")
        revision = os.getenv("MODEL_REVISION") or None
        # Without a dtype, upstream loads the checkpoint dtype on CUDA and float32 on CPU.
        self.pipeline = Chronos3Pipeline.from_pretrained(model_id, device_map=self.device, revision=revision)

        # Series per forward pass; bounds GPU memory on large rounds.
        self.batch_size = int(os.getenv("CHRONOS3_BATCH_SIZE", "128"))
        self.cross_learning = _env_flag("CHRONOS3_CROSS_LEARNING", False)

        native = list(self.pipeline.quantiles)
        self.level_index = []
        for level in self.QUANTILE_LEVELS:
            matches = [i for i, n in enumerate(native) if math.isclose(n, level)]
            if not matches:
                raise RuntimeError(f"Quantile level {level} is not in the native grid {native}")
            self.level_index.append(matches[0])

        logger.info(
            f"Chronos-3 initialized (model={model_id}, revision={revision or 'main'}, device={self.device}, "
            f"dtype={self.pipeline.model.dtype}, cross_learning={self.cross_learning}, "
            f"context_length={self.pipeline.model_context_length}, native_levels={len(native)})"
        )

    def predict(
        self,
        data: Union[List[Dict[str, Any]], List[List[Dict[str, Any]]]],
        horizon: int,
        freq: str = "h",
    ) -> Dict[str, Any]:
        """
        Forecast one series ([{"ts", "value"}, ...]) or a batch (list of such lists).

        Returns {'forecasts': ..., 'quantiles': ...}, per series in the batch case.
        """
        if not data:
            return {'forecasts': [], 'quantiles': {}}

        is_batch = isinstance(data[0], list)
        series_list = data if is_batch else [data]

        context_length = self.pipeline.model_context_length
        inputs = []
        for series in series_list:
            values = np.array(
                [np.nan if item["value"] is None else float(item["value"]) for item in series], dtype=np.float32
            )
            if values.size == 0:
                values = np.array([np.nan], dtype=np.float32)
            inputs.append(values[-context_length:])

        # The pipeline left-pads ragged inputs with NaN and masks the padding.
        predictions = self.pipeline.predict(
            inputs,
            prediction_length=horizon,
            batch_size=self.batch_size,
            cross_learning=self.cross_learning,
            trend_differencing=_is_daily_or_coarser(freq),
        )

        forecasts, quantiles = [], []
        for prediction in predictions:
            # [1, n_quantiles, horizon] -> [9, horizon]
            deciles = prediction[0, self.level_index].float().cpu().numpy()
            quantiles.append({str(level): deciles[j].tolist() for j, level in enumerate(self.QUANTILE_LEVELS)})
            forecasts.append(deciles[self.QUANTILE_LEVELS.index(0.5)].tolist())

        if not is_batch:
            return {'forecasts': forecasts[0], 'quantiles': quantiles[0]}
        return {'forecasts': forecasts, 'quantiles': quantiles}
