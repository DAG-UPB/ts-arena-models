import logging

logger = logging.getLogger(__name__)

import os
from typing import Any, Dict, List, Union

import numpy as np
import torch
from yhatmodels import ChakraTS


class ChakraTSModel:
    """
    ChakraTS-OS-10M (YHat Labs), run with the `yhatmodels` package.

    A 10M-parameter causal decoder trained jointly at several patch sizes. The model's
    default preset ("pro") reads each series at every patch size it was trained on and
    averages the forecasts. Its native quantile grid (0.01, 0.05, ..., 0.95, 0.99) holds
    every decile, so nothing is interpolated; the point forecast is the native median.
    Series are forecast one by one (no cross-series grouping), from the context alone.
    """

    QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def __init__(self) -> None:
        logger.info("Initializing ChakraTS model...")

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        model_id = os.getenv("MODEL_ID", "yhatlabs/ChakraTS-OS-10M")
        revision = os.getenv("MODEL_REVISION") or None
        # The weights' license (free for research, evaluation and competitions) is accepted
        # once with a yhatlabs.com account; YHAT_MODELS_TOKEN carries that acceptance.
        self.model = ChakraTS.from_pretrained(model_id, device=self.device, revision=revision)
        # None = the model's own default preset ("pro").
        self.preset = os.getenv("CHAKRATS_PRESET") or None
        # On CUDA the model runs under the bf16 autocast it was trained in; GPUs without
        # native bf16 (proteus' Turing cards) run it in fp32 instead.
        self.fp32 = self.device == 'cuda' and not torch.cuda.is_bf16_supported(including_emulation=False)
        if self.fp32:
            self.model.presets = {name: {**settings, "fp32": True} for name, settings in self.model.presets.items()}

        logger.info(
            f"ChakraTS initialized (model={model_id}, revision={revision or 'main'}, device={self.device}, "
            f"preset={self.preset or self.model.default_preset}, fp32={self.fp32})"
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
        # A list of 1-d arrays gives one (horizon, 9) array per series, levels in increasing order.
        out = self.model.forecast(values, horizon, quantiles=self.QUANTILE_LEVELS, preset=self.preset)

        forecasts: List[List[float]] = []
        quantiles: List[Dict[str, List[float]]] = []
        for q in out:
            # Sorted per point so the deciles are monotone whatever the model returns.
            deciles = np.sort(np.asarray(q, dtype=np.float64).reshape(horizon, len(self.QUANTILE_LEVELS)), axis=-1)
            quantiles.append({str(level): deciles[:, j].tolist() for j, level in enumerate(self.QUANTILE_LEVELS)})
            forecasts.append(deciles[:, self.QUANTILE_LEVELS.index(0.5)].tolist())

        if not is_batch:
            return {'forecasts': forecasts[0], 'quantiles': quantiles[0]}
        return {'forecasts': forecasts, 'quantiles': quantiles}
