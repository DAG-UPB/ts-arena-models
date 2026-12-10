import logging

logger = logging.getLogger(__name__)

import math
import os
from typing import Any, Dict, List, Union

import numpy as np
import torch
from h2ofm import TimeH2O
from h2ofm.timeh2o._model import scaler as _scaler


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


# h2ofm runs its forecast refinement as a Triton kernel on CUDA when Triton is
# installed. Triton compiles a launcher with a C compiler at first use, which the slim
# image lacks. Off, the same refinement runs in plain torch, as it does on CPU.
if not _env_flag("TIMEH2O_FUSED", False):
    _scaler._HAS_TRITON = False


class TimeH2OModel:
    """
    TimeH2O forecasting model wrapper (H2O.ai; timeh2o-v1, timeh2o-v1-tiny).

    The native grid is the nine deciles 0.1 to 0.9, and the point forecast is the
    native median. Upstream's inference defaults stay on: flip equivariance (native to
    both checkpoints), patch ensembling on variable-patch checkpoints, the checkpoint's
    own decoding mode, and no clipping or integer snapping. Each series is forecast from
    its own history; h2ofm left-pads ragged batches with NaN, masks the padding and
    counts positions from each series' first observation.
    """

    QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def __init__(self) -> None:
        logger.info("Initializing TimeH2O model...")

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        model_id = os.getenv("MODEL_ID", "h2oai/timeh2o-v1")
        revision = os.getenv("MODEL_REVISION") or None
        token = os.getenv("HF_TOKEN") or None
        # Rows per forward pass; bounds GPU memory on large rounds. Upstream default 256.
        batch_size = int(os.getenv("TIMEH2O_BATCH_SIZE", "256"))
        self.model = TimeH2O.from_pretrained(
            model_id, device=self.device, revision=revision, token=token, batch_size=batch_size
        )

        native = list(self.model.config.quantiles)
        if len(native) != len(self.QUANTILE_LEVELS) or not all(
            math.isclose(n, level) for n, level in zip(native, self.QUANTILE_LEVELS)
        ):
            raise RuntimeError(f"Native quantile grid {native} is not the deciles 0.1 to 0.9")

        config = self.model.config
        self.context_length = config.context_length
        logger.info(
            f"TimeH2O initialized (model={model_id}, revision={revision or 'main'}, device={self.device}, "
            f"context_length={config.context_length}, max_horizon={config.max_horizon}, "
            f"patch_size={config.patch_size}, variable_patch_sizes={config.variable_patch_sizes}, "
            f"autoregressive={config.autoregressive}, flip_equivariant={config.flip_equivariant}, "
            f"fused={_scaler._HAS_TRITON}, batch_size={batch_size})"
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

        inputs = []
        for series in series_list:
            values = np.array(
                [np.nan if item["value"] is None else float(item["value"]) for item in series], dtype=np.float64
            )
            # h2ofm takes NaN as missing but rejects infinity; float32 overflow is infinity too.
            values = values.astype(np.float32)
            values[~np.isfinite(values)] = np.nan
            if values.size == 0:
                values = np.array([np.nan], dtype=np.float32)
            inputs.append(values[-self.context_length:])

        # An all-missing series is a zero-valued cold start upstream.
        predictions = self.model.forecast_many(
            inputs, horizon, quantile_levels=self.QUANTILE_LEVELS
        )

        forecasts, quantiles = [], []
        for prediction in predictions:
            # quantiles: [horizon, 9]
            deciles = np.asarray(prediction.quantiles, dtype=np.float64)
            quantiles.append({str(level): deciles[:, j].tolist() for j, level in enumerate(self.QUANTILE_LEVELS)})
            forecasts.append(np.asarray(prediction.point, dtype=np.float64).tolist())

        if not is_batch:
            return {'forecasts': forecasts[0], 'quantiles': quantiles[0]}
        return {'forecasts': forecasts, 'quantiles': quantiles}
