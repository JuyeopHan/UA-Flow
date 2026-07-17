"""Helpers for extracting mean velocity from model outputs."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from flow_matching.utils.model_wrapper import ModelWrapper
from flow_matching.utils.utils import autocast_context


class MeanVelocityWrapper(ModelWrapper):
    """Expose mean velocity tensors while preserving model outputs."""

    def __init__(self, model: nn.Module, *, autocast_dtype: Optional[str] = None) -> None:
        super().__init__(model)
        self.autocast_dtype = autocast_dtype

    @staticmethod
    def _extract_velocity(prediction: object) -> Tensor:
        if torch.is_tensor(prediction):
            return prediction
        mean = getattr(prediction, "mean", None)
        if mean is None:
            raise ValueError("Model output must be a Tensor or expose a 'mean'.")
        return mean() if callable(mean) else mean

    def forward(self, x: Tensor, t: Tensor, **extras) -> Tensor:
        if t.dim() == 0:
            t = torch.full((x.shape[0],), float(t), device=x.device, dtype=x.dtype)
        with autocast_context(x.device, dtype=self.autocast_dtype):
            prediction = self.model(x=x, t=t, **extras)
        return self._extract_velocity(prediction).to(dtype=x.dtype)
