"""Classifier-free guidance wrapper usable across sampling utilities."""

from __future__ import annotations

from typing import Dict, Optional

import torch
from models.aleatoric_output import AleatoricFlowOutput
from torch import nn

from flow_matching.utils.model_wrapper import ModelWrapper
from flow_matching.utils.utils import autocast_context


class CFGModelWrapper(ModelWrapper):
    """Apply classifier-free guidance to a base model output.

    - Works with aleatoric outputs (mean/log_sigma) or plain tensors.
    - Keeps log_sigma from the conditional branch; guidance is applied to the mean/logits.
    - Supports per-call overrides via ``cfg_scale`` while retaining a default scale.
    - Supports adaptive CFG scales that minimize guided variance for aleatoric outputs.
    - Tracks NFE to match legacy guidance wrappers.
    """

    _SUPPORTED_CFG_MODES = ("fixed", "adaptive")

    def __init__(
        self,
        model: nn.Module,
        *,
        cfg_scale: float = 0.0,
        cfg_mode: str = "fixed",
        autocast_dtype: str = "fp16",
        condition_key: str = "label",
    ) -> None:
        super().__init__(model)
        self.cfg_scale = cfg_scale
        self.cfg_mode = self._validate_cfg_mode(cfg_mode)
        self.autocast_dtype = autocast_dtype
        self.condition_key = condition_key
        self.nfe_counter = 0

    def reset_nfe_counter(self) -> None:
        self.nfe_counter = 0

    def get_nfe(self) -> int:
        return self.nfe_counter

    @staticmethod
    def _broadcast_time(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if t.dim() == 0:
            t = torch.full((x.shape[0],), float(t), device=x.device, dtype=x.dtype)
        return t

    @staticmethod
    def _extract_mean(output: torch.Tensor | AleatoricFlowOutput) -> torch.Tensor:
        if isinstance(output, AleatoricFlowOutput):
            return output.mean
        if torch.is_tensor(output):
            return output
        mean_attr = getattr(output, "mean", None)
        if mean_attr is None:
            raise ValueError(
                "Model output must be a Tensor or expose a 'mean' attribute."
            )
        return mean_attr() if callable(mean_attr) else mean_attr

    @classmethod
    def _validate_cfg_mode(cls, cfg_mode: str) -> str:
        if cfg_mode not in cls._SUPPORTED_CFG_MODES:
            raise ValueError(
                f"Unsupported cfg_mode='{cfg_mode}'. Supported modes: {cls._SUPPORTED_CFG_MODES}."
            )
        return cfg_mode

    @staticmethod
    def _reshape_cfg_scale(scale: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if scale.dim() == 0:
            return scale
        if scale.dim() != 1 or scale.shape[0] != target.shape[0]:
            raise ValueError(
                "Adaptive cfg_scale must be a 1D tensor with batch-length entries."
            )
        reshape = (scale.shape[0],) + (1,) * (target.dim() - 1)
        return scale.view(reshape)

    @staticmethod
    def _adaptive_cfg_scale(
        sigma_cond: torch.Tensor, sigma_uncond: torch.Tensor, *, max_scale: float
    ) -> torch.Tensor:
        # Minimize sum_i (sigma_cond_i + e * (sigma_cond_i - sigma_uncond_i))^2.
        diff = sigma_cond - sigma_uncond
        reduce_dims = tuple(range(1, sigma_cond.dim()))
        numerator = torch.sum(sigma_cond * diff, dim=reduce_dims)
        denominator = torch.sum(diff * diff, dim=reduce_dims)
        denominator_safe = torch.where(
            denominator > 0, denominator, torch.ones_like(denominator)
        )
        scale = -numerator / denominator_safe
        scale = torch.where(denominator > 0, scale, torch.zeros_like(scale))
        return torch.clamp(scale, min=0.0, max=max_scale)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        *,
        cfg_scale: Optional[float] = None,
        cfg_mode: Optional[str] = None,
        label: Optional[torch.Tensor] = None,
        extra: Optional[Dict] = None,
        **extras,
    ):
        t = self._broadcast_time(t, x)
        resolved_cfg_mode = self.cfg_mode if cfg_mode is None else cfg_mode
        resolved_cfg_mode = self._validate_cfg_mode(resolved_cfg_mode)
        effective_scale = None
        if resolved_cfg_mode == "fixed":
            effective_scale = self.cfg_scale if cfg_scale is None else float(cfg_scale)
        conditioning = dict(extra or {})
        if label is not None:
            conditioning[self.condition_key] = label
        unconditional = dict(conditioning)
        unconditional.pop(self.condition_key, None)

        dtype = self.autocast_dtype if x.device.type == "cuda" else "none"
        with autocast_context(x.device, dtype=dtype):
            cond_out = self.model(x, t, extra=conditioning, **extras)
            if self.condition_key not in conditioning or (
                resolved_cfg_mode == "fixed" and effective_scale == 0.0
            ):
                self.nfe_counter += 1
                guided = self._extract_mean(cond_out).to(dtype=torch.float32)
                if isinstance(cond_out, AleatoricFlowOutput):
                    return AleatoricFlowOutput(
                        mean=guided, log_sigma=cond_out.log_sigma
                    )
                return guided
            uncond_out = self.model(x, t, extra=unconditional, **extras)

        sigma_cond = None
        sigma_uncond = None
        if resolved_cfg_mode == "adaptive":
            if not isinstance(cond_out, AleatoricFlowOutput):
                raise ValueError(
                    "Adaptive cfg_mode requires aleatoric outputs with log_sigma."
                )
            if not hasattr(uncond_out, "log_sigma"):
                raise ValueError(
                    "Unconditional branch must expose log_sigma when guiding aleatoric outputs."
                )
            sigma_cond = torch.exp(cond_out.log_sigma.to(dtype=torch.float32))
            sigma_uncond = torch.exp(uncond_out.log_sigma.to(dtype=torch.float32))
            max_scale = self.cfg_scale if cfg_scale is None else float(cfg_scale)
            effective_scale = self._adaptive_cfg_scale(
                sigma_cond, sigma_uncond, max_scale=float(max_scale)
            )

        scale = effective_scale
        if torch.is_tensor(scale):
            scale = self._reshape_cfg_scale(scale, self._extract_mean(cond_out))
        guided_mean = (1.0 + scale) * self._extract_mean(cond_out)
        guided_mean -= scale * self._extract_mean(uncond_out)
        guided_mean = guided_mean.to(dtype=torch.float32)

        if isinstance(cond_out, AleatoricFlowOutput):
            if not hasattr(uncond_out, "log_sigma"):
                raise ValueError(
                    "Unconditional branch must expose log_sigma when guiding aleatoric outputs."
                )
            if sigma_cond is None or sigma_uncond is None:
                sigma_cond = torch.exp(cond_out.log_sigma.to(dtype=torch.float32))
                sigma_uncond = torch.exp(uncond_out.log_sigma.to(dtype=torch.float32))
            sigma_scale = effective_scale
            if torch.is_tensor(sigma_scale):
                sigma_scale = self._reshape_cfg_scale(sigma_scale, sigma_cond)
            guided_sigma = (1.0 + sigma_scale) * sigma_cond - sigma_scale * sigma_uncond
            guided_sigma = torch.clamp(guided_sigma.abs(), min=1e-12)
            guided_log_sigma = torch.log(guided_sigma)
            self.nfe_counter += 1
            return AleatoricFlowOutput(
                mean=guided_mean, log_sigma=guided_log_sigma.to(dtype=torch.float32)
            )

        self.nfe_counter += 1
        return guided_mean
