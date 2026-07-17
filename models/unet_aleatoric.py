"""Aleatoric UNet extensions built on top of the base diffusion UNet."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import torch
import torch.nn as nn

from models.aleatoric_output import AleatoricFlowOutput
from models.nn import conv_nd, zero_module
from models.unet import UNetModel

LOGGER = logging.getLogger(__name__)


class AleatoricUNetModel(nn.Module):
    """Wrap the base UNet to emit mean and log standard deviation predictions."""

    def __init__(
        self,
        *,
        min_log_sigma: Optional[float] = -7.0,
        max_log_sigma: Optional[float] = 5.0,
        init_from_vanilla: Optional[Union[str, Path, Mapping[str, Any]]] = None,
        use_separate_sigma_head: bool = False,
        **unet_kwargs: Any,
    ) -> None:
        super().__init__()
        if "out_channels" not in unet_kwargs:
            raise ValueError(
                "AleatoricUNetModel requires `out_channels` in the UNet configuration."
            )

        self.output_channels = int(unet_kwargs["out_channels"])
        self.min_log_sigma = min_log_sigma
        self.max_log_sigma = max_log_sigma
        self._use_separate_heads = (
            use_separate_sigma_head or init_from_vanilla is not None
        )

        if self._use_separate_heads:
            backbone_kwargs = dict(unet_kwargs)
            backbone_kwargs["out_channels"] = self.output_channels
            self.backbone = UNetModel(**backbone_kwargs)

            if init_from_vanilla is not None:
                self._load_vanilla_checkpoint(init_from_vanilla)

            self._initialize_heads_from_backbone()
        else:
            aleatoric_kwargs = dict(unet_kwargs)
            aleatoric_kwargs["out_channels"] = self.output_channels * 2
            self.backbone = UNetModel(**aleatoric_kwargs)
            self.output_norm: Optional[nn.Module] = None
            self.output_activation: Optional[nn.Module] = None
            self.mean_head: Optional[nn.Module] = None
            self.log_sigma_head: Optional[nn.Module] = None

    def forward(
        self, x: torch.Tensor, timesteps: torch.Tensor, extra: Dict
    ) -> AleatoricFlowOutput:
        if self._use_separate_heads:
            features = self.backbone(x=x, timesteps=timesteps, extra=extra)
            assert self.output_norm is not None and self.output_activation is not None
            assert self.mean_head is not None and self.log_sigma_head is not None

            h = self.output_norm(features)
            h = self.output_activation(h)
            mean = self.mean_head(h)
            log_sigma = self.log_sigma_head(h)
        else:
            predictions = self.backbone(x=x, timesteps=timesteps, extra=extra)
            mean, sigma_head = torch.chunk(predictions, 2, dim=1)

            log_sigma = sigma_head

        if self.min_log_sigma is not None or self.max_log_sigma is not None:
            clamp_kwargs = {}
            if self.min_log_sigma is not None:
                clamp_kwargs["min"] = self.min_log_sigma
            if self.max_log_sigma is not None:
                clamp_kwargs["max"] = self.max_log_sigma
            log_sigma = torch.clamp(log_sigma, **clamp_kwargs)

        return AleatoricFlowOutput(mean=mean, log_sigma=log_sigma)

    def _initialize_heads_from_backbone(self) -> None:
        output_layers = list(self.backbone.out.children())
        if len(output_layers) != 3:
            raise ValueError(
                "UNet output head is expected to contain normalization, activation, and convolution."
            )

        self.output_norm = output_layers[0]
        self.output_activation = output_layers[1]
        self.mean_head = output_layers[2]
        self.log_sigma_head = zero_module(
            conv_nd(
                self.backbone.dims,
                self.mean_head.in_channels,
                self.output_channels,
                3,
                padding=1,
            )
        )

        # Replace the original combined head with an identity so the backbone produces features.
        self.backbone.out = nn.Identity()

    def _load_vanilla_checkpoint(
        self, checkpoint: Union[str, Path, Mapping[str, Any]]
    ) -> None:
        if isinstance(checkpoint, (str, Path)):
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        else:
            state = checkpoint

        if (
            isinstance(state, Mapping)
            and "model" in state
            and isinstance(state["model"], Mapping)
        ):
            state_dict = state["model"]
        elif isinstance(state, Mapping):
            state_dict = state
        else:
            raise TypeError("Vanilla checkpoint must be a path or state-dict mapping.")

        state_dict = _prepare_state_dict(state_dict, model=self.backbone)

        missing, unexpected = self.backbone.load_state_dict(state_dict, strict=False)
        if unexpected:
            LOGGER.warning(
                "Unexpected keys while loading vanilla checkpoint (ignored): %s",
                sorted(unexpected),
            )
        if missing:
            LOGGER.warning(
                "Missing keys while loading vanilla checkpoint (ignored): %s",
                sorted(missing),
            )


def _prepare_state_dict(
    state_dict: Mapping[str, Any], *, model: Optional[nn.Module] = None
) -> Mapping[str, Any]:
    """Strip wrapper prefixes and drop EMA-only entries."""

    if not state_dict:
        return state_dict

    prefixes = ("model.model.", "model.")
    for prefix in prefixes:
        if any(k.startswith(prefix) for k in state_dict):
            state_dict = {
                (k[len(prefix) :] if k.startswith(prefix) else k): v
                for k, v in state_dict.items()
            }
            break

    state_dict = _maybe_swap_in_ema_weights(state_dict, model=model)

    filtered = {
        k: v
        for k, v in state_dict.items()
        if not (k.startswith("shadow_params") or k == "num_updates")
    }
    return filtered


def _maybe_swap_in_ema_weights(
    state_dict: Mapping[str, Any], *, model: Optional[nn.Module]
) -> Mapping[str, Any]:
    """Replace raw weights with EMA weights when available."""

    if model is None:
        return state_dict

    ema_keys = [k for k in state_dict if k.startswith("shadow_params.")]
    if not ema_keys:
        return state_dict

    try:
        ema_weights = [
            state_dict[k] for k in sorted(ema_keys, key=lambda k: int(k.split(".")[1]))
        ]
    except Exception as exc:
        raise RuntimeError("Unable to sort EMA weights in checkpoint.") from exc

    trainable_params = [
        (name, p) for name, p in model.named_parameters() if p.requires_grad
    ]
    if len(trainable_params) != len(ema_weights):
        LOGGER.warning(
            "EMA weights count (%d) does not match trainable params (%d); using raw weights.",
            len(ema_weights),
            len(trainable_params),
        )
        return state_dict

    merged = dict(state_dict)
    for (name, _), ema_tensor in zip(trainable_params, ema_weights):
        merged[name] = ema_tensor
    return merged
