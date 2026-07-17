"""Latent DiT wrapper supporting aleatoric finetuning from vanilla checkpoints."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import torch
import torch.nn as nn
from models.aleatoric_output import AleatoricFlowOutput

from models.DiT import DiT_models, FinalLayer

LOGGER = logging.getLogger(__name__)


def _prepare_state_dict(
    state_dict: Mapping[str, Any], *, model: Optional[nn.Module] = None
) -> Mapping[str, Any]:
    """Strip wrapper prefixes and drop EMA-only entries."""

    if not state_dict:
        return state_dict

    prefixes = ("model.model.", "model.", "module.")
    for prefix in prefixes:
        if any(k.startswith(prefix) for k in state_dict):
            state_dict = {
                (k[len(prefix) :] if k.startswith(prefix) else k): v
                for k, v in state_dict.items()
            }
            break

    state_dict = _normalize_state_dict_for_model(state_dict, model=model)

    filtered = {
        k: v
        for k, v in state_dict.items()
        if not (k.startswith("shadow_params") or k == "num_updates")
    }
    return filtered


def _normalize_state_dict_for_model(
    state_dict: Mapping[str, Any], *, model: Optional[nn.Module]
) -> Mapping[str, Any]:
    """Adjust checkpoint keys (EMA, backbone prefixes) to fit the target model."""

    if model is None:
        return state_dict

    ema_keys = [k for k in state_dict if k.startswith("shadow_params.")]
    if ema_keys:
        try:
            ema_weights = [
                state_dict[k]
                for k in sorted(ema_keys, key=lambda k: int(k.split(".")[1]))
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
        else:
            merged = dict(state_dict)
            for (name, _), ema_tensor in zip(trainable_params, ema_weights):
                merged[name] = ema_tensor
            state_dict = merged

    backbone = getattr(model, "backbone", None)

    # If the target is already the backbone, drop leading backbone.* prefixes.
    if backbone is None:
        prefix = "backbone."
        if not any(k.startswith(prefix) for k in state_dict):
            return state_dict
        return {
            (k[len(prefix) :] if k.startswith(prefix) else k): v
            for k, v in state_dict.items()
        }

    backbone_keys = set(backbone.state_dict().keys())
    if not backbone_keys:
        return state_dict

    prefixed_keys = {k for k in state_dict if k.startswith("backbone.")}
    updated = {}
    for key, value in state_dict.items():
        if key.startswith("backbone."):
            updated[key] = value
            continue
        if key in backbone_keys:
            prefixed_key = f"backbone.{key}"
            if prefixed_key in prefixed_keys:
                continue
            updated[prefixed_key] = value
            continue
        updated[key] = value
    return updated


class LatentDiTWrapper(nn.Module):
    """Wrap DiT to match the flow-matching training interface with optional aleatoric heads."""

    def __init__(
        self,
        *,
        model_type: str,
        img_resolution: int,
        in_channels: int,
        num_classes: int,
        label_dropout: float,
        flow_mode: str,
        min_log_sigma: float,
        max_log_sigma: float,
        init_from_vanilla: Optional[Union[str, Path]] = None,
        use_separate_sigma_head: bool = False,
    ) -> None:
        super().__init__()
        if flow_mode not in {"vanilla", "aleatoric"}:
            raise ValueError(f"Unsupported flow mode '{flow_mode}'.")

        self.flow_mode = flow_mode
        self.min_log_sigma = min_log_sigma
        self.max_log_sigma = max_log_sigma
        self._use_separate_heads = flow_mode == "aleatoric" and (
            use_separate_sigma_head or init_from_vanilla is not None
        )

        if flow_mode == "aleatoric" and self._use_separate_heads:
            # Mean-only backbone; sigma predicted by a separate head.
            self.backbone = DiT_models[model_type](
                img_resolution=img_resolution,
                in_channels=in_channels,
                num_classes=num_classes,
                label_dropout=label_dropout,
                learn_sigma=False,
            )
            hidden_size = self.backbone.pos_embed.shape[-1]
            self.mean_head = self.backbone.final_layer
            self.log_sigma_head = FinalLayer(
                hidden_size=hidden_size,
                patch_size=self.backbone.patch_size,
                out_channels=in_channels,
            )
            # Zero-init sigma head for stable finetuning.
            nn.init.constant_(self.log_sigma_head.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(self.log_sigma_head.adaLN_modulation[-1].bias, 0)
            nn.init.constant_(self.log_sigma_head.linear.weight, 0)
            nn.init.constant_(self.log_sigma_head.linear.bias, 0)
            self.output_norm = None
            self.output_activation = None
            if init_from_vanilla is not None:
                self._load_vanilla_checkpoint(init_from_vanilla)
        else:
            learn_sigma = flow_mode == "aleatoric"
            self.backbone = DiT_models[model_type](
                img_resolution=img_resolution,
                in_channels=in_channels,
                num_classes=num_classes,
                label_dropout=label_dropout,
                learn_sigma=learn_sigma,
            )
            self.mean_head = None
            self.log_sigma_head = None
            self.output_norm = None
            self.output_activation = None

    def set_gradient_checkpointing(self) -> None:
        self.backbone.set_gradient_checkpointing()

    def forward(
        self, x: torch.Tensor, timesteps: torch.Tensor, extra: Dict
    ) -> torch.Tensor | AleatoricFlowOutput:
        labels = None
        if extra and "label" in extra:
            labels = extra["label"]

        if self.flow_mode == "vanilla":
            return self.backbone(timesteps, x, y=labels)

        if self._use_separate_heads:
            return self._forward_separate_heads(x, timesteps, labels)

        preds = self.backbone(timesteps, x, y=labels)
        mean, sigma_head = torch.chunk(preds, 2, dim=1)
        log_sigma = torch.clamp(
            sigma_head, min=self.min_log_sigma, max=self.max_log_sigma
        )
        return AleatoricFlowOutput(mean=mean, log_sigma=log_sigma)

    def _forward_separate_heads(
        self, x: torch.Tensor, timesteps: torch.Tensor, labels: Optional[torch.Tensor]
    ) -> AleatoricFlowOutput:
        # Mirrors DiT.forward but emits both heads separately.
        if labels is None:
            labels = torch.ones(x.size(0), dtype=torch.long, device=x.device) * (
                self.backbone.y_embedder.get_in_channels() - 1
            )
        x_tokens = self.backbone.x_embedder(x) + self.backbone.pos_embed
        t_emb = self.backbone.t_embedder(timesteps)
        y_emb = self.backbone.y_embedder(labels, self.training)
        cond = t_emb + y_emb
        for block in self.backbone.blocks:
            if not self.backbone.enable_gradient_checkpointing:
                x_tokens = block(x_tokens, cond)
            else:
                x_tokens = torch.utils.checkpoint.checkpoint(
                    self.backbone.ckpt_wrapper(block), x_tokens, cond
                )
        mean_tokens = self.mean_head(x_tokens, cond)
        sigma_tokens = self.log_sigma_head(x_tokens, cond)
        mean = self.backbone.unpatchify(mean_tokens)
        log_sigma = self.backbone.unpatchify(sigma_tokens)
        log_sigma = torch.clamp(
            log_sigma, min=self.min_log_sigma, max=self.max_log_sigma
        )
        return AleatoricFlowOutput(mean=mean, log_sigma=log_sigma)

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
        LOGGER.info(
            "Vanilla checkpoint load summary (missing=%d, unexpected=%d)",
            len(missing),
            len(unexpected),
        )
        if unexpected:
            LOGGER.warning(
                "Unexpected keys while loading vanilla checkpoint (ignored): %s",
                sorted(unexpected),
            )
            raise RuntimeError(
                "Unexpected keys found when loading vanilla checkpoint; "
                "this may indicate an incompatible checkpoint."
            )
        if missing:
            LOGGER.warning(
                "Missing keys while loading vanilla checkpoint (ignored): %s",
                sorted(missing),
            )
            raise RuntimeError(
                "Missing keys found when loading vanilla checkpoint; "
                "this may indicate an incompatible checkpoint."
            )
