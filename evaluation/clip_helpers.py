"""CLIP feature encoding helpers for uncertainty-based filtering."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn, Tensor

_DEFAULT_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_DEFAULT_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
_CLIP_CACHE: Dict[
    Tuple[str, str, Optional[str]],
    Tuple[nn.Module, int, Tuple[float, ...], Tuple[float, ...]],
] = {}


def _resolve_clip_model_id(name: str) -> str:
    mapping = {
        "openai/clip-vit-base-patch32": "ViT-B/32",
        "openai/clip-vit-base-patch16": "ViT-B/16",
        "openai/clip-vit-large-patch14": "ViT-L/14",
    }
    return mapping.get(name, name)


def _extract_clip_normalize(preprocess) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    for transform in getattr(preprocess, "transforms", []):
        mean = getattr(transform, "mean", None)
        std = getattr(transform, "std", None)
        if mean is not None and std is not None:
            return tuple(float(v) for v in mean), tuple(float(v) for v in std)
    return _DEFAULT_CLIP_MEAN, _DEFAULT_CLIP_STD


def _get_clip_model(
    *, name: str, device: torch.device, cache_dir: Optional[Path]
) -> Tuple[nn.Module, int, Tuple[float, ...], Tuple[float, ...]]:
    resolved = _resolve_clip_model_id(name)
    cache_key = (resolved, str(device), str(cache_dir) if cache_dir else None)
    if cache_key in _CLIP_CACHE:
        return _CLIP_CACHE[cache_key]

    try:
        import clip
    except ImportError as exc:
        raise ImportError(
            "OpenAI CLIP is required for CLIP-based filtering. "
            "Install `clip` from https://github.com/openai/CLIP."
        ) from exc

    model, preprocess = clip.load(
        resolved,
        device=device,
        download_root=str(cache_dir) if cache_dir else None,
    )
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    input_resolution = int(getattr(model.visual, "input_resolution", 224))
    mean, std = _extract_clip_normalize(preprocess)
    _CLIP_CACHE[cache_key] = (model, input_resolution, mean, std)
    return model, input_resolution, mean, std


def _prepare_clip_images(
    images: Tensor,
    input_resolution: int,
    mean: Tuple[float, ...],
    std: Tuple[float, ...],
) -> Tensor:
    if images.shape[1] != 3:
        raise ValueError("CLIP encoder expects 3-channel images.")
    images = images.to(dtype=torch.float32)
    if images.max() > 1.0 or images.min() < 0.0:
        images = images.clamp(0.0, 1.0)
    if images.shape[-2:] != (input_resolution, input_resolution):
        images = F.interpolate(
            images,
            size=(input_resolution, input_resolution),
            mode="bicubic",
            align_corners=False,
        )
    mean_t = torch.tensor(mean, device=images.device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=images.device).view(1, 3, 1, 1)
    return (images - mean_t) / std_t


def _encode_clip_features(
    images: Tensor,
    *,
    model: nn.Module,
    input_resolution: int,
    mean: Tuple[float, ...],
    std: Tuple[float, ...],
    batch_size: int,
) -> Tensor:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    features: List[Tensor] = []
    for start in range(0, images.shape[0], batch_size):
        chunk = images[start : start + batch_size]
        chunk = _prepare_clip_images(chunk, input_resolution, mean, std)
        with torch.no_grad():
            chunk_features = model.encode_image(chunk)
        features.append(chunk_features.to(dtype=torch.float32))
    return torch.cat(features, dim=0)
