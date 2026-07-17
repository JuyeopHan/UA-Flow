"""Shared helpers for resolving autocast dtype defaults in evaluation scripts."""

from __future__ import annotations

from typing import Optional

import torch


def resolve_autocast_dtype(
    arg_value: Optional[str],
    ckpt_args: object,
    *,
    device: Optional[torch.device] = None,
) -> str:
    """Resolve autocast dtype from CLI/config value, checkpoint, then device default."""
    if arg_value is not None:
        return str(arg_value)
    ckpt_dtype = getattr(ckpt_args, "autocast_dtype", None)
    if ckpt_dtype is not None:
        return str(ckpt_dtype)
    if device is not None:
        return "fp16" if device.type == "cuda" else "none"
    return "fp16" if torch.cuda.is_available() else "none"
