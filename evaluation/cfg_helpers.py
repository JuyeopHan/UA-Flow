"""Shared helper utilities for classifier-free guidance (CFG) setup."""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

from flow_matching.utils.cfg import CFGModelWrapper


def resolve_cfg_for_model(
    *,
    conditional: bool,
    cfg_scale: float,
    cfg_mode: str,
    disable_if_mode_nonfixed: bool = True,
    logger=None,
    warning_message: Optional[str] = None,
    warning_uses_values: bool = True,
) -> Tuple[float, str]:
    """Validate and optionally disable CFG for unconditional models."""
    resolved_scale = float(cfg_scale)
    resolved_mode = CFGModelWrapper._validate_cfg_mode(str(cfg_mode))
    disable_cfg = not conditional and (
        resolved_scale != 0.0 or (disable_if_mode_nonfixed and resolved_mode != "fixed")
    )
    if disable_cfg:
        if logger is not None and warning_message is not None:
            if warning_uses_values:
                logger.warning(warning_message, resolved_mode, resolved_scale)
            else:
                logger.warning(warning_message)
        return 0.0, "fixed"
    return resolved_scale, resolved_mode


def resolve_cfg_settings_for_model(
    *,
    conditional: bool,
    cfg_settings: Iterable[Tuple[str, float]],
    logger=None,
    warning_message: Optional[str] = None,
) -> List[Tuple[str, float]]:
    """Validate a CFG settings grid and disable it for unconditional models."""
    normalized: List[Tuple[str, float]] = [
        (CFGModelWrapper._validate_cfg_mode(str(mode)), float(scale))
        for mode, scale in cfg_settings
    ]
    if not conditional and any(
        mode != "fixed" or scale != 0.0 for mode, scale in normalized
    ):
        if logger is not None and warning_message is not None:
            logger.warning(warning_message)
        return [("fixed", 0.0)]
    return normalized


def build_cfg_model(
    model,
    *,
    cfg_scale: float,
    cfg_mode: str,
    autocast_dtype: str,
    eval_mode: bool = False,
) -> CFGModelWrapper:
    """Construct a CFG wrapper with optional eval mode."""
    cfg_model = CFGModelWrapper(
        model=model,
        cfg_scale=float(cfg_scale),
        cfg_mode=str(cfg_mode),
        autocast_dtype=autocast_dtype,
    )
    if eval_mode:
        cfg_model.eval()
    return cfg_model
