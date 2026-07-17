"""Flow-matching helpers for score-based uncertainty estimation."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

from flow_matching.path.scheduler import SchedulerOutput
from flow_matching.utils.utils import expand_tensor_like


def _as_batch(
    value: Tensor, *, batch_size: int, device: torch.device, dtype: torch.dtype
) -> Tensor:
    if value.dim() == 0:
        value = value.expand(batch_size)
    return value.to(device=device, dtype=dtype)


def _clamp_signed(value: Tensor, *, min_abs: float) -> Tensor:
    min_tensor = torch.as_tensor(min_abs, device=value.device, dtype=value.dtype)
    signs = torch.sign(value)
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return torch.where(value.abs() < min_tensor, signs * min_tensor, value)


def velocity_to_target_batch(
    x_t: Tensor,
    velocity: Tensor,
    scheduler_output: SchedulerOutput,
    use_lfm_sampler: bool,
) -> Tensor:
    """Estimate the conditional mean E[x1 | x_t] from a velocity field.

    Args:
        x_t (Tensor): State at time t, shape (batch, ...).
        velocity (Tensor): Predicted velocity v_theta(x_t, t), shape (batch, ...).
        scheduler_output (SchedulerOutput): alpha_t, sigma_t and derivatives.
        use_lfm_sampler (bool): Whether to use the LFM (x0) sampling convention.

    Returns:
        Tensor: Estimated x1_hat with the same shape as x_t.
    """
    batch = x_t.shape[0]
    alpha_t = _as_batch(
        scheduler_output.alpha_t,
        batch_size=batch,
        device=x_t.device,
        dtype=x_t.dtype,
    )
    sigma_t = _as_batch(
        scheduler_output.sigma_t,
        batch_size=batch,
        device=x_t.device,
        dtype=x_t.dtype,
    )
    d_alpha_t = _as_batch(
        scheduler_output.d_alpha_t,
        batch_size=batch,
        device=x_t.device,
        dtype=x_t.dtype,
    )
    d_sigma_t = _as_batch(
        scheduler_output.d_sigma_t,
        batch_size=batch,
        device=x_t.device,
        dtype=x_t.dtype,
    )

    if use_lfm_sampler:
        a_t = -d_alpha_t / (-d_alpha_t * sigma_t + d_sigma_t * alpha_t)
        b_t = alpha_t / (-d_alpha_t * sigma_t + d_sigma_t * alpha_t)
    else:
        a_t = -d_sigma_t / (d_alpha_t * sigma_t - d_sigma_t * alpha_t)
        b_t = sigma_t / (d_alpha_t * sigma_t - d_sigma_t * alpha_t)

    a_t_expanded = expand_tensor_like(a_t, x_t)
    b_t_expanded = expand_tensor_like(b_t, x_t)
    return a_t_expanded * x_t + b_t_expanded * velocity


def velocity_to_score(
    x_t: Tensor,
    velocity: Tensor,
    scheduler_output: SchedulerOutput,
) -> Tensor:
    """Convert a velocity prediction into a score estimate at time t.

    Args:
        x_t (Tensor): State at time t, shape (batch, ...).
        velocity (Tensor): Predicted velocity v_theta(x_t, t), shape (batch, ...).
        scheduler_output (SchedulerOutput): alpha_t, sigma_t and derivatives.
    Returns:
        Tensor: Score estimate with the same shape as x_t.
    """
    batch = x_t.shape[0]
    alpha_t = _as_batch(
        scheduler_output.alpha_t,
        batch_size=batch,
        device=x_t.device,
        dtype=x_t.dtype,
    )
    sigma_t = _as_batch(
        scheduler_output.sigma_t,
        batch_size=batch,
        device=x_t.device,
        dtype=x_t.dtype,
    )
    d_alpha_t = _as_batch(
        scheduler_output.d_alpha_t,
        batch_size=batch,
        device=x_t.device,
        dtype=x_t.dtype,
    )
    d_sigma_t = _as_batch(
        scheduler_output.d_sigma_t,
        batch_size=batch,
        device=x_t.device,
        dtype=x_t.dtype,
    )

    a_t = -d_alpha_t / (d_sigma_t * alpha_t - d_alpha_t * sigma_t)
    b_t = alpha_t / (d_sigma_t * alpha_t - d_alpha_t * sigma_t)

    a_t_expanded = expand_tensor_like(a_t, x_t)
    b_t_expanded = expand_tensor_like(b_t, x_t)

    return a_t_expanded * x_t + b_t_expanded * velocity


__all__: Tuple[str, ...] = (
    "velocity_to_score",
    "velocity_to_target_batch",
)
