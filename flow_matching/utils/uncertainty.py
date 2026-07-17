"""Utilities for decomposing predictive uncertainty."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import torch


@dataclass
class UncertaintyDecomposition:
    """Container holding per-dimension uncertainty terms."""

    mean: torch.Tensor
    aleatoric: torch.Tensor
    epistemic: Optional[torch.Tensor] = None


class SupportsAleatoricPrediction(Protocol):
    """Protocol for objects exposing mean and log standard deviation tensors."""

    mean: torch.Tensor
    log_sigma: torch.Tensor


def compute_aleatoric_uncertainty(
    prediction: SupportsAleatoricPrediction,
) -> UncertaintyDecomposition:
    """
    Decompose variance for a model that predicts Gaussian mean and log standard deviation.

    Args:
        prediction (SupportsAleatoricPrediction): Model output providing ``mean`` and ``log_sigma`` tensors.

    Returns:
        UncertaintyDecomposition: Mean and aleatoric variance.
    """
    variance = torch.exp(2.0 * prediction.log_sigma)
    return UncertaintyDecomposition(mean=prediction.mean, aleatoric=variance)


def propagate_variance_euler(
    var_t: torch.Tensor,
    var_velocity_t: torch.Tensor,
    dt: float,
    covariance_term: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Update marginal variance using Euler integration.

    Args:
        var_t (torch.Tensor): Current state variance.
        var_velocity_t (torch.Tensor): Instantaneous variance of the velocity field.
        dt (float): Integration step size.
        covariance_term (Optional[torch.Tensor]): Optional approximation of the
            covariance correction ``2Δt · diag(J_t) ⊙ Var[x_t]``.

    Returns:
        torch.Tensor: Updated variance tensor after advancing one Euler step.
    """

    if isinstance(dt, torch.Tensor):
        dt_tensor = dt.to(dtype=var_t.dtype, device=var_t.device)
    else:
        dt_tensor = torch.tensor(dt, dtype=var_t.dtype, device=var_t.device)

    dt_sq = dt_tensor * dt_tensor
    base = var_t + dt_sq * var_velocity_t
    if covariance_term is not None:
        candidate = base + 2.0 * dt_tensor * covariance_term
        upper = 2.0 * base
        lower = torch.zeros_like(base)
        return torch.clamp(candidate, max=upper, min=lower)

    return base


def propagate_variance_heun2(
    var_t: torch.Tensor,
    var_velocity_stage1: torch.Tensor,
    var_velocity_stage2: torch.Tensor,
    dt: float,
    covariance_x_k1: Optional[torch.Tensor] = None,
    covariance_x_k2: Optional[torch.Tensor] = None,
    covariance_k1_k2_state: Optional[torch.Tensor] = None,
    covariance_k1_k2_noise: Optional[torch.Tensor] = None,
    covariance_k1_k2: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Update marginal variance using the Heun2 rule from ``docs/heun2_variance_propagation.md``.

    Args:
        var_t (torch.Tensor): Current state variance.
        var_velocity_stage1 (torch.Tensor): Stage-1 velocity variance ``Var[k1]``.
        var_velocity_stage2 (torch.Tensor): Stage-2 velocity variance ``Var[k2]``.
        dt (float): Integration step size.
        covariance_x_k1 (Optional[torch.Tensor]): Approximation of ``Cov(x_t, k1)``.
        covariance_x_k2 (Optional[torch.Tensor]): Approximation of ``Cov(x_t, k2)``.
        covariance_k1_k2_state (Optional[torch.Tensor]): State-driven part of
            ``Cov(k1, k2)`` before the outer ``Δt² / 2`` factor.
        covariance_k1_k2_noise (Optional[torch.Tensor]): Noise-driven probe term
            ``(1 / S) Σ w_i ⊙ (J_2 w_i)`` before the outer ``Δt³ / 2`` factor.
        covariance_k1_k2 (Optional[torch.Tensor]): Backwards-compatible combined
            approximation of ``Cov(k1, k2)``.

    Returns:
        torch.Tensor: Updated variance tensor after advancing one Heun2 step.
    """

    if isinstance(dt, torch.Tensor):
        dt_tensor = dt.to(dtype=var_t.dtype, device=var_t.device)
    else:
        dt_tensor = torch.tensor(dt, dtype=var_t.dtype, device=var_t.device)

    if covariance_k1_k2 is not None and (
        covariance_k1_k2_state is not None or covariance_k1_k2_noise is not None
    ):
        raise ValueError(
            "Pass either covariance_k1_k2 or the split "
            "covariance_k1_k2_state/covariance_k1_k2_noise terms, not both."
        )

    dt_sq = dt_tensor * dt_tensor
    updated = var_t + 0.25 * dt_sq * (var_velocity_stage1 + var_velocity_stage2)
    if covariance_x_k1 is not None:
        updated = updated + dt_tensor * covariance_x_k1
    if covariance_x_k2 is not None:
        updated = updated + dt_tensor * covariance_x_k2
    if covariance_k1_k2 is not None:
        updated = updated + 0.5 * dt_sq * covariance_k1_k2
    if covariance_k1_k2_state is not None:
        updated = updated + 0.5 * dt_sq * covariance_k1_k2_state
    if covariance_k1_k2_noise is not None:
        updated = updated + 0.5 * dt_sq * dt_tensor * covariance_k1_k2_noise
    return torch.clamp(updated, min=0.0)
