"""Shared covariance-estimation kernels used by uncertainty code paths."""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import AbstractContextManager
from typing import Callable

import torch
from torch import Tensor
from torch.autograd.functional import jvp as autograd_jvp


@dataclass
class Heun2CovarianceTerms:
    """Diagonal covariance terms needed by the Heun2 variance update."""

    state_stage1: Tensor
    state_stage2: Tensor
    # State-driven part of Cov(k1, k2), used with the outer Δt² / 2 factor.
    stage_cross_state: Tensor
    # Noise-driven (1 / S) Σ w_i ⊙ (J_2 w_i) term, used with the outer Δt³ / 2 factor.
    stage_cross_noise: Tensor

    @classmethod
    def zeros_like(cls, reference: Tensor) -> "Heun2CovarianceTerms":
        zeros = torch.zeros_like(reference)
        return cls(
            state_stage1=zeros.clone(),
            state_stage2=zeros.clone(),
            stage_cross_state=zeros.clone(),
            stage_cross_noise=zeros.clone(),
        )


def _sample_rademacher_like(reference: Tensor) -> Tensor:
    signs = torch.randint_like(reference, low=0, high=2, dtype=torch.int8).to(
        reference.dtype
    )
    return signs * 2.0 - 1.0


def _disable_flash_for_attention() -> AbstractContextManager:
    """Force math SDPA kernels to avoid flash/backward limitations during JVP."""
    try:
        return torch.backends.cuda.sdp_kernel(  # type: ignore[attr-defined]
            enable_flash=False, enable_math=True, enable_mem_efficient=False
        )
    except Exception:  # pragma: no cover - older PyTorch fallback

        class _Null(AbstractContextManager):
            def __enter__(self):
                try:
                    torch.backends.cuda.enable_flash_sdp(False)  # type: ignore[attr-defined]
                    torch.backends.cuda.enable_mem_efficient_sdp(False)  # type: ignore[attr-defined]
                    torch.backends.cuda.enable_math_sdp(True)  # type: ignore[attr-defined]
                except Exception:
                    pass
                return self

            def __exit__(self, exc_type, exc, tb):
                try:
                    torch.backends.cuda.enable_flash_sdp(True)  # type: ignore[attr-defined]
                    torch.backends.cuda.enable_mem_efficient_sdp(True)  # type: ignore[attr-defined]
                except Exception:
                    pass
                return False

        return _Null()


def estimate_covariance_term_random_probes_from_mean_fn(
    velocity_mean_fn: Callable[[Tensor], Tensor],
    x_t: Tensor,
    state_variance: Tensor,
    *,
    num_probes: int,
) -> Tensor:
    """Approximate diag(J_t) ⊙ Var[x_t] using random probes and JVPs."""
    if num_probes <= 0:
        return torch.zeros_like(state_variance)

    sigma = torch.sqrt(torch.clamp(state_variance, min=0.0))
    if not torch.any(sigma):
        return torch.zeros_like(state_variance)

    diag_accum = torch.zeros_like(state_variance)
    primal = x_t.detach().requires_grad_(True)
    for _ in range(num_probes):
        probe = sigma * _sample_rademacher_like(sigma)
        with _disable_flash_for_attention():
            _, jvp_out = autograd_jvp(
                velocity_mean_fn,
                inputs=(primal,),
                v=(probe,),
                create_graph=False,
                strict=True,
            )
        diag_accum.add_(probe * jvp_out)

    primal.requires_grad_(False)
    return diag_accum / float(num_probes)


def estimate_heun2_covariance_terms_random_probes_from_mean_fns(
    stage1_velocity_mean_fn: Callable[[Tensor], Tensor],
    stage2_velocity_mean_fn: Callable[[Tensor], Tensor],
    x_t: Tensor,
    x_pred: Tensor,
    state_variance: Tensor,
    stage1_velocity_variance: Tensor,
    *,
    dt: Tensor | float,
    num_probes: int,
) -> Heun2CovarianceTerms:
    """Approximate the split Heun2 covariance terms with shared Hutchinson-JVP probes."""
    if num_probes <= 0:
        return Heun2CovarianceTerms.zeros_like(state_variance)

    state_sigma = torch.sqrt(torch.clamp(state_variance, min=0.0))
    velocity_sigma = torch.sqrt(torch.clamp(stage1_velocity_variance, min=0.0))
    has_state_variance = bool(torch.any(state_sigma))
    has_velocity_variance = bool(torch.any(velocity_sigma))
    if not has_state_variance and not has_velocity_variance:
        return Heun2CovarianceTerms.zeros_like(state_variance)

    dt_tensor = torch.as_tensor(dt, dtype=state_variance.dtype, device=x_t.device)
    cov_x_k1 = torch.zeros_like(state_variance)
    cov_x_k2 = torch.zeros_like(state_variance)
    cov_k1_k2_state = torch.zeros_like(state_variance)
    cov_k1_k2_noise = torch.zeros_like(state_variance)

    primal_stage1 = x_t.detach().requires_grad_(True)
    primal_stage2 = x_pred.detach().requires_grad_(True)
    for _ in range(num_probes):
        if has_state_variance:
            state_probe = state_sigma * _sample_rademacher_like(state_sigma)
            with _disable_flash_for_attention():
                _, j1_state = autograd_jvp(
                    stage1_velocity_mean_fn,
                    inputs=(primal_stage1,),
                    v=(state_probe,),
                    create_graph=False,
                    strict=True,
                )
                composed_probe = state_probe + dt_tensor * j1_state
                _, j2_composed = autograd_jvp(
                    stage2_velocity_mean_fn,
                    inputs=(primal_stage2,),
                    v=(composed_probe,),
                    create_graph=False,
                    strict=True,
                )
            cov_x_k1.add_(state_probe * j1_state)
            cov_x_k2.add_(state_probe * j2_composed)
            cov_k1_k2_state.add_(j1_state * j2_composed)

        if has_velocity_variance:
            velocity_probe = velocity_sigma * _sample_rademacher_like(velocity_sigma)
            with _disable_flash_for_attention():
                _, j2_velocity = autograd_jvp(
                    stage2_velocity_mean_fn,
                    inputs=(primal_stage2,),
                    v=(velocity_probe,),
                    create_graph=False,
                    strict=True,
                )
            cov_k1_k2_noise.add_(velocity_probe * j2_velocity)

    primal_stage1.requires_grad_(False)
    primal_stage2.requires_grad_(False)
    scale = 1.0 / float(num_probes)
    return Heun2CovarianceTerms(
        state_stage1=cov_x_k1 * scale,
        state_stage2=cov_x_k2 * scale,
        stage_cross_state=cov_k1_k2_state * scale,
        stage_cross_noise=cov_k1_k2_noise * scale,
    )


def estimate_covariance_term_monte_carlo_from_mean_fn(
    velocity_mean_fn: Callable[[Tensor], Tensor],
    x_t: Tensor,
    state_variance: Tensor,
    *,
    num_samples: int,
) -> Tensor:
    """Approximate diag(Cov[x_t, u_t]) using Monte Carlo samples."""
    if num_samples <= 0:
        return torch.zeros_like(state_variance)

    base_state = x_t.detach()
    if not torch.any(state_variance):
        return torch.zeros_like(state_variance)

    std = torch.sqrt(torch.clamp(state_variance, min=0.0))
    cross_sum = torch.zeros_like(base_state)
    velocity_sum = torch.zeros_like(base_state)
    for _ in range(num_samples):
        noise = torch.randn_like(std)
        sampled_state = base_state + noise * std
        velocity = velocity_mean_fn(sampled_state)
        cross_sum.add_(sampled_state * velocity)
        velocity_sum.add_(velocity)
    mean_velocity = velocity_sum / float(num_samples)
    return cross_sum / float(num_samples) - mean_velocity * base_state
