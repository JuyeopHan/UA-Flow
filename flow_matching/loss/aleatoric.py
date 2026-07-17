"""Aleatoric flow-matching loss utilities."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from flow_matching.utils.hat_velocity import compute_hat_u_t, HatUTMode


@dataclass
class AleatoricLossOutput:
    """Container bundling aleatoric loss components."""

    total: torch.Tensor
    mse: torch.Tensor
    sigma_reg: torch.Tensor
    weighted_mse: torch.Tensor
    hat_correction: torch.Tensor


def aleatoric_loss(
    *,
    prediction,
    target_velocity: torch.Tensor,
    include_hat_term: bool,
    hat_mode: HatUTMode,
    loss_type: str = "nll",
    beta_nll_beta: float = 0.0,
    path,
    path_sample,
    use_lfm_sampler: bool = False,
) -> AleatoricLossOutput:
    """Compute per-element aleatoric Gaussian loss with optional hat-velocity correction."""

    mean = prediction.mean
    log_sigma = prediction.log_sigma

    mse = torch.pow(mean - target_velocity, 2)
    inv_sigma_sq = torch.exp(-2.0 * log_sigma)
    weighted_mse = 0.5 * inv_sigma_sq * mse

    hat_correction = torch.zeros_like(weighted_mse)
    loss = weighted_mse + log_sigma

    if include_hat_term:
        hat_u = compute_hat_u_t(
            hat_mode,
            predicted_mean=mean,
            path_sample=path_sample,
            scheduler=path.scheduler,
            use_lfm_sampler=use_lfm_sampler,
        )
        hat_correction = 0.5 * inv_sigma_sq * (hat_u.pow(2) - target_velocity.pow(2))
        loss = loss + hat_correction

    if loss_type == "beta_nll":
        if beta_nll_beta < 0.0:
            raise ValueError("β for β-NLL must be non-negative.")
        if beta_nll_beta > 0.0:
            variance = torch.exp(2.0 * log_sigma.detach())
            scaling = torch.pow(torch.clamp(variance, min=1e-12), beta_nll_beta)
            loss = loss * scaling
    elif loss_type != "nll":
        raise ValueError(f"Unsupported aleatoric loss type: {loss_type}")

    return AleatoricLossOutput(
        total=loss,
        mse=mse,
        sigma_reg=log_sigma,
        weighted_mse=weighted_mse,
        hat_correction=hat_correction,
    )
