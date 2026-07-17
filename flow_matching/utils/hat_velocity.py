r"""Utilities for constructing different :math:`\hat{u}_t` estimators."""

from __future__ import annotations

from typing import Literal

import torch

from flow_matching.path.path_sample import PathSample
from flow_matching.path.scheduler.scheduler import Scheduler

HatUTMode = Literal["stop_grad", "batch_expectation", "mixture"]


def compute_hat_u_t(
    mode: HatUTMode,
    *,
    predicted_mean: torch.Tensor,
    path_sample: PathSample,
    scheduler: Scheduler,
    use_lfm_sampler: bool = False,
) -> torch.Tensor:
    """Compute :math:`\\hat{u}_t` according to the requested strategy."""

    if mode == "stop_grad":
        return predicted_mean.detach()
    if mode == "batch_expectation":
        return _batch_expectation_hat(
            path_sample=path_sample,
            scheduler=scheduler,
            use_lfm_sampler=use_lfm_sampler,
        )
    if mode == "mixture":
        stop_grad_hat = predicted_mean.detach()
        batch_hat = _batch_expectation_hat(
            path_sample=path_sample,
            scheduler=scheduler,
            use_lfm_sampler=use_lfm_sampler,
        )
        return 0.01 * stop_grad_hat + 0.99 * batch_hat
    raise ValueError(f"Unsupported hat_u_t mode: {mode}")


def _batch_expectation_hat(
    path_sample: PathSample,
    scheduler: Scheduler,
    *,
    use_lfm_sampler: bool = False,
) -> torch.Tensor:
    # Gather batch tensors: x_t, x_0, x_1 in (B, C, ...), scalar timesteps t in (B,)
    x_t = path_sample.x_t
    x_1 = path_sample.x_1
    x_0 = path_sample.x_0
    t = path_sample.t

    # Record batch size and trailing spatial dimensions so we can reshape later.
    batch = x_t.shape[0]
    feature_dims = x_t.shape[1:]

    # Evaluate affine path coefficients and reshape each (B,) vector to broadcast over spatial dims.
    scheduler_output = scheduler(t)
    alpha_t = scheduler_output.alpha_t.view(batch, *([1] * len(feature_dims)))
    sigma_t = scheduler_output.sigma_t.view(batch, *([1] * len(feature_dims)))
    d_alpha_t = scheduler_output.d_alpha_t.view(batch, *([1] * len(feature_dims)))
    d_sigma_t = scheduler_output.d_sigma_t.view(batch, *([1] * len(feature_dims)))

    # Flatten per-sample tensors to (B, D) for pairwise residual computation.
    x_t_flat = x_t.view(batch, -1)
    x_ref = x_0 if use_lfm_sampler else x_1
    x_ref_flat = x_ref.view(batch, -1)
    alpha_flat = scheduler_output.alpha_t.view(batch, 1)
    sigma_flat = scheduler_output.sigma_t.view(batch, 1)
    mean_flat = sigma_flat if use_lfm_sampler else alpha_flat
    noise_flat = alpha_flat if use_lfm_sampler else sigma_flat

    # delta[i, j, :] is the residual between x_t^i and mean_t^i * x_ref^j.
    delta = x_t_flat[:, None, :] - mean_flat[:, None] * x_ref_flat[None, :, :]
    # Convert residuals into log-weights under Gaussian noise scale.
    log_weights = -0.5 * (
        delta.pow(2).sum(dim=-1) / torch.clamp(noise_flat.pow(2), min=1e-8)
    )

    # Normalise responsibilities across the second batch dimension (pairs over j).
    weights = torch.softmax(log_weights, dim=1)
    weights = weights.view(batch, batch, *([1] * len(feature_dims)))

    # Affine coefficients a_t, b_t broadcast to match the spatial layout.
    if use_lfm_sampler:
        a_t = torch.clamp(
            d_alpha_t / torch.clamp(alpha_t, min=1e-8), min=-1e6, max=1e6
        )
        b_t = (d_sigma_t * alpha_t - d_alpha_t * sigma_t) / torch.clamp(
            alpha_t, min=1e-8
        )
    else:
        a_t = torch.clamp(
            d_sigma_t / torch.clamp(sigma_t, min=1e-8), min=-1e6, max=1e6
        )
        b_t = (d_alpha_t * sigma_t - d_sigma_t * alpha_t) / torch.clamp(
            sigma_t, min=1e-8
        )

    # Compute candidate velocities for every (i, j) pair and weight-average over j.
    u_candidates = (
        a_t[:, None, ...] * x_t[:, None, ...]
        + b_t[:, None, ...] * x_ref[None, :, ...]
    )
    hat_u = torch.sum(weights * u_candidates, dim=1)
    return hat_u.detach()
