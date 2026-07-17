# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import argparse
import gc
import logging
import math
from typing import Iterable, Optional, TYPE_CHECKING

import numpy as np

import torch
from flow_matching.loss import aleatoric_loss
from flow_matching.path import CondOTProbPath
from flow_matching.utils import autocast_context
from models.ema import EMA
from torch.nn.parallel import DistributedDataParallel
from torchmetrics.aggregation import MeanMetric
from training.grad_scaler import NativeScalerWithGradNormCount

if TYPE_CHECKING:
    from diffusers import AutoencoderKL

logger = logging.getLogger(__name__)

PRINT_FREQUENCY = 50


def skewed_timestep_sample(num_samples: int, device: torch.device) -> torch.Tensor:
    P_mean = -1.2
    P_std = 1.2
    rnd_normal = torch.randn((num_samples,), device=device)
    sigma = (rnd_normal * P_std + P_mean).exp()
    time = 1 / (1 + sigma)
    time = torch.clip(time, min=0.0001, max=1.0)
    return time


def _init_flow_metrics(
    device: torch.device,
    *,
    is_aleatoric: bool,
    include_hat_term: bool,
):
    """shared helper to build loss/metric trackers for both train loops."""
    batch_loss = MeanMetric().to(device, non_blocking=True)
    epoch_loss = MeanMetric().to(device, non_blocking=True)
    grad_norm_metric = MeanMetric().to(device, non_blocking=True)
    fm_loss_metric: Optional[MeanMetric] = None
    sigma_reg_metric: Optional[MeanMetric] = None
    hat_metric: Optional[MeanMetric] = None

    if is_aleatoric:
        fm_loss_metric = MeanMetric().to(device, non_blocking=True)
        sigma_reg_metric = MeanMetric().to(device, non_blocking=True)
    if include_hat_term and is_aleatoric:
        hat_metric = MeanMetric().to(device, non_blocking=True)

    return (
        batch_loss,
        epoch_loss,
        grad_norm_metric,
        fm_loss_metric,
        sigma_reg_metric,
        hat_metric,
    )


def _update_loss_metrics(
    loss_components,
    *,
    is_aleatoric: bool,
    include_hat_term: bool,
    fm_loss_metric: Optional[MeanMetric],
    sigma_reg_metric: Optional[MeanMetric],
    hat_metric: Optional[MeanMetric],
) -> None:
    """shared helper to update optional loss metrics from aleatoric outputs."""
    if loss_components is None:
        return
    if is_aleatoric and sigma_reg_metric is not None and fm_loss_metric is not None:
        fm_loss_metric.update(loss_components.mse.mean().detach())
        sigma_reg_metric.update(loss_components.sigma_reg.mean().detach())
    if include_hat_term and hat_metric is not None:
        hat_metric.update(loss_components.hat_correction.mean().detach())


def _compute_continuous_loss(
    *,
    model: torch.nn.Module,
    path: CondOTProbPath,
    x_0: torch.Tensor,
    x_1: torch.Tensor,
    t: torch.Tensor,
    conditioning: dict,
    device: torch.device,
    is_aleatoric: bool,
    args: argparse.Namespace,
    beta_nll_coeff: float,
):
    """shared helper for continuous-flow loss computation in both train loops."""
    path_sample = path.sample(t=t, x_0=x_0, x_1=x_1)
    x_t = path_sample.x_t
    u_t = path_sample.dx_t

    loss_components = None
    model_prediction = None
    with autocast_context(device, dtype=getattr(args, "autocast_dtype", None)):
        if is_aleatoric:
            prediction = model(x_t, t, extra=conditioning)
            loss_components = aleatoric_loss(
                prediction=prediction,
                target_velocity=u_t,
                include_hat_term=args.include_hat_term,
                hat_mode=args.hat_u_t_mode,
                loss_type=args.loss_type,
                beta_nll_beta=beta_nll_coeff,
                path=path,
                path_sample=path_sample,
                use_lfm_sampler=getattr(args, "use_lfm_sampler", False),
            )
            loss = loss_components.total.mean()
            model_prediction = prediction.mean
        else:
            model_prediction = model(x_t, t, extra=conditioning)
            loss = torch.pow(model_prediction - u_t, 2).mean()

    return loss, loss_components, model_prediction, path_sample


def _update_grad_norm_metric(
    grad_norm,
    grad_norm_metric: MeanMetric,
    device: torch.device,
) -> Optional[float]:
    """shared helper to normalize grad norm updates across train loops."""
    if grad_norm is None:
        return None
    if isinstance(grad_norm, torch.Tensor):
        grad_norm_value = grad_norm.detach()
        if grad_norm_value.device != device:
            grad_norm_value = grad_norm_value.to(device)
    else:
        grad_norm_value = torch.tensor(grad_norm, device=device)
    grad_norm_metric.update(grad_norm_value)
    return float(grad_norm_value.detach().cpu())


def _apply_optimizer_update(
    model: torch.nn.Module,
    lr_schedule: torch.optim.lr_scheduler.LRScheduler,
) -> None:
    """shared helper to apply EMA updates and LR scheduling."""
    if isinstance(model, EMA):
        model.update_ema()
    elif isinstance(model, DistributedDataParallel) and isinstance(model.module, EMA):
        model.module.update_ema()
    if lr_schedule is not None:
        lr_schedule.step()


def _log_train_step(
    *,
    epoch: int,
    data_iter_step: int,
    data_loader_len: int,
    batch_loss: MeanMetric,
    lr: float,
    last_grad_norm: Optional[float],
    is_aleatoric: bool,
    fm_loss_metric: Optional[MeanMetric],
) -> None:
    """shared helper for per-step logging."""
    message = (
        f"Epoch {epoch} [{data_iter_step}/{data_loader_len}]: "
        f"loss = {batch_loss.compute()}, lr = {lr}"
    )
    if last_grad_norm is not None:
        message += f", grad_norm = {last_grad_norm}"
    mse_value = None
    if is_aleatoric and fm_loss_metric is not None:
        mse_value = fm_loss_metric.compute()
    elif not is_aleatoric:
        mse_value = batch_loss.compute()
    if mse_value is not None:
        message += f", mse = {float(mse_value.detach().cpu())}"
    logger.info(message)


def _build_epoch_log_dict(
    *,
    epoch_loss: MeanMetric,
    grad_norm_metric: MeanMetric,
    grad_norm_metric_updated: bool,
    fm_loss_metric: Optional[MeanMetric],
    sigma_reg_metric: Optional[MeanMetric],
    hat_metric: Optional[MeanMetric],
    is_aleatoric: bool,
    grad_warmup_steps: int,
    last_warmup_scale: float,
    include_hat_term: bool,
) -> dict:
    """shared helper for end-of-epoch logging payloads."""
    log_dict = {"loss": float(epoch_loss.compute().detach().cpu())}
    if grad_norm_metric_updated:
        log_dict["grad_norm"] = float(grad_norm_metric.compute().detach().cpu())
    if is_aleatoric and fm_loss_metric is not None and sigma_reg_metric is not None:
        log_dict["mse"] = float(fm_loss_metric.compute().detach().cpu())
        log_dict["sigma_reg"] = float(sigma_reg_metric.compute().detach().cpu())
    else:
        log_dict["mse"] = log_dict["loss"]

    if grad_warmup_steps > 0:
        log_dict["grad_warmup_scale"] = float(last_warmup_scale)

    if include_hat_term and hat_metric is not None:
        log_dict["hat_correction"] = float(hat_metric.compute().detach().cpu())
    return log_dict


def train_one_epoch(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    lr_schedule: torch.torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    epoch: int,
    loss_scaler: NativeScalerWithGradNormCount,
    args: argparse.Namespace,
):
    gc.collect()
    model.train(True)
    include_hat_term = args.include_hat_term
    grad_norm_metric_updated = False
    flow_mode = getattr(args, "flow_mode", "vanilla")
    is_aleatoric = flow_mode == "aleatoric"
    if flow_mode not in {"vanilla", "aleatoric"}:
        raise ValueError(f"Unsupported flow mode '{flow_mode}'.")
    grad_warmup_steps = max(0, getattr(args, "grad_warmup_steps", 0))

    (
        batch_loss,
        epoch_loss,
        grad_norm_metric,
        fm_loss_metric,
        sigma_reg_metric,
        hat_metric,
    ) = _init_flow_metrics(
        device, is_aleatoric=is_aleatoric, include_hat_term=include_hat_term
    )

    accum_iter = args.accum_iter
    path = CondOTProbPath()

    last_grad_norm = None
    max_grad_norm = getattr(args, "clip_grad_norm", None)
    if max_grad_norm is not None and max_grad_norm <= 0:
        max_grad_norm = None

    beta_nll_coeff = args.beta_nll_beta if args.loss_type == "beta_nll" else 0.0

    last_warmup_scale = 1.0
    base_lr = optimizer.param_groups[0].get(
        "initial_lr", optimizer.param_groups[0]["lr"]
    )

    for data_iter_step, (samples, labels) in enumerate(data_loader):
        if data_iter_step % accum_iter == 0:
            optimizer.zero_grad()
            batch_loss.reset()
            if data_iter_step > 0 and args.test_run:
                break

        samples = samples.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if torch.rand(1) < args.class_drop_prob:
            conditioning = {}
        else:
            conditioning = {"label": labels}

        warmup_scale = optimizer.param_groups[0]["lr"] / max(base_lr, 1e-12)
        last_warmup_scale = warmup_scale

        # Scaling to [-1, 1] from [0, 1]
        samples = samples * 2.0 - 1.0
        noise = torch.randn_like(samples).to(device)
        if args.skewed_timesteps:
            t = skewed_timestep_sample(samples.shape[0], device=device)
        else:
            t = torch.torch.rand(samples.shape[0]).to(device)
        x_0 = samples if getattr(args, "use_lfm_sampler", False) else noise
        x_1 = noise if getattr(args, "use_lfm_sampler", False) else samples
        loss, loss_components, _, _ = _compute_continuous_loss(
            model=model,
            path=path,
            x_0=x_0,
            x_1=x_1,
            t=t,
            conditioning=conditioning,
            device=device,
            is_aleatoric=is_aleatoric,
            args=args,
            beta_nll_coeff=beta_nll_coeff,
        )

        loss_for_logging = loss
        _update_loss_metrics(
            loss_components,
            is_aleatoric=is_aleatoric,
            include_hat_term=include_hat_term,
            fm_loss_metric=fm_loss_metric,
            sigma_reg_metric=sigma_reg_metric,
            hat_metric=hat_metric,
        )

        loss_value = loss_for_logging.item()
        batch_loss.update(loss_for_logging)
        epoch_loss.update(loss_for_logging)

        if not math.isfinite(loss_value):
            raise ValueError(f"Loss is {loss_value}, stopping training")

        loss /= accum_iter

        # Loss scaler applies the optimizer when update_grad is set to true.
        # Otherwise just updates the internal gradient scales
        apply_update = (data_iter_step + 1) % accum_iter == 0
        grad_norm = loss_scaler(
            loss,
            optimizer,
            clip_grad=max_grad_norm,
            parameters=model.parameters(),
            update_grad=apply_update,
        )
        if apply_update and grad_norm is not None:
            last_grad_norm = _update_grad_norm_metric(
                grad_norm, grad_norm_metric, device
            )
            grad_norm_metric_updated = True
        if apply_update:
            _apply_optimizer_update(model, lr_schedule)

        lr = optimizer.param_groups[0]["lr"]
        if data_iter_step % PRINT_FREQUENCY == 0:
            _log_train_step(
                epoch=epoch,
                data_iter_step=data_iter_step,
                data_loader_len=len(data_loader),
                batch_loss=batch_loss,
                lr=lr,
                last_grad_norm=last_grad_norm,
                is_aleatoric=is_aleatoric,
                fm_loss_metric=fm_loss_metric,
            )

    return _build_epoch_log_dict(
        epoch_loss=epoch_loss,
        grad_norm_metric=grad_norm_metric,
        grad_norm_metric_updated=grad_norm_metric_updated,
        fm_loss_metric=fm_loss_metric,
        sigma_reg_metric=sigma_reg_metric,
        hat_metric=hat_metric,
        is_aleatoric=is_aleatoric,
        grad_warmup_steps=grad_warmup_steps,
        last_warmup_scale=last_warmup_scale,
        include_hat_term=include_hat_term and is_aleatoric,
    )


def train_one_epoch_latent(
    model: torch.nn.Module,
    autoencoder: "AutoencoderKL",
    data_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    lr_schedule: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    epoch: int,
    loss_scaler: NativeScalerWithGradNormCount,
    args: argparse.Namespace,
    *,
    scale_factor: float,
    has_labels: bool,
    latents_preencoded: bool,
):
    """Train for one epoch on latent-space data (VAE + DiT)."""

    model.train(True)
    include_hat_term = args.include_hat_term
    grad_norm_metric_updated = False
    flow_mode = getattr(args, "flow_mode", "vanilla")
    is_aleatoric = flow_mode == "aleatoric"
    if flow_mode not in {"vanilla", "aleatoric"}:
        raise ValueError(f"Unsupported flow mode '{flow_mode}'.")
    grad_warmup_steps = max(0, getattr(args, "grad_warmup_steps", 0))

    (
        batch_loss,
        epoch_loss,
        grad_norm_metric,
        fm_loss_metric,
        sigma_reg_metric,
        hat_metric,
    ) = _init_flow_metrics(
        device, is_aleatoric=is_aleatoric, include_hat_term=include_hat_term
    )

    accum_iter = args.accum_iter
    path = CondOTProbPath()

    last_grad_norm = None
    max_grad_norm = getattr(args, "clip_grad_norm", None)
    if max_grad_norm is not None and max_grad_norm <= 0:
        max_grad_norm = None

    beta_nll_coeff = args.beta_nll_beta if args.loss_type == "beta_nll" else 0.0

    last_warmup_scale = 1.0
    base_lr = optimizer.param_groups[0].get(
        "initial_lr", optimizer.param_groups[0]["lr"]
    )

    for data_iter_step, batch in enumerate(data_loader):
        if data_iter_step % accum_iter == 0:
            optimizer.zero_grad()
            batch_loss.reset()
            if data_iter_step > 0 and args.test_run:
                break
        if latents_preencoded:
            latents, labels = batch
            latents = torch.as_tensor(latents).to(device, non_blocking=True)
            labels = torch.as_tensor(labels, device=device)
        else:
            images, labels = batch
            images = images.to(device, non_blocking=True)
            labels = torch.as_tensor(labels, device=device)

        if has_labels:
            conditioning: dict[str, torch.Tensor] = {"label": labels}
        else:
            conditioning = {}

        if not latents_preencoded:
            with torch.no_grad():
                with autocast_context(device, dtype=args.autocast_dtype):
                    latents = autoencoder.encode(images).latent_dist.sample()
            latents = latents * scale_factor
        noise = torch.randn_like(latents).to(device)

        if args.skewed_timesteps:
            t = skewed_timestep_sample(latents.shape[0], device=device)
        else:
            t = torch.rand(latents.shape[0], device=device)
        x_0 = latents if getattr(args, "use_lfm_sampler", False) else noise
        x_1 = noise if getattr(args, "use_lfm_sampler", False) else latents

        warmup_scale = optimizer.param_groups[0]["lr"] / max(base_lr, 1e-12)
        last_warmup_scale = warmup_scale
        loss, loss_components, _, _ = _compute_continuous_loss(
            model=model,
            path=path,
            x_0=x_0,
            x_1=x_1,
            t=t,
            conditioning=conditioning,
            device=device,
            is_aleatoric=is_aleatoric,
            args=args,
            beta_nll_coeff=beta_nll_coeff,
        )

        loss_for_logging = loss

        _update_loss_metrics(
            loss_components,
            is_aleatoric=is_aleatoric,
            include_hat_term=include_hat_term,
            fm_loss_metric=fm_loss_metric,
            sigma_reg_metric=sigma_reg_metric,
            hat_metric=hat_metric,
        )

        loss_value = loss_for_logging.item()
        batch_loss.update(loss_for_logging)
        epoch_loss.update(loss_for_logging)

        if not np.isfinite(loss_value):
            raise ValueError(f"Loss is {loss_value}, stopping training")

        loss /= accum_iter
        apply_update = (data_iter_step + 1) % accum_iter == 0
        grad_norm = loss_scaler(
            loss,
            optimizer,
            clip_grad=max_grad_norm,
            parameters=model.parameters(),
            update_grad=apply_update,
        )
        if apply_update and grad_norm is not None:
            last_grad_norm = _update_grad_norm_metric(
                grad_norm, grad_norm_metric, device
            )
            grad_norm_metric_updated = True
        if apply_update:
            _apply_optimizer_update(model, lr_schedule)

        lr = optimizer.param_groups[0]["lr"]
        if data_iter_step % PRINT_FREQUENCY == 0:
            _log_train_step(
                epoch=epoch,
                data_iter_step=data_iter_step,
                data_loader_len=len(data_loader),
                batch_loss=batch_loss,
                lr=lr,
                last_grad_norm=last_grad_norm,
                is_aleatoric=is_aleatoric,
                fm_loss_metric=fm_loss_metric,
            )

    return _build_epoch_log_dict(
        epoch_loss=epoch_loss,
        grad_norm_metric=grad_norm_metric,
        grad_norm_metric_updated=grad_norm_metric_updated,
        fm_loss_metric=fm_loss_metric,
        sigma_reg_metric=sigma_reg_metric,
        hat_metric=hat_metric,
        is_aleatoric=is_aleatoric,
        grad_warmup_steps=grad_warmup_steps,
        last_warmup_scale=last_warmup_scale,
        include_hat_term=include_hat_term and is_aleatoric,
    )
