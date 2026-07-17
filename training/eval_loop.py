# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import gc
import logging
import os
from argparse import Namespace
from pathlib import Path
from typing import Iterable, Optional, TYPE_CHECKING

import PIL.Image

import torch
from evaluation.metric import calc_fid, FIDStatistics
from flow_matching.solver.ode_solver import ODESolver
from flow_matching.utils import autocast_context, MeanVelocityWrapper
from flow_matching.utils.cfg import CFGModelWrapper
from torch.nn.parallel import DistributedDataParallel
from torchvision.utils import make_grid, save_image
from training import distributed_mode
from training.edm_time_discretization import get_time_discretization

if TYPE_CHECKING:
    from diffusers import AutoencoderKL

logger = logging.getLogger(__name__)

PRINT_FREQUENCY = 50


def eval_model(
    model: DistributedDataParallel,
    data_loader: Iterable,
    device: torch.device,
    epoch: int,
    fid_samples: int,
    args: Namespace,
    wandb_logger: Optional[object] = None,
):
    gc.collect()
    cfg_scaled_model = CFGModelWrapper(
        model=model,
        autocast_dtype=getattr(args, "autocast_dtype", "fp16"),
        cfg_scale=getattr(args, "cfg_scale", 0.0),
    )
    cfg_scaled_model.train(False)

    velocity_model = MeanVelocityWrapper(
        cfg_scaled_model, autocast_dtype=getattr(args, "autocast_dtype", None)
    )
    solver = ODESolver(velocity_model=velocity_model)
    ode_opts = args.ode_options

    real_stats = FIDStatistics(device=device)
    synthetic_stats = FIDStatistics(device=device)

    num_synthetic = 0
    snapshots_saved = False
    snapshot_dir: Optional[Path] = None
    snapshot_path: Optional[str] = None
    if args.output_dir:
        snapshot_dir = Path(args.output_dir) / "snapshots"
        snapshot_dir.mkdir(parents=True, exist_ok=True)

    max_reals = getattr(args, "fid_samples_real", None) or fid_samples
    for data_iter_step, (samples, labels) in enumerate(data_loader):
        samples = samples.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if real_stats._num_examples < max_reals:
            remaining_real = max_reals - real_stats._num_examples
            real_stats.update(samples[:remaining_real])
        if real_stats._num_examples >= max_reals and num_synthetic >= fid_samples:
            break

        if num_synthetic < fid_samples:
            cfg_scaled_model.reset_nfe_counter()
            # Continuous sampling
            x_0 = torch.randn(samples.shape, dtype=torch.float32, device=device)

            if args.edm_schedule:
                time_grid = get_time_discretization(nfes=ode_opts["nfe"])
            else:
                time_grid = torch.tensor([0.0, 1.0], device=device)

            synthetic_samples = solver.sample(
                time_grid=time_grid,
                x_init=x_0,
                method=args.ode_method,
                return_intermediates=False,
                atol=ode_opts["atol"] if "atol" in ode_opts else 1e-5,
                rtol=ode_opts["rtol"] if "rtol" in ode_opts else 1e-5,
                step_size=ode_opts["step_size"] if "step_size" in ode_opts else None,
                label=labels,
                cfg_scale=args.cfg_scale,
            )

            # Scaling to [0, 1] from [-1, 1]
            synthetic_samples = torch.clamp(
                synthetic_samples * 0.5 + 0.5, min=0.0, max=1.0
            )
            synthetic_samples = torch.floor(synthetic_samples * 255)
            synthetic_samples = synthetic_samples.to(torch.float32) / 255.0
            logger.info(
                f"{samples.shape[0]} samples generated in {cfg_scaled_model.get_nfe()} evaluations."
            )
            if num_synthetic + synthetic_samples.shape[0] > fid_samples:
                synthetic_samples = synthetic_samples[: fid_samples - num_synthetic]
            synthetic_stats.update(synthetic_samples)
            num_synthetic += synthetic_samples.shape[0]
            if not snapshots_saved:
                if snapshot_dir is not None:
                    snapshot_path_obj = snapshot_dir / f"{epoch}_{data_iter_step}.png"
                    save_image(
                        synthetic_samples,
                        fp=snapshot_path_obj,
                    )
                    snapshot_path = str(snapshot_path_obj)
                if wandb_logger is not None:
                    grid = (
                        make_grid(synthetic_samples, nrow=8)
                        .clamp(0.0, 1.0)
                        .to(torch.float32)
                    )
                    image = wandb_logger.Image(
                        grid.permute(1, 2, 0).cpu().numpy(),
                        caption=f"Epoch {epoch} Eval Samples",
                    )
                    wandb_logger.log({"eval/snapshots": image}, step=epoch)
                snapshots_saved = True

            if args.save_fid_samples and args.output_dir:
                images_np = (
                    (synthetic_samples * 255.0)
                    .clip(0, 255)
                    .to(torch.uint8)
                    .permute(0, 2, 3, 1)
                    .cpu()
                    .numpy()
                )
                for batch_index, image_np in enumerate(images_np):
                    image_dir = Path(args.output_dir) / "fid_samples"
                    os.makedirs(image_dir, exist_ok=True)
                    image_path = (
                        image_dir
                        / f"{distributed_mode.get_rank()}_{data_iter_step}_{batch_index}.png"
                    )
                    PIL.Image.fromarray(image_np, "RGB").save(image_path)

        if not args.compute_fid:
            stats = {}
            if snapshot_path is not None:
                stats["snapshot_path"] = snapshot_path
            return stats

        if data_iter_step % PRINT_FREQUENCY == 0 and synthetic_stats._num_examples > 0:
            gc.collect()
            running_fid = calc_fid(real_stats, synthetic_stats)
            logger.info(
                f"Evaluating [{data_iter_step}/{len(data_loader)}] samples generated [{num_synthetic}/{fid_samples}] running fid {running_fid}"
            )

        if args.test_run:
            break

    fid_value = float(calc_fid(real_stats, synthetic_stats))
    stats = {"fid": fid_value}
    if synthetic_stats._num_examples > 0:
        stats["inception_score"] = float(synthetic_stats.inception_score)
    if snapshot_path is not None:
        stats["snapshot_path"] = snapshot_path
    return stats


def eval_model_latent(
    model: DistributedDataParallel,
    autoencoder: "AutoencoderKL",
    data_loader: Iterable,
    device: torch.device,
    epoch: int,
    fid_samples: int,
    args: Namespace,
    *,
    scale_factor: float,
    latent_channels: int,
    latent_resolution: int,
    wandb_logger: Optional[object] = None,
):
    """Evaluate a latent-space model by decoding samples for FID computation."""

    gc.collect()
    cfg_scaled_model = CFGModelWrapper(
        model=model,
        autocast_dtype=getattr(args, "autocast_dtype", "fp16"),
        cfg_scale=getattr(args, "cfg_scale", 0.0),
    )
    cfg_scaled_model.train(False)

    velocity_model = MeanVelocityWrapper(
        cfg_scaled_model, autocast_dtype=getattr(args, "autocast_dtype", None)
    )
    solver = ODESolver(velocity_model=velocity_model)
    ode_opts = args.ode_options
    use_lfm_sampler = getattr(args, "use_lfm_sampler", False)

    real_stats = FIDStatistics(device=device)
    synthetic_stats = FIDStatistics(device=device)

    num_synthetic = 0
    snapshots_saved = False
    snapshot_dir: Optional[Path] = None
    snapshot_path: Optional[str] = None
    if args.output_dir:
        snapshot_dir = Path(args.output_dir) / "snapshots"
        snapshot_dir.mkdir(parents=True, exist_ok=True)

    max_reals = getattr(args, "fid_samples_real", None) or fid_samples
    for data_iter_step, (images, labels) in enumerate(data_loader):
        images = images.to(device, non_blocking=True)
        labels = torch.as_tensor(labels, device=device)

        real_images = torch.clamp((images + 1.0) * 0.5, min=0.0, max=1.0)
        if real_stats._num_examples < max_reals:
            remaining_real = max_reals - real_stats._num_examples
            real_stats.update(real_images[:remaining_real])
        if real_stats._num_examples >= max_reals and num_synthetic >= fid_samples:
            break

        if num_synthetic < fid_samples:
            cfg_scaled_model.reset_nfe_counter()
            latent_shape = (
                images.shape[0],
                latent_channels,
                latent_resolution,
                latent_resolution,
            )
            x_0 = torch.randn(latent_shape, dtype=torch.float32, device=device)

            if use_lfm_sampler:
                time_grid = torch.tensor([1.0, 0.0], device=device)
            elif args.edm_schedule:
                time_grid = get_time_discretization(nfes=ode_opts["nfe"])
            else:
                time_grid = torch.tensor([0.0, 1.0], device=device)

            synthetic_latents = solver.sample(
                time_grid=time_grid,
                x_init=x_0,
                method=args.ode_method,
                return_intermediates=False,
                atol=ode_opts["atol"] if "atol" in ode_opts else 1e-5,
                rtol=ode_opts["rtol"] if "rtol" in ode_opts else 1e-5,
                step_size=ode_opts["step_size"] if "step_size" in ode_opts else None,
                label=labels,
                cfg_scale=args.cfg_scale,
            )
            with torch.no_grad():
                with autocast_context(
                    device, dtype=getattr(args, "autocast_dtype", None)
                ):
                    decoded = autoencoder.decode(
                        synthetic_latents / scale_factor
                    ).sample
            synthetic_samples = torch.clamp((decoded + 1.0) * 0.5, min=0.0, max=1.0)
            synthetic_samples = torch.floor(synthetic_samples * 255.0) / 255.0
            logger.info(
                f"{images.shape[0]} samples generated in {cfg_scaled_model.get_nfe()} evaluations."
            )
            if num_synthetic + synthetic_samples.shape[0] > fid_samples:
                synthetic_samples = synthetic_samples[: fid_samples - num_synthetic]
            synthetic_stats.update(synthetic_samples)
            num_synthetic += synthetic_samples.shape[0]
            if not snapshots_saved:
                if snapshot_dir is not None:
                    snapshot_path_obj = snapshot_dir / f"{epoch}_{data_iter_step}.png"
                    save_image(
                        synthetic_samples,
                        fp=snapshot_path_obj,
                    )
                    snapshot_path = str(snapshot_path_obj)
                if wandb_logger is not None:
                    grid = (
                        make_grid(synthetic_samples, nrow=8)
                        .clamp(0.0, 1.0)
                        .to(torch.float32)
                    )
                    image = wandb_logger.Image(
                        grid.permute(1, 2, 0).cpu().numpy(),
                        caption=f"Epoch {epoch} Eval Samples",
                    )
                    wandb_logger.log({"eval/snapshots": image}, step=epoch)
                snapshots_saved = True

            if args.save_fid_samples and args.output_dir:
                images_np = (
                    (synthetic_samples * 255.0)
                    .clip(0, 255)
                    .to(torch.uint8)
                    .permute(0, 2, 3, 1)
                    .cpu()
                    .numpy()
                )
                for batch_index, image_np in enumerate(images_np):
                    image_dir = Path(args.output_dir) / "fid_samples"
                    os.makedirs(image_dir, exist_ok=True)
                    image_path = (
                        image_dir
                        / f"{distributed_mode.get_rank()}_{data_iter_step}_{batch_index}.png"
                    )
                    PIL.Image.fromarray(image_np, "RGB").save(image_path)

        if not args.compute_fid:
            stats = {}
            if snapshot_path is not None:
                stats["snapshot_path"] = snapshot_path
            return stats
        if data_iter_step % PRINT_FREQUENCY == 0 and synthetic_stats._num_examples > 0:
            gc.collect()
            running_fid = calc_fid(real_stats, synthetic_stats)
            logger.info(
                f"Evaluating [{data_iter_step}/{len(data_loader)}] samples generated [{num_synthetic}/{fid_samples}] running fid {running_fid}"
            )

        if args.test_run:
            break

    fid_value = float(calc_fid(real_stats, synthetic_stats))
    stats = {"fid": fid_value}
    if synthetic_stats._num_examples > 0:
        stats["inception_score"] = float(synthetic_stats.inception_score)
    if snapshot_path is not None:
        stats["snapshot_path"] = snapshot_path
    return stats
