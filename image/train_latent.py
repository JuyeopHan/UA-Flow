# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
"""
Latent-space flow-matching training with a DiT backbone and SD VAE encoder.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Tuple

import torch
from diffusers import AutoencoderKL
from models.DiT import DiT_models
from models.ema import EMA
from models.latent_dit_wrapper import LatentDiTWrapper
from torch.nn.parallel import DistributedDataParallel
from training import distributed_mode
from training.data_transform import CachedLatentDataset, get_latent_dataset
from training.eval_loop import eval_model_latent
from training.grad_scaler import NativeScalerWithGradNormCount as NativeScaler
from training.load_and_save import load_model, save_model
from training.train_loop import train_one_epoch_latent

from .train_arg_parser import add_common_args
from .train_shared import (
    _hydrate_aleatoric_flags_from_checkpoint,
    build_lr_scheduler,
    build_optimizer,
    configure_single_node_ddp_env,
    find_free_port,
    parse_args_with_hydra,
    save_args_and_set_seed,
)

logger = logging.getLogger(__name__)


def get_args_parser():
    parser = argparse.ArgumentParser("Latent flow-matching training", add_help=False)
    add_common_args(parser)
    parser.add_argument("--dataset", default="imagenet_128", type=str)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--vae_downsample_factor", type=int, default=8)
    parser.add_argument("--latent_scale_factor", type=float, default=0.18215)
    parser.add_argument(
        "--latent_cache_dir",
        type=str,
        default=None,
        help="Directory containing precomputed latents (metadata.json + shard files).",
    )
    parser.add_argument(
        "--latent_cache_dtype",
        type=str,
        default=None,
        help="Optional dtype override when loading cached latents (fp16, bf16, fp32).",
    )
    parser.add_argument(
        "--pretrained_autoencoder_ckpt",
        type=str,
        default="stabilityai/sd-vae-ft-mse",
        help="HuggingFace repo or local path for the first-stage autoencoder.",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="DiT-B/2",
        choices=list(DiT_models.keys()),
        help="DiT backbone variant.",
    )
    parser.add_argument("--label_dropout", type=float, default=0.0)
    parser.add_argument(
        "--use_grad_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing for mem saving",
    )
    parser.add_argument("--num_classes", type=int, default=None)
    parser.add_argument(
        "--use_separate_sigma_head",
        action="store_true",
        help="Use a separate sigma head for aleatoric finetuning (enabled automatically when --init_from_vanilla is set).",
    )
    parser.add_argument(
        "--use_lfm_sampler",
        action="store_true",
        help="Use LFM-style reverse-time sampling (t=1→0) to mirror original LFM evaluation.",
    )
    parser.add_argument(
        "--save_every", default=50, type=int, help="Checkpoint every N epochs."
    )
    # Override image-space defaults that differ for latent training.
    parser.set_defaults(
        batch_size=64,
        epochs=900,
        optimizer_betas=[0.9, 0.999],
        data_path="./data",
        output_dir="./output_dir/latent",
    )
    return parser


def _prepare_autoencoder(
    args: argparse.Namespace, device: torch.device
) -> Tuple[AutoencoderKL, float]:
    autoencoder = AutoencoderKL.from_pretrained(args.pretrained_autoencoder_ckpt).to(
        device
    )
    autoencoder.eval()
    for param in autoencoder.parameters():
        param.requires_grad = False

    scale_factor = args.latent_scale_factor
    if scale_factor is None:
        scale_factor = float(getattr(autoencoder.config, "scaling_factor", 1.0))
    return autoencoder, scale_factor


def _default_num_classes(dataset, has_labels: bool, explicit: int | None) -> int:
    if explicit is not None:
        return explicit
    if not has_labels:
        return 1
    num_classes = len(getattr(dataset, "classes", []))
    return num_classes if num_classes > 0 else 1


def main(args):
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stdout,
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    distributed_mode.init_distributed_mode(args)

    flow_mode = getattr(args, "flow_mode", "vanilla")
    if flow_mode not in {"vanilla", "aleatoric"}:
        raise ValueError(f"Unsupported flow_mode '{flow_mode}'.")
    if flow_mode == "aleatoric" and args.init_from_vanilla:
        args.use_separate_sigma_head = True

    if args.use_wandb:
        import wandb
    else:
        wandb = None

    if args.use_wandb and distributed_mode.is_main_process():
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            config=vars(args),
        )

    device = save_args_and_set_seed(args)

    dataset_train, has_labels = get_latent_dataset(args)
    cached_latents = isinstance(dataset_train, CachedLatentDataset)
    logger.info(dataset_train)
    if cached_latents:
        logger.info(
            "Using cached latents from %s (samples=%d, dtype=%s)",
            args.latent_cache_dir,
            len(dataset_train),
            getattr(dataset_train, "dtype", None),
        )

    num_tasks = distributed_mode.get_world_size()
    global_rank = distributed_mode.get_rank()
    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
    )
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train,
        sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )
    logger.info(str(sampler_train))

    data_loader_eval = data_loader_train
    if cached_latents:
        eval_args = argparse.Namespace(**vars(args))
        eval_args.latent_cache_dir = None
        eval_args.latent_cache_dtype = None
        dataset_eval, _ = get_latent_dataset(eval_args)
        sampler_eval = torch.utils.data.DistributedSampler(
            dataset_eval, num_replicas=num_tasks, rank=global_rank, shuffle=False
        )
        data_loader_eval = torch.utils.data.DataLoader(
            dataset_eval,
            sampler=sampler_eval,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=False,
        )
        logger.info(
            "Built eval dataloader from raw images since cached latents are used for training."
        )

    autoencoder, scale_factor = _prepare_autoencoder(args, device)
    latent_channels_from_autoencoder = getattr(
        autoencoder.config, "latent_channels", None
    )
    if latent_channels_from_autoencoder is None:
        latent_channels_from_autoencoder = getattr(args, "latent_channels", 4)

    latent_resolution = args.image_size // args.vae_downsample_factor
    if cached_latents and getattr(dataset_train, "latent_shape", None):
        latent_channels = dataset_train.latent_shape[0]
        cached_resolution = dataset_train.latent_shape[-1]
        if cached_resolution != latent_resolution:
            raise ValueError(
                f"Cached latent resolution {cached_resolution} does not match expected {latent_resolution}."
            )
    else:
        latent_channels = latent_channels_from_autoencoder

    cache_scale = dataset_train.scale_factor if cached_latents else None
    if cache_scale is not None:
        if not math.isclose(cache_scale, scale_factor, rel_tol=1e-4, abs_tol=1e-5):
            raise ValueError(
                f"Cached latent scale_factor {cache_scale} does not match autoencoder scale_factor {scale_factor}."
            )
        scale_factor = cache_scale
    if latent_resolution <= 0:
        raise ValueError(
            "Invalid latent resolution computed from image_size and vae_downsample_factor."
        )
    logger.info(
        "Latent resolution: %s (image_size=%s, downsample=%s)",
        latent_resolution,
        args.image_size,
        args.vae_downsample_factor,
    )

    num_classes = _default_num_classes(dataset_train, has_labels, args.num_classes)

    model = LatentDiTWrapper(
        model_type=args.model_type,
        img_resolution=latent_resolution,
        in_channels=latent_channels,
        num_classes=num_classes,
        label_dropout=args.label_dropout,
        flow_mode=flow_mode,
        min_log_sigma=args.min_log_sigma,
        max_log_sigma=args.max_log_sigma,
        init_from_vanilla=args.init_from_vanilla,
        use_separate_sigma_head=args.use_separate_sigma_head,
    )

    if args.use_grad_checkpointing:
        model.set_gradient_checkpointing()

    if args.use_ema:
        model = EMA(model=model, decay=0.9999)

    model.to(device)

    model_without_ddp = model
    logger.info(str(model_without_ddp))

    eff_batch_size = (
        args.batch_size * args.accum_iter * distributed_mode.get_world_size()
    )
    logger.info(f"Learning rate: {args.lr:.2e}")
    logger.info(f"Accumulate grad iterations: {args.accum_iter}")
    logger.info(f"Effective batch size: {eff_batch_size}")

    if args.distributed:
        model = DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=False  # True
        )
        model_without_ddp = model.module

    args.optimizer_betas = tuple(args.optimizer_betas)
    optimizer = build_optimizer(
        args=args, model_without_ddp=model_without_ddp, logger=logger
    )
    steps_per_epoch = math.ceil(len(data_loader_train) / max(1, args.accum_iter))
    lr_schedule = build_lr_scheduler(optimizer, args, steps_per_epoch, eta_min=1e-5)

    logger.info(f"Optimizer: {optimizer}")
    logger.info(f"Learning-Rate Schedule: {lr_schedule}")

    scaler_enabled = device.type == "cuda" and args.autocast_dtype == "fp16"
    loss_scaler = NativeScaler(device_type=device.type, enabled=scaler_enabled)

    load_model(
        args=args,
        model_without_ddp=model_without_ddp,
        optimizer=optimizer,
        loss_scaler=loss_scaler,
        lr_schedule=lr_schedule,
    )

    logger.info(f"Start from {args.start_epoch} to {args.epochs} epochs")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        if not args.eval_only:
            train_stats = train_one_epoch_latent(
                model=model,
                autoencoder=autoencoder,
                data_loader=data_loader_train,
                optimizer=optimizer,
                lr_schedule=lr_schedule,
                device=device,
                epoch=epoch,
                loss_scaler=loss_scaler,
                args=args,
                scale_factor=scale_factor,
                has_labels=has_labels,
                latents_preencoded=cached_latents,
            )
            log_stats = {
                **{f"train_{k}": v for k, v in train_stats.items()},
                "epoch": epoch,
            }
        else:
            log_stats = {"epoch": epoch}

        run_save = (
            (args.save_every > 0 and ((epoch + 1) % args.save_every == 0))
            or args.eval_only
            or args.test_run
        )
        run_eval = (
            (args.eval_frequency > 0 and (epoch + 1) % args.eval_frequency == 0)
            or args.eval_only
            or args.test_run
        )

        if args.output_dir and (run_save or run_eval):
            if not args.eval_only and run_save:
                save_model(
                    args=args,
                    model=model,
                    model_without_ddp=model_without_ddp,
                    optimizer=optimizer,
                    lr_schedule=lr_schedule,
                    loss_scaler=loss_scaler,
                    epoch=epoch,
                )

            if run_eval:
                if args.distributed:
                    data_loader_train.sampler.set_epoch(0)
                if distributed_mode.is_main_process():
                    fid_samples = args.fid_samples - (num_tasks - 1) * (
                        args.fid_samples // num_tasks
                    )
                else:
                    fid_samples = args.fid_samples // num_tasks
                wandb_logger = (
                    wandb
                    if args.use_wandb and distributed_mode.is_main_process()
                    else None
                )
                eval_stats = eval_model_latent(
                    model=model,
                    autoencoder=autoencoder,
                    data_loader=data_loader_eval,
                    device=device,
                    epoch=epoch,
                    fid_samples=fid_samples,
                    args=args,
                    scale_factor=scale_factor,
                    latent_channels=latent_channels,
                    latent_resolution=latent_resolution,
                    wandb_logger=wandb_logger,
                )
                log_stats.update({f"eval_{k}": v for k, v in eval_stats.items()})

        if args.use_wandb and distributed_mode.is_main_process():
            wandb.log(log_stats, step=epoch)

        if args.output_dir and distributed_mode.is_main_process():
            with open(
                os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8"
            ) as f:
                f.write(json.dumps(log_stats) + "\n")

        if args.test_run or args.eval_only:
            break

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    logger.info(f"Training time {total_time_str}")
    if args.use_wandb and distributed_mode.is_main_process():
        wandb.log({"training_time_sec": total_time})
        wandb.finish()


def _mp_worker(rank: int, world_size: int, args: argparse.Namespace, port: int):
    """Launch a DDP worker process without torchrun."""

    configure_single_node_ddp_env(rank=rank, world_size=world_size, port=port)
    main(args)


if __name__ == "__main__":
    args = parse_args_with_hydra(
        None,
        get_args_parser=get_args_parser,
        default_config_name="train_latent",
        default_job_name="train_latent",
    )
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    torchrun_managed = any(
        key in os.environ for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK")
    )
    if torchrun_managed:
        main(args)
    elif getattr(args, "nodes", 1) > 1:
        import torch.multiprocessing as mp

        port = int(os.environ.get("MASTER_PORT", 0)) or find_free_port()
        args.world_size = args.nodes
        args.dist_url = f"tcp://127.0.0.1:{port}"
        mp.spawn(_mp_worker, nprocs=args.nodes, args=(args.nodes, args, port))
    else:
        main(args)
