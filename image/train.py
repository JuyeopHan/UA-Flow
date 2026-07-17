# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# Copyright (c) Meta Platforms, Inc. and affiliates.

import argparse
import datetime
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import torch
import torchvision.datasets as datasets
import wandb
from models.model_configs import instantiate_model
from training import distributed_mode
from training.data_transform import get_train_transform
from training.eval_loop import eval_model
from training.grad_scaler import NativeScalerWithGradNormCount as NativeScaler
from training.load_and_save import load_model, save_model
from training.train_loop import train_one_epoch

from .train_arg_parser import get_args_parser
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

    # Defaults; may be overridden by checkpoint metadata for eval/resume.
    args.use_separate_sigma_head = False
    _hydrate_aleatoric_flags_from_checkpoint(args)

    init_from_vanilla = getattr(args, "init_from_vanilla", None)
    resume_requires_separate_sigma = bool(
        getattr(args, "use_separate_sigma_head", False)
    )
    args.use_separate_sigma_head = flow_mode == "aleatoric" and (
        resume_requires_separate_sigma or bool(init_from_vanilla)
    )

    if args.use_wandb and wandb is None:
        logger.warning("wandb is not installed; disabling --use_wandb.")
        args.use_wandb = False
    if args.use_wandb and distributed_mode.is_main_process():
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            config=vars(args),
        )

    device = save_args_and_set_seed(args)

    logger.info(f"Initializing Dataset: {args.dataset}")
    transform_train = get_train_transform()
    if args.dataset == "imagenet":
        dataset_train = datasets.ImageFolder(args.data_path, transform=transform_train)
    elif args.dataset == "cifar10":
        dataset_train = datasets.CIFAR10(
            root=args.data_path,
            train=True,
            download=True,
            transform=transform_train,
        )
    else:
        raise NotImplementedError(f"Unsupported dataset {args.dataset}")

    logger.info(dataset_train)

    logger.info("Intializing DataLoader")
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

    # define the model
    logger.info("Initializing Model")
    flow_kwargs = None
    if flow_mode == "aleatoric":
        flow_kwargs = {
            "min_log_sigma": args.min_log_sigma,
            "max_log_sigma": args.max_log_sigma,
            "init_from_vanilla": init_from_vanilla,
            "use_separate_sigma_head": args.use_separate_sigma_head,
        }

    model = instantiate_model(
        architechture=args.dataset,
        use_ema=args.use_ema,
        flow_mode=flow_mode,
        flow_kwargs=flow_kwargs,
    )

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
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True
        )
        model_without_ddp = model.module

    optimizer = build_optimizer(
        args=args, model_without_ddp=model_without_ddp, logger=logger
    )
    steps_per_epoch = math.ceil(len(data_loader_train) / max(1, args.accum_iter))
    lr_schedule = build_lr_scheduler(optimizer, args, steps_per_epoch)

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
            train_stats = train_one_epoch(
                model=model,
                data_loader=data_loader_train,
                optimizer=optimizer,
                lr_schedule=lr_schedule,
                device=device,
                epoch=epoch,
                loss_scaler=loss_scaler,
                args=args,
            )
            log_stats = {
                **{f"train_{k}": v for k, v in train_stats.items()},
                "epoch": epoch,
            }
        else:
            log_stats = {
                "epoch": epoch,
            }

        if args.output_dir and (
            (args.eval_frequency > 0 and (epoch + 1) % args.eval_frequency == 0)
            or args.eval_only
            or args.test_run
        ):
            if not args.eval_only:
                save_model(
                    args=args,
                    model=model,
                    model_without_ddp=model_without_ddp,
                    optimizer=optimizer,
                    lr_schedule=lr_schedule,
                    loss_scaler=loss_scaler,
                    epoch=epoch,
                )
            if args.distributed:
                data_loader_train.sampler.set_epoch(0)
            if distributed_mode.is_main_process():
                fid_samples = args.fid_samples - (num_tasks - 1) * (
                    args.fid_samples // num_tasks
                )
            else:
                fid_samples = args.fid_samples // num_tasks
            wandb_logger = (
                wandb if args.use_wandb and distributed_mode.is_main_process() else None
            )
            eval_stats = eval_model(
                model,
                data_loader_train,
                device,
                epoch=epoch,
                fid_samples=fid_samples,
                args=args,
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
        default_config_name="train",
        default_job_name="train",
    )
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if getattr(args, "nodes", 1) > 1:
        import torch.multiprocessing as mp

        port = int(os.environ.get("MASTER_PORT", 0)) or find_free_port()
        args.world_size = args.nodes
        args.dist_url = f"tcp://127.0.0.1:{port}"
        mp.spawn(_mp_worker, nprocs=args.nodes, args=(args.nodes, args, port))
    else:
        main(args)
