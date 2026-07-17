# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
"""Shared helpers for image-space and latent-space training entrypoints."""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from models.ema import EMA
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LinearLR, SequentialLR
from training import distributed_mode

_logger = logging.getLogger(__name__)


def get_base_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying model (unwraps EMA wrappers)."""

    if isinstance(model, EMA):
        return model.model
    return model


def partition_aleatoric_parameters(
    base_model: torch.nn.Module,
) -> tuple[
    list[torch.nn.Parameter], list[torch.nn.Parameter], list[torch.nn.Parameter]
]:
    """Split parameters into mean/backbone, sigma-head, and remaining unique sets."""

    seen = set()

    def _collect(modules):
        params = []
        for module in modules:
            if module is None:
                continue
            for param in module.parameters():
                if param.requires_grad and id(param) not in seen:
                    seen.add(id(param))
                    params.append(param)
        return params

    mean_modules = [
        getattr(base_model, "backbone", None),
        getattr(base_model, "output_norm", None),
        getattr(base_model, "output_activation", None),
        getattr(base_model, "mean_head", None),
    ]
    mean_params = _collect(mean_modules)

    sigma_head = getattr(base_model, "log_sigma_head", None)
    sigma_params = _collect([sigma_head])

    remaining = [
        param
        for param in base_model.parameters()
        if param.requires_grad and id(param) not in seen
    ]

    return mean_params, sigma_params, remaining


def build_optimizer(
    args: argparse.Namespace,
    model_without_ddp: torch.nn.Module,
    *,
    logger: logging.Logger,
) -> torch.optim.Optimizer:
    """Create optimizer with optional LR scaling for aleatoric backbone/mean params."""

    base_model = get_base_model(model_without_ddp)
    is_aleatoric = getattr(args, "flow_mode", "vanilla") == "aleatoric"
    use_scaled_backbone = (
        is_aleatoric
        and getattr(base_model, "_use_separate_heads", False)
        and args.backbone_lr_scale != 1.0
    )

    if not use_scaled_backbone:
        return torch.optim.AdamW(
            model_without_ddp.parameters(), lr=args.lr, betas=args.optimizer_betas
        )

    mean_params, sigma_params, remaining = partition_aleatoric_parameters(base_model)

    param_groups = []
    if mean_params:
        param_groups.append(
            {"params": mean_params, "lr": args.lr * args.backbone_lr_scale}
        )
    if sigma_params:
        param_groups.append({"params": sigma_params, "lr": args.lr})
    if remaining:
        param_groups.append(
            {"params": remaining, "lr": args.lr * args.backbone_lr_scale}
        )

    logger.info(
        "Optimizer param groups: mean/backbone lr=%s, sigma lr=%s, groups=%d",
        args.lr * args.backbone_lr_scale,
        args.lr,
        len(param_groups),
    )
    return torch.optim.AdamW(param_groups, betas=args.optimizer_betas)


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    steps_per_epoch: int,
    *,
    eta_min: float = 1e-8,
):
    """Create a cosine LR schedule with optional linear warmup."""

    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = max(0, args.grad_warmup_steps)

    if args.decay_lr:
        main_schedule = CosineAnnealingLR(
            optimizer,
            T_max=max(1, total_steps - warmup_steps),
            eta_min=eta_min,
        )
    else:
        main_schedule = LambdaLR(optimizer, lr_lambda=lambda _: 1.0)

    if warmup_steps > 0:
        warmup = LinearLR(
            optimizer,
            start_factor=1e-8 / args.lr,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return SequentialLR(
            optimizer, schedulers=[warmup, main_schedule], milestones=[warmup_steps]
        )
    return main_schedule


def _hydrate_aleatoric_flags_from_checkpoint(args: argparse.Namespace) -> None:
    """Ensure aleatoric architecture flags match the checkpoint when resuming/evaluating."""

    resume = getattr(args, "resume", None)
    flow_mode = getattr(args, "flow_mode", "vanilla")
    if not resume or flow_mode != "aleatoric":
        return

    try:
        checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
    except Exception as exc:  # pragma: no cover - defensive logging only
        _logger.warning(
            "Unable to read checkpoint %s to infer aleatoric flags: %s", resume, exc
        )
        return

    ckpt_args = checkpoint.get("args")
    if ckpt_args is None:
        return

    if getattr(args, "init_from_vanilla", None):
        return

    if getattr(ckpt_args, "use_separate_sigma_head", False):
        args.use_separate_sigma_head = True


def save_args_and_set_seed(args: argparse.Namespace) -> torch.device:
    """Log args, save them to disk, set random seeds, configure cudnn, return device."""

    _logger.info("job dir: {}".format(os.path.dirname(os.path.realpath(__file__))))
    _logger.info("{}".format(args).replace(", ", ",\n"))
    if distributed_mode.is_main_process():
        args_filepath = Path(args.output_dir) / "args.json"
        _logger.info(f"Saving args to {args_filepath}")
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        with open(args_filepath, "w", encoding="utf-8") as f:
            json.dump(vars(args), f)

    device = torch.device(args.device)
    seed = args.seed + distributed_mode.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True
    return device


def find_free_port() -> int:
    """Return an available TCP port for single-node DDP launches."""

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def parse_args_with_hydra(
    argv: list[str] | None,
    *,
    get_args_parser: Callable[[], argparse.ArgumentParser],
    default_config_name: str,
    default_job_name: str,
) -> argparse.Namespace:
    """Compose Hydra config and merge it with argparse defaults and CLI overrides."""

    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument(
        "--use-hydra",
        action="store_true",
        help=(
            "Compose training config with Hydra before handing off to argparse. "
            "Overrides after this flag follow Hydra dotlist semantics."
        ),
    )
    bootstrap.add_argument(
        "--config-path",
        default="../configs",
        help="Directory (relative to this file) that holds Hydra config files.",
    )
    bootstrap.add_argument(
        "--config-name",
        default=default_config_name,
        help="Hydra config name (YAML file without extension).",
    )
    bootstrap.add_argument(
        "--job-name",
        default=default_job_name,
        help="Optional job name forwarded to Hydra's initialization.",
    )
    bootstrap_args, bootstrap_overrides = bootstrap.parse_known_args(argv)

    parser = get_args_parser()
    parser.add_argument("-h", "--help", action="help", default=argparse.SUPPRESS)
    if not bootstrap_args.use_hydra:
        return parser.parse_args(argv)

    try:
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
    except ImportError as exc:  # pragma: no cover - user environment guard
        raise ImportError(
            "Hydra is required when --use-hydra is set. Install hydra-core or drop the flag."
        ) from exc

    default_args = parser.parse_args([])
    cli_args, hydra_overrides = parser.parse_known_args(bootstrap_overrides)
    config_dir = (Path(__file__).parent / bootstrap_args.config_path).resolve()
    if not config_dir.exists():
        raise FileNotFoundError(
            f"Hydra config path '{config_dir}' does not exist; disable --use-hydra or fix --config-path."
        )

    with initialize_config_dir(
        version_base=None,
        config_dir=str(config_dir),
        job_name=bootstrap_args.job_name,
    ):
        hydra_cfg = compose(
            config_name=bootstrap_args.config_name, overrides=hydra_overrides
        )

    merged_cfg = OmegaConf.merge(OmegaConf.create(vars(default_args)), hydra_cfg)
    user_cli_overrides = {
        key: value
        for key, value in vars(cli_args).items()
        if getattr(default_args, key) != value
    }
    if user_cli_overrides:
        merged_cfg = OmegaConf.merge(merged_cfg, OmegaConf.create(user_cli_overrides))

    return argparse.Namespace(**OmegaConf.to_container(merged_cfg, resolve=True))


def configure_single_node_ddp_env(rank: int, world_size: int, port: int) -> None:
    """Populate process environment variables used by torch.distributed init."""

    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
