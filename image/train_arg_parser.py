# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import argparse
import json
import logging

from models.model_configs import MODEL_CONFIGS
from torchdiffeq._impl.odeint import SOLVERS

logger = logging.getLogger(__name__)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """Add training arguments shared by image-space and latent-space entrypoints."""

    parser.add_argument(
        "--batch_size",
        default=32,
        type=int,
        help="Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus",
    )
    parser.add_argument("--epochs", default=921, type=int)
    parser.add_argument(
        "--accum_iter",
        default=1,
        type=int,
        help="Accumulate gradient iterations (for increasing the effective batch size under memory constraints)",
    )

    # Optimizer parameters
    parser.add_argument(
        "--lr",
        type=float,
        default=0.0001,
        help="learning rate (absolute lr)",
    )
    parser.add_argument(
        "--backbone_lr_scale",
        type=float,
        default=1.0,
        help="Scale factor applied to the backbone/mean-head learning rate for aleatoric models (use <1.0 for gentle finetuning).",
    )
    parser.add_argument(
        "--optimizer_betas",
        nargs="+",
        type=float,
        default=[0.9, 0.95],
        help="learning rate (absolute lr)",
    )
    parser.add_argument(
        "--clip_grad_norm",
        default=None,
        type=float,
        help="If set, clip gradient norm to this value before the optimizer step.",
    )
    parser.add_argument(
        "--grad_warmup_steps",
        default=0,
        type=int,
        help=(
            "Linearly scale the loss (and hence gradients) for the first N optimizer "
            "steps. Set to 0 to disable gradient warm-up."
        ),
    )
    parser.add_argument(
        "--decay_lr",
        action="store_true",
        help="Adds a linear decay to the lr during training.",
    )
    parser.add_argument(
        "--skewed_timesteps",
        action="store_true",
        help="Use skewed timestep sampling proposed in the EDM paper: https://arxiv.org/abs/2206.00364.",
    )
    parser.add_argument(
        "--edm_schedule",
        action="store_true",
        help="Use the alternative time discretization during sampling proposed in the EDM paper: https://arxiv.org/abs/2206.00364.",
    )
    parser.add_argument(
        "--use_ema",
        action="store_true",
        help="When evaluating, use the model Exponential Moving Average weights.",
    )

    # Dataset parameters
    parser.add_argument(
        "--data_path",
        default="./data/image_generation",
        type=str,
        help="imagenet root folder with train, val and test subfolders",
    )

    parser.add_argument(
        "--output_dir",
        default="./output_dir",
        help="path where to save, empty for no saving",
    )
    parser.add_argument(
        "--ode_method",
        default="midpoint",
        choices=list(SOLVERS.keys()) + ["edm_heun"],
        help="ODE solver used to generate samples.",
    )
    parser.add_argument(
        "--ode_options",
        default='{"step_size": 0.01}',
        type=json.loads,
        help="ODE solver options. Eg. the midpoint solver requires step-size, dopri5 has no options to set.",
    )
    parser.add_argument(
        "--cfg_scale",
        default=0.2,
        type=float,
        help="Classifier-free guidance scale for generating samples.",
    )
    parser.add_argument(
        "--fid_samples",
        default=50000,
        type=int,
        help="number of synthetic samples for FID evaluations",
    )
    parser.add_argument(
        "--fid_samples_real",
        default=None,
        type=int,
        help="number of real images for FID evaluations (defaults to fid_samples when unset)",
    )
    parser.add_argument(
        "--device", default="cuda", help="device to use for training / testing"
    )
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--resume", default="", help="resume from checkpoint")

    parser.add_argument(
        "--start_epoch",
        default=0,
        type=int,
        metavar="N",
        help="start epoch (used when resumed from checkpoint)",
    )
    parser.add_argument(
        "--eval_only", action="store_true", help="No training, only run evaluation"
    )
    parser.add_argument(
        "--eval_frequency",
        default=50,
        type=int,
        help="Frequency (in number of epochs) for running FID evaluation. -1 to never run evaluation.",
    )
    parser.add_argument(
        "--compute_fid",
        action="store_true",
        help="Whether to compute FID in the evaluation loop. When disabled, the evaluation loop still runs and saves snapshots, but skips the FID computation.",
    )
    parser.add_argument(
        "--save_fid_samples",
        action="store_true",
        help="Save all samples generated for FID computation.",
    )
    parser.add_argument("--num_workers", default=10, type=int)
    parser.add_argument(
        "--pin_mem",
        action="store_true",
        help="Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.",
    )
    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")
    parser.set_defaults(pin_mem=True)
    # distributed training parameters
    parser.add_argument(
        "--world_size", default=1, type=int, help="number of distributed processes"
    )
    parser.add_argument(
        "--nodes",
        default=1,
        type=int,
        help="Number of GPUs to use on this host (spawns worker processes when >1).",
    )
    parser.add_argument("--local_rank", default=-1, type=int)
    parser.add_argument("--dist_on_itp", action="store_true")
    parser.add_argument(
        "--dist_url", default="env://", help="url used to set up distributed training"
    )
    parser.add_argument(
        "--test_run",
        action="store_true",
        help="Only run one batch of training and evaluation.",
    )
    parser.add_argument(
        "--flow_mode",
        default="vanilla",
        choices=["vanilla", "aleatoric"],
        help="Flow parameterization: vanilla velocity or aleatoric Gaussian outputs.",
    )
    parser.add_argument(
        "--loss_type",
        default="nll",
        choices=["nll", "beta_nll"],
        help="Formulation used for uncertainty-aware regression losses.",
    )
    parser.add_argument(
        "--beta_nll_beta",
        type=float,
        default=0.5,
        help="Beta parameter for the beta-NLL loss (0 reproduces standard NLL).",
    )
    parser.add_argument(
        "--hat_u_t_mode",
        default="stop_grad",
        choices=["stop_grad", "batch_expectation", "mixture"],
        help="Estimator used for \\hat{u}_t when the aleatoric loss includes the correction term.",
    )
    parser.add_argument(
        "--hat_warmup_steps",
        type=int,
        default=0,
        help="Number of optimizer steps to linearly warm up the \\hat{u}_t correction weight.",
    )
    parser.add_argument(
        "--include_hat_term",
        action="store_true",
        help="Include the \\hat{u}_t correction term in the aleatoric loss.",
    )
    parser.add_argument(
        "--min_log_sigma",
        type=float,
        default=-7.0,
        help="Lower clamp applied to the predicted log standard deviation.",
    )
    parser.add_argument(
        "--max_log_sigma",
        type=float,
        default=5.0,
        help="Upper clamp applied to the predicted log standard deviation.",
    )
    parser.add_argument(
        "--init_from_vanilla",
        type=str,
        default=None,
        help=(
            "Path to a vanilla flow-matching checkpoint used to seed the aleatoric mean head "
            "(enables variance-head finetuning)."
        ),
    )
    parser.add_argument(
        "--autocast_dtype",
        default="none",
        choices=["fp16", "bf16", "none"],
        help="Autocast dtype for training/evaluation ('none' disables autocast).",
    )
    # Weights & Biases logging
    parser.add_argument(
        "--use_wandb",
        action="store_true",
        help="Enable Weights & Biases logging for training metrics.",
    )
    parser.add_argument(
        "--wandb_project",
        default="uncertainty-flowmatching",
        help="Weights & Biases project name.",
    )
    parser.add_argument(
        "--wandb_entity",
        default=None,
        help="Weights & Biases entity (team or username).",
    )
    parser.add_argument(
        "--wandb_run_name",
        default=None,
        help="Optional run name to appear in the Weights & Biases UI.",
    )


def get_args_parser():
    parser = argparse.ArgumentParser("Image dataset training", add_help=False)
    add_common_args(parser)
    parser.add_argument(
        "--dataset",
        default=list(MODEL_CONFIGS.keys())[0],
        type=str,
        choices=list(MODEL_CONFIGS.keys()),
        help="Dataset to use.",
    )
    parser.add_argument(
        "--class_drop_prob",
        type=float,
        default=0.2,
        help="Probability to drop conditioning during training",
    )
    return parser
