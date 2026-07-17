"""Percentile-filtered uncertainty evaluation with FID/precision/recall.

Generates samples using the UA-Flow uncertainty-aware ODE solver and reports
FID, precision, and recall after discarding the most uncertain samples.

Two uncertainty sources are supported and run in a single generation pass:

* **Aleatoric** (always): propagated state variance from the ODE solver.
* **CLIP** (optional, enabled by ``--clip-model``): endpoint CLIP feature
  variance estimated by sampling K states from the propagated Gaussian.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
from flow_matching.solver.uncertainty_solver import UncertaintyODESolver
from torch.utils.data import DataLoader, Dataset, Subset
from training import distributed_mode

from evaluation.cfg_helpers import build_cfg_model
from evaluation.clip_helpers import _encode_clip_features, _get_clip_model

from evaluation.common import (
    BASE_IMAGE_TRANSFORM,
    build_dataset,
    decode_and_map_to_unit_interval,
    fid_stats_from_features,
    gather_distributed_tensors,
    infer_num_classes,
    init_eval_run,
    is_conditional_model,
    is_latent_imagenet_dataset,
    json_safe,
    load_generated_cache,
    load_model as load_flow_model,
    load_tensor,
    load_uncertainties,
    local_sample_count,
    map_to_unit_interval,
    normalize_covariance_mode,
    parse_args_with_hydra,
    prepare_autoencoder,
    prepare_dataset,
    resolve_cache_file,
    sample_indices,
    to_inception_uint8,
)

from evaluation.metric import knn_precision_recall_features
from evaluation.metric.fid_statistics import calc_fid, PrecomputedFIDStatistics
from evaluation.metric.inception import get_inception_model
from evaluation.runtime_helpers import build_time_grid_with_lfm

LOGGER = logging.getLogger(__name__)
_TOP_PERCENT_REDUCTION_PATTERN = re.compile(
    r"^top(?P<percent>\d+(?:\.\d+)?)(?P<suffix>_sum)?$"
)
MAIN_METHOD_NAME = "flow_matching"


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class GroupMetrics:
    fid: float
    precision: float
    recall: float


@dataclass
class PercentileResult:
    percent_removed: float
    kept: int
    removed: int
    metrics: GroupMetrics


# ---------------------------------------------------------------------------
# CLIP variance helpers
# ---------------------------------------------------------------------------


def _estimate_clip_feature_uncertainty(
    *,
    mean_state: torch.Tensor,
    state_variance: torch.Tensor,
    decode_fn: Optional[Callable[[torch.Tensor], torch.Tensor]],
    clip_model: torch.nn.Module,
    clip_resolution: int,
    clip_mean: Tuple[float, ...],
    clip_std: Tuple[float, ...],
    batch_size: int,
    num_samples: int,
    semantic_sigma_squared: float,
) -> torch.Tensor:
    if num_samples <= 0:
        raise ValueError("num_clip_samples must be positive.")
    std = torch.sqrt(torch.clamp(state_variance, min=0.0))
    feature_list: List[torch.Tensor] = []
    for _ in range(num_samples):
        sampled = mean_state + torch.randn_like(std) * std
        decoded = decode_and_map_to_unit_interval(sampled, decode_fn)
        feature_list.append(
            _encode_clip_features(
                decoded,
                model=clip_model,
                input_resolution=clip_resolution,
                mean=clip_mean,
                std=clip_std,
                batch_size=batch_size,
            )
        )
    stack = torch.stack(feature_list, dim=1)
    mean = stack.mean(dim=1)
    cov = torch.clamp((stack**2).mean(dim=1) - mean**2, min=0.0) + semantic_sigma_squared
    log_det = torch.log(cov).sum(dim=1)
    d = cov.shape[1]
    return 0.5 * (log_det + d * (math.log(2.0 * math.pi) + 1.0))


def _expected_clip_cache_metadata(args: argparse.Namespace) -> dict:
    return {
        "cache_format": "clip_feature_semantic_entropy_v1",
        "num_generated": int(args.num_generated),
        "num_clip_samples": int(args.num_clip_samples),
        "clip_model": str(args.clip_model),
        "semantic_sigma_squared": float(args.semantic_sigma_squared),
    }


def _load_clip_variance_cache(path: Path) -> Tuple[torch.Tensor, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if torch.is_tensor(payload):
        return payload, {}
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported CLIP variance cache format at {path}.")
    scores = payload.get("variance")
    if not torch.is_tensor(scores):
        raise ValueError(f"CLIP variance cache at {path} is missing 'variance'.")
    meta = payload.get("metadata") or {}
    return scores, meta


def _validate_clip_cache_metadata(
    *, path: Path, metadata: dict, args: argparse.Namespace
) -> None:
    expected = _expected_clip_cache_metadata(args)
    for key, expected_value in expected.items():
        if key not in metadata:
            raise ValueError(
                f"Cached CLIP variance metadata at {path} is missing '{key}'. "
                "Use --force-recompute to refresh the cache."
            )
        if metadata[key] != expected_value:
            raise ValueError(
                f"Cached CLIP variance metadata mismatch for '{key}' at {path}: "
                f"cached={metadata[key]!r}, expected={expected_value!r}. "
                "Use --force-recompute to refresh the cache."
            )


def _save_clip_variance_cache(
    path: Path, *, variance: torch.Tensor, args: argparse.Namespace
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"variance": variance, "metadata": _expected_clip_cache_metadata(args)},
        path,
    )


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


def _build_label_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


def _label_sampler_from_loader(
    label_loader: DataLoader, *, device: torch.device
) -> Callable[[int], Optional[torch.Tensor]]:
    label_iter = iter(label_loader)

    def _sample(count: int) -> Optional[torch.Tensor]:
        nonlocal label_iter
        if count <= 0:
            return torch.empty((0,), device=device, dtype=torch.long)
        labels: List[torch.Tensor] = []
        remaining = count
        while remaining > 0:
            try:
                _, batch_labels = next(label_iter)
            except StopIteration:
                label_iter = iter(label_loader)
                _, batch_labels = next(label_iter)
            if batch_labels.numel() == 0:
                return None
            labels.append(batch_labels)
            remaining -= batch_labels.shape[0]
        return torch.cat(labels, dim=0)[:count].to(device, non_blocking=True)

    return _sample


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def _get_args_parser(require_defaults: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate flow-matching samples, cache uncertainty/feature tensors, "
            "and report FID/precision/recall after removing increasingly uncertain samples."
        ),
        add_help=False,
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=require_defaults, help="Model checkpoint."
    )
    parser.add_argument(
        "--dataset",
        choices=("cifar10", "imagenet", "imagenet_128", "imagenet_256"),
        required=require_defaults,
        help="Dataset name (matches checkpoint training setup).",
    )
    parser.add_argument(
        "--data-path",
        default="./data/image_generation",
        type=Path,
        required=require_defaults,
        help="Path to the dataset root (ImageNet root or CIFAR root).",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow torchvision to download CIFAR data if not present.",
    )
    parser.add_argument(
        "--reference-features",
        type=Path,
        required=require_defaults,
        help="Cache for Inception features computed from the reference dataset.",
    )
    parser.add_argument(
        "--generated-features",
        type=Path,
        required=require_defaults,
        help="Cache storing Inception features extracted from generated samples.",
    )
    parser.add_argument(
        "--uncertainty-cache",
        type=Path,
        required=require_defaults,
        help="Torch file storing per-sample aleatoric tensors.",
    )
    parser.add_argument(
        "--num-reference",
        type=int,
        required=require_defaults,
        help="N (reference subset size).",
    )
    parser.add_argument(
        "--num-generated",
        type=int,
        required=require_defaults,
        help="Number of samples generated for percentile filtering.",
    )
    parser.add_argument(
        "--uncertainty-score-reduction",
        type=_validate_uncertainty_score_reduction,
        default="sum",
        help=(
            "Aggregate per-pixel uncertainties into a scalar per sample. "
            "'sum' matches the default behavior, 'max' uses the maximum value, "
            "'squared_sum' accumulates squared magnitudes, 'topX' takes the "
            "(100-X)th percentile of values, 'topX_sum' sums the top X%% "
            "(for example: top10, top10_sum, top25_sum), and 'topx'/'topx_sum' "
            "use --uncertainty-score-top-percent."
        ),
    )
    parser.add_argument(
        "--uncertainty-score-top-percent",
        type=float,
        default=10.0,
        help=(
            "Top-percent X used by uncertainty reductions 'topx' and 'topx_sum'. "
            "Ignored by reductions that already encode X explicitly."
        ),
    )
    parser.add_argument(
        "--filter-percents",
        type=float,
        nargs="+",
        default=(0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0),
        help=(
            "Percentages of highest-uncertainty samples to discard before computing metrics "
            "(e.g., '0 5 10'). Values correspond to percent removed."
        ),
    )
    parser.add_argument(
        "--feature-batch-size",
        type=int,
        default=64,
        help="Batch size for feature extraction.",
    )
    parser.add_argument(
        "--generation-batch-size",
        type=int,
        default=64,
        help="Samples generated per batch.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Dataloader workers for feature extraction.",
    )
    parser.add_argument(
        "--ode-method", type=str, default="heun2", help="Torchdiffeq solver method."
    )
    parser.add_argument(
        "--ode-nfe",
        type=int,
        default=50,
        help="Number of function evaluations in EDM grid.",
    )
    parser.add_argument(
        "--edm-schedule",
        action="store_true",
        help="Use EDM time discretization instead of linear.",
    )
    parser.add_argument(
        "--use-lfm-sampler",
        action="store_true",
        help="Sample with a reverse-time grid (t=1->0) to mirror LFM checkpoints.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-5,
        help="Absolute tolerance for adaptive solvers.",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-5,
        help="Relative tolerance for adaptive solvers.",
    )
    parser.add_argument(
        "--step-size",
        type=float,
        default=None,
        help="Fixed step size for explicit solvers.",
    )
    parser.add_argument(
        "--variance-propagation",
        choices=("euler", "heun2"),
        default="euler",
        help="Variance propagation rule used by uncertainty-aware sampling.",
    )
    parser.add_argument(
        "--use-autoencoder",
        action="store_true",
        help="Decode latent samples with a pretrained autoencoder.",
    )
    parser.add_argument(
        "--pretrained-autoencoder-ckpt",
        type=str,
        default=None,
        help="Autoencoder checkpoint or repo ID for latent decoding.",
    )
    parser.add_argument(
        "--latent-scale-factor",
        type=float,
        default=None,
        help="Scaling applied to latents before decoding.",
    )
    parser.add_argument(
        "--latent-channels",
        type=int,
        default=None,
        help="Latent channel count.",
    )
    parser.add_argument(
        "--latent-resolution",
        type=int,
        default=None,
        help="Latent spatial resolution.",
    )
    parser.add_argument(
        "--vae-downsample-factor",
        type=int,
        default=None,
        help="VAE downsample factor (used to infer latent resolution).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Image size (used to infer latent resolution).",
    )
    parser.add_argument(
        "--autocast-dtype",
        type=str,
        default=None,
        help="Autocast dtype for model/autoencoder inference (fp16/bf16/float32).",
    )
    parser.add_argument(
        "--covariance-mode",
        choices=("zero", "random_probes", "monte_carlo"),
        default="zero",
        help=(
            "Covariance estimator for propagated uncertainties. "
            "'zero' ignores the correction term; 'random_probes' "
            "approximates diag(J)*Var[x_t] with stochastic probes, while "
            "'monte_carlo' samples from Var[x_t] to approximate the covariance."
        ),
    )
    parser.add_argument(
        "--covariance-probe-samples",
        type=int,
        default=1,
        help=(
            "Number of Rademacher probes when --covariance-mode=random_probes. "
            "Ignored for --covariance-mode=zero."
        ),
    )
    parser.add_argument(
        "--covariance-monte-carlo-samples",
        type=int,
        default=10,
        help="Number of draws when --covariance-mode=monte_carlo. Ignored otherwise.",
    )
    parser.add_argument(
        "--velocity-variance-monte-carlo-samples",
        type=int,
        default=10,
        help=(
            "Number of Monte Carlo draws for velocity variance when "
            "--velocity-variance-mode=total."
        ),
    )
    parser.add_argument(
        "--velocity-variance-mode",
        choices=("single", "total"),
        default="single",
        help=(
            "Velocity variance source for propagation. "
            "'single' uses only exp(2 log_sigma) (aleatoric); "
            "'total' adds Monte Carlo variance of the velocity field."
        ),
    )
    parser.add_argument(
        "--uncertainty-update-interval",
        type=int,
        default=1,
        help=(
            "Update propagated aleatoric fields every N solver steps. "
            "Higher values reuse the previous variance estimate between updates."
        ),
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Computation device for generation and feature extraction.",
    )
    parser.add_argument(
        "--dist-url",
        default="env://",
        help="URL for distributed initialization (matches torchrun defaults).",
    )
    parser.add_argument(
        "--world-size",
        type=int,
        default=1,
        help="Total number of distributed processes (set automatically by torchrun).",
    )
    parser.add_argument(
        "--local-rank",
        type=int,
        default=-1,
        help="Local process rank (set automatically when using torchrun).",
    )
    parser.add_argument("--dist-on-itp", action="store_true")
    parser.add_argument("--seed", type=int, default=0, help="Global RNG seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=require_defaults,
        help="Directory for plots, logs, and JSON outputs.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Optional directory for evaluation.log. Defaults to output_dir.",
    )
    parser.add_argument("--knn-k", type=int, default=3)
    parser.add_argument("--pr-row-batch", type=int, default=10000)
    parser.add_argument("--pr-col-batch", type=int, default=50000)
    parser.add_argument("--pr-num-gpus", type=int, default=1)
    parser.add_argument(
        "--force-recompute",
        action="store_true",
        help="Recompute every cache even if it exists.",
    )
    parser.add_argument(
        "--note",
        type=str,
        default="",
        help="Optional note stored inside metrics.json for auditing.",
    )
    # CLIP endpoint variance (optional — skipped when --clip-model is not set)
    parser.add_argument(
        "--clip-model",
        type=str,
        default=None,
        help=(
            "OpenAI CLIP backbone for endpoint CLIP feature variance "
            "(e.g. ViT-B/32). If not set, CLIP evaluation is skipped."
        ),
    )
    parser.add_argument(
        "--clip-variance-cache",
        type=Path,
        default=None,
        help="Torch file storing per-sample CLIP feature uncertainty values.",
    )
    parser.add_argument(
        "--num-clip-samples",
        type=int,
        default=6,
        help="K endpoint states sampled per latent for CLIP feature variance.",
    )
    parser.add_argument(
        "--clip-cache-dir",
        type=Path,
        default=None,
        help="Optional cache/download directory for CLIP model weights.",
    )
    parser.add_argument(
        "--clip-batch-size",
        type=int,
        default=16,
        help="Batch size for CLIP image encoding.",
    )
    parser.add_argument(
        "--semantic-sigma-squared",
        type=float,
        default=1.0e-3,
        help="Diagonal jitter added before converting CLIP feature variance to entropy.",
    )
    return parser


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------


def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "evaluation.log"
    handlers = [logging.StreamHandler()]
    if (
        not distributed_mode.is_dist_avail_and_initialized()
        or distributed_mode.is_main_process()
    ):
        handlers.append(logging.FileHandler(log_path, mode="w"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
        force=True,
    )
    if (
        not distributed_mode.is_dist_avail_and_initialized()
        or distributed_mode.is_main_process()
    ):
        LOGGER.info("Logging to %s", log_path)


# ---------------------------------------------------------------------------
# Reference feature extraction
# ---------------------------------------------------------------------------


def _extract_dataset_features(
    dataset: Dataset,
    indices: Sequence[int],
    model: torch.nn.Module,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    *,
    map_to_unit: bool,
) -> torch.Tensor:
    """Run the metric Inception model on a deterministic subset of a dataset."""
    from torch.utils.data import Subset

    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    features: List[torch.Tensor] = []
    with torch.no_grad():
        for batch in loader:
            images = batch[0] if isinstance(batch, (tuple, list)) else batch
            images = images.to(device=device, non_blocking=True)
            if map_to_unit:
                images = map_to_unit_interval(images)
            outputs = model(to_inception_uint8(images))
            features.append(outputs["2048"].detach().cpu())
    return torch.cat(features, dim=0)


def _ensure_reference_features(
    cache_path: Path,
    dataset: Dataset,
    num_samples: int,
    batch_size: int,
    num_workers: int,
    seed: int,
    device: torch.device,
    force_recompute: bool,
    inception_model: torch.nn.Module,
    *,
    map_to_unit: bool,
) -> torch.Tensor:
    cache_exists = cache_path.exists() and not force_recompute
    if cache_exists:
        tensor = load_tensor(cache_path)
        if tensor.shape[0] < num_samples:
            raise ValueError(
                f"Cached tensor at {cache_path} has {tensor.shape[0]} samples, "
                f"expected at least {num_samples}."
            )
        if tensor.shape[0] > num_samples:
            LOGGER.warning(
                "Cached tensor %s has %s samples; truncating to %s.",
                cache_path, tensor.shape[0], num_samples,
            )
            tensor = tensor[:num_samples]
        return tensor

    if len(dataset) < num_samples:
        raise ValueError(
            f"Dataset only has {len(dataset)} elements but --num-reference={num_samples}."
        )
    indices = sample_indices(len(dataset), num_samples, seed)
    tensor = _extract_dataset_features(
        dataset, indices, inception_model, batch_size, num_workers, device,
        map_to_unit=map_to_unit,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"features": tensor, "indices": indices}, cache_path)
    LOGGER.info("Saved reference features to %s", cache_path)
    return tensor


# ---------------------------------------------------------------------------
# Sample generation (single pass — aleatoric + optional CLIP)
# ---------------------------------------------------------------------------


def _generate_samples_and_uncertainty(
    args: argparse.Namespace,
    *,
    device: torch.device,
    model: torch.nn.Module,
    flow_mode: str,
    total_samples: int,
    sample_shape: torch.Size,
    inception_model: torch.nn.Module,
    decode_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    label_sampler: Optional[Callable[[int], Optional[torch.Tensor]]] = None,
    rank: Optional[int] = None,
    clip_model: Optional[torch.nn.Module] = None,
    clip_resolution: Optional[int] = None,
    clip_mean: Optional[Tuple[float, ...]] = None,
    clip_std: Optional[Tuple[float, ...]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Roll out the flow once, collecting Inception features, aleatoric uncertainty,
    and (optionally) CLIP endpoint variance.

    Returns ``(features, aleatoric, clip_variance)`` where ``clip_variance`` is
    ``None`` when ``clip_model`` is not provided.
    """
    if flow_mode != "aleatoric":
        raise ValueError(
            "Uncertainty solver requires an aleatoric model with log_sigma outputs."
        )
    use_clip = clip_model is not None
    cfg_model = build_cfg_model(
        model,
        cfg_scale=0.0,
        cfg_mode="fixed",
        autocast_dtype=args.autocast_dtype or "fp16",
    )
    solver = UncertaintyODESolver(
        velocity_model=cfg_model, autocast_dtype=args.autocast_dtype
    )
    time_grid = build_time_grid_with_lfm(
        ode_nfe=args.ode_nfe,
        edm_schedule=args.edm_schedule,
        device=device,
        use_lfm_sampler=bool(args.use_lfm_sampler),
    )
    covariance_mode = normalize_covariance_mode(args.covariance_mode)
    conditional = infer_num_classes(model) is not None

    features: List[torch.Tensor] = []
    aleatoric_list: List[torch.Tensor] = []
    clip_variance_list: List[torch.Tensor] = []
    generated = 0

    while generated < total_samples:
        batch = min(args.generation_batch_size, total_samples - generated)
        noise = torch.randn((batch, *sample_shape), device=device)
        conditioning: dict = {}
        if conditional:
            if label_sampler is None:
                raise ValueError("label_sampler is required for conditional flow sampling.")
            labels = label_sampler(batch)
            if labels is None:
                raise ValueError("Label sampler returned no labels.")
            conditioning = {"label": labels}

        trajectory = solver.sample_with_uncertainty(
            x_init=noise,
            method=args.ode_method,
            time_grid=time_grid,
            step_size=args.step_size,
            atol=args.atol,
            rtol=args.rtol,
            return_intermediates=False,
            enable_grad=False,
            store_uncertainty_trajectory=use_clip,
            covariance_mode=covariance_mode,
            covariance_probe_samples=args.covariance_probe_samples,
            covariance_monte_carlo_samples=args.covariance_monte_carlo_samples,
            velocity_variance_mode=args.velocity_variance_mode,
            velocity_variance_monte_carlo_samples=args.velocity_variance_monte_carlo_samples,
            variance_propagation=args.variance_propagation,
            uncertainty_update_interval=args.uncertainty_update_interval,
            extra=conditioning,
        )
        raw = trajectory.states.to(torch.float32)
        state_variance = trajectory.uncertainty.state_uncertainty[-1]
        aleatoric_list.append(state_variance.detach().cpu())

        scaled = decode_and_map_to_unit_interval(raw, decode_fn)
        with torch.no_grad():
            outputs = inception_model(to_inception_uint8(scaled))
        features.append(outputs["2048"].detach().cpu())

        if use_clip:
            clip_var = _estimate_clip_feature_uncertainty(
                mean_state=raw,
                state_variance=state_variance.to(torch.float32),
                decode_fn=decode_fn,
                clip_model=clip_model,
                clip_resolution=clip_resolution,
                clip_mean=clip_mean,
                clip_std=clip_std,
                batch_size=args.clip_batch_size,
                num_samples=args.num_clip_samples,
                semantic_sigma_squared=args.semantic_sigma_squared,
            )
            clip_variance_list.append(clip_var.detach().cpu())

        generated += batch
        prefix = f"[Rank {rank}] " if rank is not None else ""
        LOGGER.info("%sGenerated %d/%d samples", prefix, generated, total_samples)

    clip_variance = torch.cat(clip_variance_list, dim=0) if use_clip else None
    return (
        torch.cat(features, dim=0),
        torch.cat(aleatoric_list, dim=0),
        clip_variance,
    )


# ---------------------------------------------------------------------------
# Load or generate (with caching)
# ---------------------------------------------------------------------------


def _load_or_generate_flow_matching_outputs(
    args: argparse.Namespace,
    *,
    device: torch.device,
    sample_shape: torch.Size,
    inception_model: torch.nn.Module,
    total_samples: int,
    is_distributed: bool,
    is_main_process: bool,
    rank: Optional[int],
    clip_model: Optional[torch.nn.Module] = None,
    clip_resolution: Optional[int] = None,
    clip_mean: Optional[Tuple[float, ...]] = None,
    clip_std: Optional[Tuple[float, ...]] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Return ``(features, aleatoric, clip_variance)``; ``clip_variance`` is ``None``
    when CLIP is not configured.  Non-main processes in distributed mode return
    ``(None, None, None)``."""
    use_clip = clip_model is not None
    clip_cache_exists = (
        use_clip
        and args.clip_variance_cache is not None
        and args.clip_variance_cache.exists()
    )
    regenerate = (
        args.force_recompute
        or not args.generated_features.exists()
        or not args.uncertainty_cache.exists()
        or (use_clip and not clip_cache_exists)
    )
    if is_distributed:
        regen_tensor = torch.tensor(int(regenerate) if is_main_process else 0, device=device)
        dist.broadcast(regen_tensor, src=0)
        regenerate = bool(regen_tensor.item())

    if regenerate:
        if not is_distributed or is_main_process:
            LOGGER.info(
                "Generating %d samples from checkpoint %s",
                total_samples, args.checkpoint,
            )
        model, ckpt_args, _, flow_mode = load_flow_model(
            checkpoint_path=str(args.checkpoint),
            device=device,
            dataset_name=args.dataset,
            override_flow_mode="aleatoric",
        )
        use_autoencoder, decode_fn, latent_shape = prepare_autoencoder(
            args=args, ckpt_args=ckpt_args, device=device
        )
        if use_autoencoder:
            if latent_shape is None:
                raise ValueError("latent_shape must be set when using autoencoder decoding.")
            sample_shape = torch.Size(latent_shape)
        else:
            decode_fn = None

        label_sampler = None
        if is_conditional_model(model):
            label_loader = prepare_dataset(
                dataset_name=args.dataset,
                data_path=str(args.data_path),
                allow_download=args.allow_download,
                batch_size=args.generation_batch_size,
                num_workers=args.num_workers,
                shuffle=True,
                drop_last=False,
                image_size=getattr(args, "image_size", None),
            )
            label_sampler = _label_sampler_from_loader(label_loader, device=device)

        local_total = local_sample_count(total_samples) if is_distributed else total_samples
        if local_total > 0:
            local_features, local_aleatoric, local_clip = _generate_samples_and_uncertainty(
                args,
                device=device,
                model=model,
                flow_mode=flow_mode,
                total_samples=local_total,
                sample_shape=sample_shape,
                inception_model=inception_model,
                decode_fn=decode_fn,
                label_sampler=label_sampler,
                rank=rank if is_distributed else None,
                clip_model=clip_model,
                clip_resolution=clip_resolution,
                clip_mean=clip_mean,
                clip_std=clip_std,
            )
        else:
            local_features = local_aleatoric = local_clip = None

        if use_clip:
            generated_features, aleatoric_tensor, clip_variance = gather_distributed_tensors(
                local_features, local_aleatoric, local_clip
            )
        else:
            generated_features, aleatoric_tensor = gather_distributed_tensors(
                local_features, local_aleatoric
            )
            clip_variance = None

        if is_distributed and not is_main_process:
            return None, None, None

        args.generated_features.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"features": generated_features}, args.generated_features)
        args.uncertainty_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(aleatoric_tensor, args.uncertainty_cache)
        if use_clip and clip_variance is not None and args.clip_variance_cache is not None:
            _save_clip_variance_cache(args.clip_variance_cache, variance=clip_variance, args=args)
        return generated_features, aleatoric_tensor, clip_variance

    if is_distributed and not is_main_process:
        return None, None, None

    LOGGER.info("Loading cached generated features and uncertainties.")
    generated_features, _ = load_generated_cache(args.generated_features)
    aleatoric_tensor = load_uncertainties(args.uncertainty_cache)
    for tensor, name in ((generated_features, "features"), (aleatoric_tensor, "aleatoric")):
        if tensor.shape[0] > total_samples:
            LOGGER.warning("Cached %s has %d samples; truncating to %d.", name, tensor.shape[0], total_samples)
    generated_features = generated_features[:total_samples]
    aleatoric_tensor = aleatoric_tensor[:total_samples]

    clip_variance = None
    if use_clip and args.clip_variance_cache is not None and args.clip_variance_cache.exists():
        LOGGER.info("Loading cached CLIP variance scores.")
        clip_variance, metadata = _load_clip_variance_cache(args.clip_variance_cache)
        _validate_clip_cache_metadata(path=args.clip_variance_cache, metadata=metadata, args=args)
        clip_variance = clip_variance[:total_samples]

    return generated_features, aleatoric_tensor, clip_variance


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


def _evaluate_group(
    ref_features: np.ndarray,
    ref_stats: PrecomputedFIDStatistics,
    group_features: torch.Tensor,
    args: argparse.Namespace,
) -> GroupMetrics:
    group_stats = fid_stats_from_features(group_features)
    fid = calc_fid(ref_stats, group_stats)
    state = knn_precision_recall_features(
        ref_features,
        group_features.cpu().numpy(),
        nhood_sizes=[args.knn_k],
        row_batch_size=args.pr_row_batch,
        col_batch_size=args.pr_col_batch,
        num_gpus=args.pr_num_gpus,
        realism=False,
    )
    return GroupMetrics(
        fid=fid,
        precision=float(state["precision"][0]),
        recall=float(state["recall"][0]),
    )


def _validate_generated_cache(
    *,
    method: str,
    generated_features: torch.Tensor,
    uncertainty_tensor: torch.Tensor,
    total_generated: int,
) -> None:
    if uncertainty_tensor.shape[0] != total_generated:
        raise ValueError(
            f"Uncertainty cache size does not match requested generated sample count for {method}."
        )
    if generated_features.shape[0] != total_generated:
        raise ValueError(
            f"Generated features cache size does not match requested sample count for {method}."
        )


def _compute_percentile_results(
    *,
    uncertainty_tensor: torch.Tensor,
    generated_features: torch.Tensor,
    ref_np: np.ndarray,
    ref_stats: PrecomputedFIDStatistics,
    args: argparse.Namespace,
    label: str = MAIN_METHOD_NAME,
) -> List[PercentileResult]:
    if uncertainty_tensor.dim() <= 1:
        flat = uncertainty_tensor.view(-1, 1)
    else:
        flat = uncertainty_tensor.view(uncertainty_tensor.shape[0], -1)
    effective_reduction = _resolve_uncertainty_score_reduction(
        args.uncertainty_score_reduction,
        top_percent=args.uncertainty_score_top_percent,
    )
    aleatoric_scores = _reduce_uncertainty_scores(flat, reduction=effective_reduction).double()
    sorted_indices = torch.argsort(aleatoric_scores, descending=True)
    percentile_results: List[PercentileResult] = []
    total_available = sorted_indices.numel()
    for percent in args.filter_percents:
        remove_count = min(int(math.floor(total_available * (percent / 100.0))), total_available - 1)
        remaining_indices = sorted_indices[remove_count:]
        remaining = remaining_indices.numel()
        if remaining > args.num_reference:
            generator = torch.Generator().manual_seed(args.seed + int(round(percent * 1000.0)))
            sample_perm = torch.randperm(remaining, generator=generator)
            keep_indices = remaining_indices[sample_perm[: args.num_reference]]
            kept = keep_indices.numel()
        else:
            keep_indices = remaining_indices
            kept = remaining
        if kept == 0:
            LOGGER.warning("Skipping %.1f%% removal because it leaves zero samples.", percent)
            continue
        subset_metrics = _evaluate_group(ref_np, ref_stats, generated_features[keep_indices], args)
        percentile_results.append(
            PercentileResult(percent_removed=percent, kept=kept, removed=remove_count, metrics=subset_metrics)
        )
        LOGGER.info(
            "[%s] Removed %.1f%% (%d samples) -> kept %d | FID %.3f | Precision %.4f | Recall %.4f",
            label, percent, remove_count, kept,
            subset_metrics.fid, subset_metrics.precision, subset_metrics.recall,
        )
    return percentile_results


def _compute_flow_matching_percentiles(
    *,
    generated_features: torch.Tensor,
    aleatoric_tensor: torch.Tensor,
    ref_features: torch.Tensor,
    total_generated: int,
    args: argparse.Namespace,
    label: str = MAIN_METHOD_NAME,
) -> List[PercentileResult]:
    _validate_generated_cache(
        method=label,
        generated_features=generated_features,
        uncertainty_tensor=aleatoric_tensor,
        total_generated=total_generated,
    )
    ref_np = ref_features.cpu().numpy()
    ref_stats = fid_stats_from_features(ref_features)
    results = _compute_percentile_results(
        uncertainty_tensor=aleatoric_tensor,
        generated_features=generated_features,
        ref_np=ref_np,
        ref_stats=ref_stats,
        args=args,
        label=label,
    )
    if not results:
        raise RuntimeError("No percentile results computed; adjust --filter-percents.")
    return results


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def _plot_metrics(
    results: Sequence[PercentileResult] | Mapping[str, Sequence[PercentileResult]],
    output_path: Path,
) -> None:
    if isinstance(results, Mapping):
        results_by_method = results
        show_legend = len(results_by_method) > 1
    else:
        results_by_method = {MAIN_METHOD_NAME: results}
        show_legend = False
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    for method, method_results in results_by_method.items():
        percents = [r.percent_removed for r in method_results]
        fids = [r.metrics.fid for r in method_results]
        precs = [r.metrics.precision for r in method_results]
        recs = [r.metrics.recall for r in method_results]
        axes[0].plot(percents, fids, marker="o", label=method)
        axes[1].plot(percents, precs, marker="o", label=method)
        axes[2].plot(percents, recs, marker="o", label=method)
    axes[0].set_ylabel("FID")
    axes[0].grid(True, linewidth=0.3)
    axes[1].set_ylabel("Precision")
    axes[1].grid(True, linewidth=0.3)
    axes[2].set_ylabel("Recall")
    axes[2].set_xlabel("Percent of most uncertain samples removed")
    axes[2].grid(True, linewidth=0.3)
    if show_legend:
        for ax in axes:
            ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    LOGGER.info("Saved metric curves to %s", output_path)


def _write_summary(
    output_dir: Path,
    args: argparse.Namespace,
    results: Sequence[PercentileResult],
    *,
    filename: str = "metrics.json",
) -> None:
    summary: Dict[str, object] = {
        "args": {key: json_safe(value) for key, value in vars(args).items()},
        "note": args.note.strip() if args.note else "",
        "percentile_results": [
            {
                "percent_removed": r.percent_removed,
                "removed": r.removed,
                "kept": r.kept,
                "metrics": r.metrics.__dict__,
            }
            for r in results
        ],
    }
    path = output_dir / filename
    with path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    LOGGER.info("Saved summary to %s", path)


# ---------------------------------------------------------------------------
# Uncertainty score reduction utilities
# ---------------------------------------------------------------------------


def _unique_preserve_order(items: Iterable[float]) -> List[float]:
    seen: set = set()
    ordered: List[float] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _parse_top_percent_reduction(reduction: str) -> tuple[float, bool]:
    match = _TOP_PERCENT_REDUCTION_PATTERN.fullmatch(reduction)
    if match is None:
        raise ValueError(f"Unsupported uncertainty score reduction '{reduction}'.")
    top_percent = float(match.group("percent"))
    if top_percent <= 0.0 or top_percent > 100.0:
        raise ValueError("top-percent uncertainty reductions must satisfy 0 < X <= 100.")
    return top_percent, match.group("suffix") == "_sum"


def _reduction_uses_top_percent_argument(reduction: str) -> bool:
    return reduction in {"topx", "topx_sum"}


def _resolve_uncertainty_score_reduction(reduction: str, *, top_percent: float) -> str:
    if not _reduction_uses_top_percent_argument(reduction):
        return reduction
    if top_percent <= 0.0 or top_percent > 100.0:
        raise ValueError(
            "uncertainty_score_top_percent must satisfy 0 < X <= 100 when "
            "using 'topx' or 'topx_sum' uncertainty reduction."
        )
    percent_str = f"{top_percent:g}"
    return f"top{percent_str}_sum" if reduction == "topx_sum" else f"top{percent_str}"


def _validate_uncertainty_score_reduction(value: str) -> str:
    if value in {"sum", "max", "squared_sum", "topx", "topx_sum"}:
        return value
    try:
        _parse_top_percent_reduction(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return value


def _reduce_uncertainty_scores(flat_uncertainty: torch.Tensor, *, reduction: str) -> torch.Tensor:
    reduction = _validate_uncertainty_score_reduction(reduction)
    if _reduction_uses_top_percent_argument(reduction):
        raise ValueError(
            f"Uncertainty score reduction '{reduction}' requires uncertainty_score_top_percent."
        )
    if reduction == "sum":
        return flat_uncertainty.sum(dim=1)
    if reduction == "max":
        return flat_uncertainty.max(dim=1).values
    if reduction == "squared_sum":
        return (flat_uncertainty**2).sum(dim=1)
    top_percent, use_sum = _parse_top_percent_reduction(reduction)
    if use_sum:
        k = max(1, int(math.ceil(flat_uncertainty.shape[1] * (top_percent / 100.0))))
        return torch.topk(flat_uncertainty, k=k, dim=1).values.sum(dim=1)
    return torch.quantile(flat_uncertainty, 1.0 - (top_percent / 100.0), dim=1)


def _prepare_percentile_eval_args(args: argparse.Namespace) -> argparse.Namespace:
    args.uncertainty_score_reduction = _validate_uncertainty_score_reduction(
        args.uncertainty_score_reduction
    )
    _resolve_uncertainty_score_reduction(
        args.uncertainty_score_reduction,
        top_percent=args.uncertainty_score_top_percent,
    )
    args.filter_percents = sorted(float(p) for p in args.filter_percents)
    if not args.filter_percents:
        raise ValueError("At least one --filter-percent value is required.")
    for percent in args.filter_percents:
        if percent < 0 or percent >= 100:
            raise ValueError(f"Filter percent {percent} must satisfy 0 <= percent < 100.")
    args.reference_features = resolve_cache_file(args.reference_features, "reference_features.pt")
    args.generated_features = resolve_cache_file(args.generated_features, "generated_features.pt")
    args.uncertainty_cache = resolve_cache_file(args.uncertainty_cache, "uncertainty.pt")
    if args.clip_variance_cache is not None:
        args.clip_variance_cache = resolve_cache_file(args.clip_variance_cache, "clip_variance.pt")
    return args


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args_with_hydra(
        argv=None,
        parser_builder=_get_args_parser,
        config_root=Path(__file__).parent,
        default_config_path="../configs/image/result/",
        default_config_name="percentile_uncertainty_evaluation",
        default_job_name="percentile_uncertainty_evaluation",
        path_fields=(
            "checkpoint", "data_path", "reference_features", "generated_features",
            "uncertainty_cache", "clip_variance_cache", "log_dir", "output_dir",
        ),
        required_fields=(
            "checkpoint", "dataset", "data_path", "reference_features",
            "generated_features", "uncertainty_cache", "num_reference",
            "num_generated", "output_dir",
        ),
    )
    args = _prepare_percentile_eval_args(args)
    device, rank, _, is_distributed, is_main_process = init_eval_run(args, logger=LOGGER)
    setup_logging(args.log_dir or args.output_dir)

    use_clip = getattr(args, "clip_model", None) is not None

    use_latent_preprocessing = is_latent_imagenet_dataset(args.dataset)
    transform = None if use_latent_preprocessing else BASE_IMAGE_TRANSFORM
    dataset = build_dataset(
        args.dataset, str(args.data_path),
        allow_download=args.allow_download,
        transform=transform,
    )
    if len(dataset) == 0:
        raise ValueError(f"Dataset '{args.dataset}' at {args.data_path} contains no samples.")
    sample_shape = dataset[0][0].shape

    inception_model = get_inception_model().to(device)
    inception_model.eval()

    # Load CLIP model on all ranks (it lives on CPU until encoding)
    clip_model = clip_resolution = clip_mean = clip_std = None
    if use_clip:
        clip_model, clip_resolution, clip_mean, clip_std = _get_clip_model(
            name=args.clip_model,
            device=device,
            cache_dir=args.clip_cache_dir,
        )

    ref_features = None
    if not is_distributed or is_main_process:
        ref_features = _ensure_reference_features(
            args.reference_features, dataset, args.num_reference,
            args.feature_batch_size, args.num_workers, args.seed, device,
            args.force_recompute, inception_model,
            map_to_unit=use_latent_preprocessing,
        )

    generated_features, aleatoric_tensor, clip_variance = _load_or_generate_flow_matching_outputs(
        args,
        device=device,
        sample_shape=sample_shape,
        inception_model=inception_model,
        total_samples=args.num_generated,
        is_distributed=is_distributed,
        is_main_process=is_main_process,
        rank=rank if is_distributed else None,
        clip_model=clip_model,
        clip_resolution=clip_resolution,
        clip_mean=clip_mean,
        clip_std=clip_std,
    )

    if not is_main_process:
        return

    assert ref_features is not None
    results_by_method: Dict[str, Sequence[PercentileResult]] = {}

    # Aleatoric percentile evaluation
    aleatoric_results = _compute_flow_matching_percentiles(
        generated_features=generated_features,
        aleatoric_tensor=aleatoric_tensor,
        ref_features=ref_features,
        total_generated=args.num_generated,
        args=args,
        label="aleatoric",
    )
    results_by_method["aleatoric"] = aleatoric_results
    _write_summary(args.output_dir, args, aleatoric_results, filename="metrics.json")

    # CLIP percentile evaluation (if configured)
    if use_clip and clip_variance is not None:
        clip_results = _compute_flow_matching_percentiles(
            generated_features=generated_features,
            aleatoric_tensor=clip_variance,
            ref_features=ref_features,
            total_generated=args.num_generated,
            args=args,
            label="clip",
        )
        results_by_method["clip"] = clip_results
        _write_summary(args.output_dir, args, clip_results, filename="clip_metrics.json")

    _plot_metrics(results_by_method, args.output_dir / "metrics_by_percentile.png")


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()
