"""Grid search qualitative visualization for guidance settings on aleatoric flow models."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from itertools import product
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import torch
from flow_matching.solver.ode_solver import ODESolver
from flow_matching.utils import (
    compute_aleatoric_uncertainty,
    GuidanceConfig,
    GuidedModelWrapper,
)
from torch.utils.data import DataLoader

from evaluation.cfg_helpers import build_cfg_model, resolve_cfg_for_model

from evaluation.common import (
    build_uncertainty_map,
    collect_real_samples,
    decode_and_map_to_unit_interval,
    extract_inception_pool_features,
    is_conditional_model,
    is_latent_imagenet_dataset,
    load_model,
    prepare_autoencoder,
    prepare_dataset,
    save_image_grid,
    update_fid_stats,
)
from evaluation.metric import calc_fid, FIDStatistics, knn_precision_recall_features
from evaluation.runtime_helpers import build_time_grid_with_lfm

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Qualitatively assess guidance effects by sampling images and aleatoric "
            "uncertainty maps over a grid of guidance hyperparameters."
        )
    )
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint.")
    parser.add_argument(
        "--data_path",
        required=True,
        type=str,
        help="Root directory containing the dataset.",
    )
    parser.add_argument(
        "--dataset",
        choices=["cifar10", "imagenet", "imagenet_128", "imagenet_256"],
        help="Dataset name (overrides checkpoint metadata if provided).",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Device to run evaluation on (e.g., 'cuda' or 'cpu').",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=32,
        help="Total number of samples to generate per guidance configuration.",
    )
    parser.add_argument(
        "--num_reference",
        type=int,
        default=None,
        help="Number of real samples used for metrics (defaults to num_samples).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size for sampling.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of workers for data loading.",
    )
    parser.add_argument(
        "--ode_method",
        default="heun2",
        help="ODE solver method (passed through to torchdiffeq).",
    )
    parser.add_argument(
        "--ode_nfe",
        type=int,
        default=50,
        help="Number of function evaluations for EDM schedule (or steps in linear grid).",
    )
    parser.add_argument(
        "--edm_schedule",
        action="store_true",
        help="Use EDM-inspired time discretization. Otherwise use a linear grid.",
    )
    parser.add_argument(
        "--use_lfm_sampler",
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
        "--step_size",
        type=float,
        default=None,
        help="Fixed step size for solvers that accept it.",
    )
    parser.add_argument(
        "--cfg_scale",
        type=float,
        default=0.0,
        help="Classifier-free guidance scale applied during sampling.",
    )
    parser.add_argument(
        "--cfg_mode",
        choices=["fixed", "adaptive"],
        default="fixed",
        help="CFG mode to use ('fixed' uses cfg_scale, 'adaptive' minimizes variance).",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs/guidance_grid",
        help="Directory to store resulting figures and metadata.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--guidance_type",
        choices=["variance", "none"],
        default="variance",
        help="Guidance type to apply. Classifier guidance is not supported in this utility.",
    )
    parser.add_argument(
        "--guidance_objectives",
        nargs="+",
        default=["mean_variance", "mean_quadratic"],
        choices=[
            "mean_variance",
            "mean_quadratic",
            "mean_log_sigma",
            "max_variance",
            "threshold_variance",
        ],
        help="Variance guidance objectives to sweep (Options A-E in the research note).",
    )
    parser.add_argument(
        "--guidance_scales",
        nargs="+",
        type=float,
        default=[0.0, 1.0],
        help="Guidance scales to sweep.",
    )
    parser.add_argument(
        "--guidance_intervals",
        nargs="+",
        type=int,
        default=[1],
        help="Apply guidance every N evaluations.",
    )
    parser.add_argument(
        "--guidance_start_steps",
        nargs="+",
        type=int,
        default=[0],
        help="Start guidance at these step indices (inclusive).",
    )
    parser.add_argument(
        "--guidance_end_steps",
        nargs="+",
        type=int,
        default=[-1],
        help="End guidance at these step indices (exclusive). Use -1 for no cap.",
    )
    parser.add_argument(
        "--min_time",
        type=float,
        default=0.0,
        help="Minimum time (inclusive) at which guidance is active.",
    )
    parser.add_argument(
        "--max_time",
        type=float,
        default=1.0,
        help="Maximum time (inclusive) at which guidance is active.",
    )
    parser.add_argument(
        "--sigma_threshold",
        type=float,
        default=0.0,
        help="Threshold for 'threshold_variance' objective.",
    )
    parser.add_argument(
        "--clamp_guidance_norm",
        type=float,
        default=None,
        help="Optional L2 norm clamp for guidance vector (per sample).",
    )
    parser.add_argument(
        "--k_precision_recall",
        type=int,
        default=3,
        help="k for k-NN precision/recall (Improved Precision/Recall metric).",
    )
    parser.add_argument(
        "--use_autoencoder",
        action="store_true",
        help="Decode latent samples with a pretrained autoencoder.",
    )
    parser.add_argument(
        "--pretrained_autoencoder_ckpt",
        type=str,
        default="stabilityai/sd-vae-ft-mse",
        help="Path or identifier for the pretrained autoencoder.",
    )
    parser.add_argument(
        "--latent_scale_factor",
        type=float,
        default=0.18215,
        help="Scale factor used to map latents into pixel space.",
    )
    parser.add_argument(
        "--latent_channels",
        type=int,
        default=4,
        help="Number of latent channels when --use_autoencoder is set.",
    )
    parser.add_argument(
        "--latent_resolution",
        type=int,
        default=None,
        help="Spatial latent resolution when --use_autoencoder is set.",
    )
    parser.add_argument(
        "--autocast_dtype",
        type=str,
        default="fp16",
        help="autocast dtype for model + autoencoder inference (fp16/bf16/float32).",
    )
    parser.add_argument(
        "--save_grids",
        action="store_true",
        help="Save sample and uncertainty grids for each guidance configuration.",
    )
    parser.add_argument(
        "--save_individual",
        action="store_true",
        help="Save individual sample and uncertainty pairs.",
    )
    return parser.parse_args()


def iter_conditioning(
    data_loader: DataLoader, conditional: bool
) -> Iterable[Dict[str, torch.Tensor]]:
    while True:
        for samples, labels in data_loader:
            yield {
                "samples": samples,
                "labels": labels if conditional else None,
            }


def make_guidance_configs(args: argparse.Namespace) -> List[GuidanceConfig]:
    end_steps = [None if s < 0 else s for s in args.guidance_end_steps]
    configs: List[GuidanceConfig] = []
    for objective, scale, interval, start, end in product(
        args.guidance_objectives,
        args.guidance_scales,
        args.guidance_intervals,
        args.guidance_start_steps,
        end_steps,
    ):
        cfg = GuidanceConfig(
            guidance_type=args.guidance_type,
            objective=objective,
            scale=scale,
            interval=max(1, interval),
            start_step=max(0, start),
            end_step=end,
            min_time=args.min_time,
            max_time=args.max_time,
            variance_threshold=args.sigma_threshold,
            clamp_guidance_norm=args.clamp_guidance_norm,
            reverse_time=args.use_lfm_sampler,
        )
        configs.append(cfg)
    return configs


@torch.no_grad()
def compute_final_uncertainty(
    model: torch.nn.Module,
    x: torch.Tensor,
    t: float,
    conditioning: Dict[str, torch.Tensor],
) -> torch.Tensor:
    prediction = model(
        x, torch.full((x.shape[0],), t, device=x.device), extra=conditioning
    )
    ale = compute_aleatoric_uncertainty(prediction).aleatoric
    return ale


def save_batch(
    samples: torch.Tensor,
    uncertainty: torch.Tensor,
    base_dir: Path,
    prefix: str,
    nrow: int,
    save_grids: bool,
    save_individual: bool,
    decode_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> None:
    base_dir.mkdir(parents=True, exist_ok=True)
    samples_vis = decode_and_map_to_unit_interval(samples, decode_fn)
    unc_map = build_uncertainty_map(uncertainty)

    if save_grids:
        save_image_grid(samples_vis, base_dir / f"{prefix}_samples.png", nrow=nrow)
        save_image_grid(unc_map, base_dir / f"{prefix}_uncertainty.png", nrow=nrow)

    if save_individual:
        for idx in range(samples.shape[0]):
            save_image_grid(
                samples_vis[idx : idx + 1],
                base_dir / f"{prefix}_sample_{idx:04d}.png",
                nrow=1,
            )
            save_image_grid(
                unc_map[idx : idx + 1],
                base_dir / f"{prefix}_uncertainty_{idx:04d}.png",
                nrow=1,
            )


def format_config_name(cfg: GuidanceConfig) -> str:
    end = "none" if cfg.end_step is None else str(cfg.end_step)
    return (
        f"obj-{cfg.objective}_scale-{cfg.scale}_interval-{cfg.interval}_"
        f"start-{cfg.start_step}_end-{end}_t{cfg.min_time:.2f}-{cfg.max_time:.2f}"
    )


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, "INFO"),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    logger.info("Loading model from %s", args.checkpoint)
    model, ckpt_args, dataset_name, flow_mode = load_model(
        args.checkpoint,
        device,
        args.dataset,
        "aleatoric",
    )
    if flow_mode != "aleatoric":
        raise ValueError("This utility expects an aleatoric flow-matching model.")

    conditional = is_conditional_model(model)
    cfg_scale, cfg_mode = resolve_cfg_for_model(
        conditional=conditional,
        cfg_scale=args.cfg_scale,
        cfg_mode=args.cfg_mode,
        logger=logger,
        warning_message=(
            "Classifier-free guidance requested (mode=%s, scale=%.2f) but model is "
            "unconditional; disabling CFG."
        ),
    )
    args.cfg_mode = cfg_mode
    cfg_model = build_cfg_model(
        model,
        cfg_scale=cfg_scale,
        cfg_mode=cfg_mode,
        autocast_dtype=args.autocast_dtype,
    )
    use_autoencoder, decode_fn, latent_shape = prepare_autoencoder(
        args=args, ckpt_args=ckpt_args, device=device
    )
    use_latent_preprocessing = is_latent_imagenet_dataset(dataset_name)
    data_loader = prepare_dataset(
        dataset_name,
        args.data_path,
        allow_download=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        drop_last=False,
    )
    num_reference = args.num_reference or args.num_samples
    real_loader = DataLoader(
        data_loader.dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    real_images = collect_real_samples(
        loader=real_loader,
        num_samples=num_reference,
        device=device,
        map_to_unit=use_latent_preprocessing,
    )
    real_stats = FIDStatistics(device=device)
    synthetic_stats = FIDStatistics(device=device)
    inception_for_features = synthetic_stats._inception_model
    update_fid_stats(real_stats, real_images, batch_size=args.batch_size)
    real_features = extract_inception_pool_features(
        real_images,
        inception_for_features,
        batch_size=args.batch_size,
    )
    cond_iter = iter_conditioning(data_loader, conditional)
    time_grid = build_time_grid_with_lfm(
        ode_nfe=args.ode_nfe,
        edm_schedule=args.edm_schedule,
        device=device,
        use_lfm_sampler=bool(args.use_lfm_sampler),
    )
    t_final = float(time_grid[-1].item())

    guidance_configs = make_guidance_configs(args)
    logger.info("Running %d guidance configurations", len(guidance_configs))
    metrics: List[Dict[str, object]] = []

    for cfg_idx, guidance_cfg in enumerate(guidance_configs):
        config_name = format_config_name(guidance_cfg)
        run_dir = output_root / f"{cfg_idx:03d}_{config_name}"
        run_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Sampling with %s", config_name)

        synthetic_stats.reset_metrics()
        fake_features: List[torch.Tensor] = []
        guided_model = GuidedModelWrapper(
            cfg_model, guidance_cfg, autocast_dtype=args.autocast_dtype
        )
        solver = ODESolver(velocity_model=guided_model)

        num_generated = 0
        batch_id = 0
        while num_generated < args.num_samples:
            batch = next(cond_iter)
            samples = batch["samples"]
            labels = batch["labels"]
            current_batch = min(samples.size(0), args.num_samples - num_generated)
            if labels is not None:
                labels = labels[:current_batch].to(device)
            conditioning: Dict[str, torch.Tensor] = {}
            if labels is not None:
                conditioning["label"] = labels

            if use_autoencoder:
                if latent_shape is None:
                    raise ValueError(
                        "latent_shape must be set when using autoencoder decoding."
                    )
                x_init = torch.randn(
                    (current_batch, *latent_shape),
                    dtype=torch.float32,
                    device=device,
                )
            else:
                samples = samples[:current_batch].to(device)
                x_init = torch.randn_like(samples)
            guided_model.reset_counter()
            states = solver.sample(
                x_init=x_init,
                method=args.ode_method,
                time_grid=time_grid,
                step_size=args.step_size,
                atol=args.atol,
                rtol=args.rtol,
                return_intermediates=False,
                enable_grad=True,
                extra=conditioning,
            )
            if not isinstance(states, torch.Tensor):
                raise RuntimeError("ODESolver did not return a Tensor.")

            final_samples = states
            with torch.no_grad():
                final_uncertainty = compute_final_uncertainty(
                    model=cfg_model,
                    x=final_samples,
                    t=t_final,
                    conditioning=conditioning,
                )
            metric_samples = decode_and_map_to_unit_interval(final_samples, decode_fn)
            synthetic_stats.update(metric_samples)
            fake_features.append(
                extract_inception_pool_features(
                    metric_samples,
                    inception_for_features,
                    batch_size=args.batch_size,
                ).cpu()
            )

            nrow = min(8, current_batch)
            prefix = f"batch_{batch_id:04d}"
            save_batch(
                samples=final_samples,
                uncertainty=final_uncertainty,
                base_dir=run_dir,
                prefix=prefix,
                nrow=nrow,
                save_grids=args.save_grids,
                save_individual=args.save_individual,
                decode_fn=decode_fn,
            )

            num_generated += current_batch
            batch_id += 1
            logger.info(
                "[%s] Generated %d/%d samples",
                config_name,
                num_generated,
                args.num_samples,
            )

        fid_value = float(calc_fid(real_stats, synthetic_stats))
        inception_score = float(synthetic_stats.inception_score)
        precision = None
        recall = None
        if fake_features:
            pr_state = knn_precision_recall_features(
                real_features.cpu().numpy(),
                torch.cat(fake_features, dim=0).cpu().numpy(),
                nhood_sizes=[args.k_precision_recall],
                num_gpus=(
                    torch.cuda.device_count() if torch.cuda.is_available() else 1
                ),
            )
            precision = float(pr_state["precision"][0])
            recall = float(pr_state["recall"][0])

        metrics_entry = {
            "config_index": cfg_idx,
            "config": asdict(guidance_cfg),
            "fid": fid_value,
            "inception_score": inception_score,
            "precision": precision,
            "recall": recall,
        }
        with open(run_dir / "config.json", "w") as f:
            json.dump(asdict(guidance_cfg), f, indent=2)
        with open(run_dir / "metrics.json", "w") as f:
            json.dump(metrics_entry, f, indent=2)
        metrics.append(metrics_entry)
        logger.info(
            "Metrics for %s | FID=%.4f IS=%.4f precision=%s recall=%s",
            config_name,
            fid_value,
            inception_score,
            f"{precision:.4f}" if precision is not None else "N/A",
            f"{recall:.4f}" if recall is not None else "N/A",
        )

    with open(output_root / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Completed guidance grid sampling. Results under %s", output_root)


if __name__ == "__main__":
    main()
