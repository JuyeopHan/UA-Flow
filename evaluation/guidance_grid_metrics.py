"""Quantitative guidance sweep: FID, precision, recall for aleatoric flow models."""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt

import numpy as np
import torch
import torch.distributed as dist
from flow_matching.solver.ode_solver import ODESolver
from flow_matching.utils import GuidanceConfig, GuidedModelWrapper
from flow_matching.utils.cfg import CFGModelWrapper
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision.utils import save_image

from evaluation.cfg_helpers import build_cfg_model, resolve_cfg_settings_for_model

from evaluation.common import (
    add_common_eval_args,
    BASE_IMAGE_TRANSFORM,
    collect_real_stats_and_features,
    compute_fid_precision_recall,
    extract_inception_pool_features,
    gather_to_main,
    init_eval_run,
    is_conditional_model,
    is_latent_imagenet_dataset,
    load_model,
    map_to_unit_interval,
    parse_args_with_hydra,
    prepare_autoencoder,
    prepare_dataset,
    prepare_eval_dataloaders,
)
from evaluation.metric import FIDStatistics
from evaluation.runtime_helpers import (
    build_time_grid_with_lfm,
    iter_batches,
    reduce_fid_stats,
)

logger = logging.getLogger(__name__)


def _get_args_parser(require_defaults: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sweep guidance settings and report FID, precision, and recall.",
        add_help=False,
    )
    add_common_eval_args(parser, require_defaults=require_defaults)
    # guidance_grid-specific overrides / additions
    parser.add_argument(
        "--cfg_settings",
        nargs="+",
        default=None,
        help=(
            "CFG settings as mode:scale pairs (e.g. fixed:1.0 adaptive:2.0). "
            "When set, overrides cfg_mode/cfg_scale."
        ),
    )
    parser.add_argument(
        "--guidance_type",
        choices=["variance", "none"],
        default="variance",
        help="Guidance type to apply.",
    )
    parser.add_argument(
        "--guidance_objectives",
        nargs="+",
        default=["mean_variance"],
        choices=["mean_variance", "mean_quadratic", "mean_log_sigma", "max_variance", "threshold_variance"],
        help="Variance guidance objectives to sweep.",
    )
    parser.add_argument("--guidance_scales", nargs="+", type=float, default=[0.0, 1.0], help="Guidance scales to sweep.")
    parser.add_argument("--guidance_intervals", nargs="+", type=int, default=[1], help="Apply guidance every N evaluations.")
    parser.add_argument("--guidance_start_steps", nargs="+", type=int, default=[0], help="Start guidance at these step indices (inclusive).")
    parser.add_argument("--guidance_end_steps", nargs="+", type=int, default=[-1], help="End guidance at these step indices (exclusive). Use -1 for no cap.")
    parser.add_argument("--min_time", type=float, default=0.0, help="Minimum time at which guidance is active.")
    parser.add_argument("--max_time", type=float, default=1.0, help="Maximum time at which guidance is active.")
    parser.add_argument("--sigma_threshold", type=float, default=0.0, help="Threshold for 'threshold_variance' objective.")
    parser.add_argument("--clamp_guidance_norm", type=float, default=None, help="Optional L2 norm clamp for guidance vector (per sample).")
    parser.add_argument("--save_grids", action="store_true", help="Save sample grids for each guidance configuration.")
    parser.set_defaults(output_dir="outputs/guidance_grid_metrics")
    return parser


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    return parse_args_with_hydra(
        argv=argv,
        parser_builder=_get_args_parser,
        config_root=Path(__file__).parent,
        default_config_path="../configs/image/result",
        default_config_name="guidance_grid_metrics_imagenet128",
        default_job_name="guidance_grid_metrics",
        path_fields=("checkpoint", "data_path", "output_dir"),
        required_fields=("checkpoint", "dataset", "data_path"),
    )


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


def parse_cfg_settings(args: argparse.Namespace) -> List[Tuple[str, float]]:
    settings = getattr(args, "cfg_settings", None)
    if not settings:
        return [(str(args.cfg_mode), float(args.cfg_scale))]

    parsed: List[Tuple[str, float]] = []
    for entry in settings:
        if isinstance(entry, dict):
            mode = entry.get("cfg_mode", entry.get("mode"))
            scale = entry.get("cfg_scale", entry.get("scale"))
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            mode, scale = entry
        elif isinstance(entry, str):
            if ":" in entry:
                mode, scale = entry.split(":", 1)
            elif "," in entry:
                mode, scale = entry.split(",", 1)
            else:
                raise ValueError(
                    "cfg_settings entries must be mode:scale pairs (e.g. fixed:1.0)."
                )
        else:
            raise ValueError("Unsupported cfg_settings entry type.")

        if mode is None or scale is None:
            raise ValueError("cfg_settings entries must specify mode and scale.")
        parsed.append((str(mode), float(scale)))

    return parsed


def save_grid(images: torch.Tensor, path: Path, nrow: int = 8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(images.cpu(), path, nrow=nrow)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, "INFO"),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    device, rank, world_size, is_distributed, is_main = init_eval_run(
        args, logger=logger
    )

    output_root = Path(args.output_dir)
    if is_main:
        output_root.mkdir(parents=True, exist_ok=True)

    if is_main:
        logger.info("Loading model from %s", args.checkpoint)
    model, ckpt_args, dataset_name, flow_mode = load_model(
        args.checkpoint, device, args.dataset, "aleatoric"
    )
    if flow_mode != "aleatoric":
        raise ValueError("This utility expects an aleatoric flow-matching model.")

    conditional = is_conditional_model(model)
    cfg_settings = resolve_cfg_settings_for_model(
        conditional=conditional,
        cfg_settings=parse_cfg_settings(args),
        logger=logger,
        warning_message=(
            "Classifier-free guidance requested but model is unconditional; disabling CFG."
        ),
    )
    use_autoencoder, decode_fn, latent_shape = prepare_autoencoder(
        args=args, ckpt_args=ckpt_args, device=device
    )
    use_latent_preprocessing = is_latent_imagenet_dataset(dataset_name)
    transform = None if use_latent_preprocessing else BASE_IMAGE_TRANSFORM
    base_loader = prepare_dataset(
        dataset_name,
        args.data_path,
        allow_download=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=not is_distributed,
        drop_last=False,
        transform=transform,
    )

    data_loader, real_loader = prepare_eval_dataloaders(
        base_loader,
        args.batch_size,
        args.num_workers,
        world_size=world_size,
        rank=rank,
        is_distributed=is_distributed,
    )

    time_grid = build_time_grid_with_lfm(
        ode_nfe=args.ode_nfe,
        edm_schedule=args.edm_schedule,
        device=device,
        use_lfm_sampler=args.use_lfm_sampler,
    )

    synthetic_stats = FIDStatistics(device=device)
    inception_for_features = synthetic_stats._inception_model
    real_stats = None
    real_features = None
    # Precompute real samples and features once.
    if is_main:
        real_stats, real_features = collect_real_stats_and_features(
            real_loader,
            device,
            args.num_reference,
            use_latent_preprocessing=use_latent_preprocessing,
            inception_model=inception_for_features,
            batch_size=args.batch_size,
            logger=logger,
        )

    if is_distributed:
        dist.barrier()

    guidance_configs = make_guidance_configs(args)
    if is_main:
        logger.info("Running %d guidance configurations", len(guidance_configs))

    metrics: List[Dict[str, object]] = []

    config_counter = 0
    for cfg_setting_idx, (cfg_mode, cfg_scale) in enumerate(cfg_settings):
        cfg_mode = CFGModelWrapper._validate_cfg_mode(cfg_mode)
        cfg_model = build_cfg_model(
            model,
            cfg_scale=cfg_scale,
            cfg_mode=cfg_mode,
            autocast_dtype=args.autocast_dtype,
        )
        for cfg_idx, guidance_cfg in enumerate(guidance_configs):
            run_seed = int(args.seed) + int(rank)
            torch.manual_seed(run_seed)
            np.random.seed(run_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(run_seed)
            if is_distributed and isinstance(data_loader.sampler, DistributedSampler):
                data_loader.sampler.set_epoch(int(args.seed))
            batch_iter = iter_batches(data_loader)
            config_name = (
                f"cfg{cfg_setting_idx:02d}_{cfg_mode}_scale{cfg_scale:g}_"
                f"guidance{cfg_idx:03d}"
            )
            if is_main:
                logger.info(
                    "Config %s: cfg_mode=%s cfg_scale=%.3f obj=%s scale=%.3f interval=%d start=%d end=%s",
                    config_name,
                    cfg_mode,
                    cfg_scale,
                    guidance_cfg.objective,
                    guidance_cfg.scale,
                    guidance_cfg.interval,
                    guidance_cfg.start_step,
                    guidance_cfg.end_step
                    if guidance_cfg.end_step is not None
                    else "none",
                )
            synthetic_stats.reset_metrics()
            guided_model = GuidedModelWrapper(
                cfg_model, guidance_cfg, autocast_dtype=args.autocast_dtype
            )
            solver = ODESolver(velocity_model=guided_model)

            # Generate synthetic samples
            fake_feature_chunks: List[torch.Tensor] = []
            grid_samples: List[torch.Tensor] = []
            grid_saved = 0
            per_rank = args.num_generated // world_size
            remainder = args.num_generated % world_size
            local_target = per_rank + (1 if rank < remainder else 0)
            total = 0
            while total < local_target:
                samples, labels = next(batch_iter)
                take = min(samples.size(0), local_target - total)
                labels = labels[:take].to(device, non_blocking=True)
                conditioning: Dict[str, torch.Tensor] = {}
                if conditional:
                    conditioning["label"] = labels

                if use_autoencoder:
                    if latent_shape is None:
                        raise ValueError(
                            "latent_shape must be set when using autoencoder decoding."
                        )
                    x_init = torch.randn(
                        (take, *latent_shape), dtype=torch.float32, device=device
                    )
                else:
                    samples = samples[:take].to(device, non_blocking=True)
                    x_init = torch.randn_like(samples)
                guided_model.reset_counter()
                generated = solver.sample(
                    x_init=x_init,
                    method=args.ode_method,
                    time_grid=time_grid,
                    step_size=args.step_size,
                    atol=args.atol,
                    rtol=args.rtol,
                    return_intermediates=False,
                    enable_grad=False,
                    extra=conditioning,
                )
                if not isinstance(generated, torch.Tensor):
                    raise RuntimeError("Expected solver to return a Tensor.")
                if use_autoencoder:
                    if decode_fn is None:
                        raise ValueError(
                            "decode_fn must be set when using autoencoder decoding."
                        )
                    generated = decode_fn(generated)
                generated = map_to_unit_interval(generated)
                synthetic_stats.update(generated)
                fake_feature_chunks.append(
                    extract_inception_pool_features(
                        generated,
                        inception_for_features,
                        batch_size=args.batch_size,
                    ).cpu()
                )
                if args.save_grids and grid_saved < 64:
                    take_grid = min(64 - grid_saved, generated.size(0))
                    grid_samples.append(generated[:take_grid].detach().cpu())
                    grid_saved += take_grid
                del generated
                torch.cuda.empty_cache()
                total += take
                logger.info(
                    "[%s][rank %d] Generated %d/%d samples (local)",
                    config_name,
                    rank,
                    total,
                    local_target,
                )

            if fake_feature_chunks:
                fake_feats_local = torch.cat(fake_feature_chunks, dim=0)
            else:
                fake_feats_local = torch.empty(
                    (0, synthetic_stats._fid_num_features),
                    dtype=torch.float32,
                )
            reduce_fid_stats(synthetic_stats, is_distributed=is_distributed)
            gathered_fake_list = gather_to_main(fake_feats_local.cpu())

            if is_main:
                if real_stats is None or real_features is None:
                    raise RuntimeError("Real statistics were not initialized on main.")
                if not gathered_fake_list:
                    raise RuntimeError(
                        "Failed to gather fake features on main process."
                    )
                gathered_fake_feats = torch.cat(gathered_fake_list, dim=0)
                fid, precision, recall, inception_score = compute_fid_precision_recall(
                    real_stats,
                    real_features,
                    synthetic_stats,
                    gathered_fake_feats,
                    k_precision_recall=args.k_precision_recall,
                    row_batch_size=args.row_batch_size,
                    col_batch_size=args.col_batch_size,
                    is_distributed=is_distributed,
                )

                metrics.append(
                    {
                        "config_index": config_counter,
                        "cfg_setting_index": cfg_setting_idx,
                        "guidance_config_index": cfg_idx,
                        "config": asdict(guidance_cfg),
                        "cfg_scale": cfg_scale,
                        "cfg_mode": cfg_mode,
                        "fid": fid,
                        "inception_score": inception_score,
                        "precision": precision,
                        "recall": recall,
                    }
                )
                logger.info(
                    "Metrics %s | FID=%.4f IS=%.4f precision=%s recall=%s",
                    config_name,
                    fid,
                    inception_score,
                    f"{precision:.4f}" if precision is not None else "N/A",
                    f"{recall:.4f}" if recall is not None else "N/A",
                )
                metrics_path = output_root / "metrics.json"
                with open(metrics_path, "w") as f:
                    json.dump(metrics, f, indent=2)
                logger.info("Saved metrics snapshot to %s", metrics_path)
                config_counter += 1

                if args.save_grids:
                    grid_dir = output_root / config_name
                    nrow = min(8, args.batch_size)
                    if grid_samples:
                        grid_images = torch.cat(grid_samples, dim=0)
                        save_grid(
                            grid_images[:64],
                            grid_dir / "samples_grid.png",
                            nrow=nrow,
                        )

            torch.cuda.empty_cache()

            if is_distributed:
                dist.barrier()

    # Persist metrics
    if is_main:
        metrics_path = output_root / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info("Saved metrics to %s", metrics_path)

        # Bar plot per configuration
        labels = [f"{m['config_index']:03d}" for m in metrics]
        x_positions = list(range(len(labels)))
        fig_bar, axes_bar = plt.subplots(1, 4, figsize=(16, 4), sharex=False)
        fid_vals = [m["fid"] for m in metrics]
        is_vals = [m["inception_score"] for m in metrics]
        prec_vals = [m["precision"] for m in metrics]
        rec_vals = [m["recall"] for m in metrics]
        axes_bar[0].bar(x_positions, fid_vals, color="C0")
        axes_bar[1].bar(x_positions, is_vals, color="C1")
        axes_bar[2].bar(x_positions, prec_vals, color="C2")
        axes_bar[3].bar(x_positions, rec_vals, color="C3")
        axes_bar[0].set_title("FID")
        axes_bar[0].set_ylabel("Score")
        axes_bar[1].set_title("Inception Score")
        axes_bar[2].set_title("Precision")
        axes_bar[3].set_title("Recall")
        for ax in axes_bar:
            ax.set_xticks(x_positions)
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.grid(True, linewidth=0.3, alpha=0.6)
        fig_bar.tight_layout()
        fig_bar.savefig(output_root / "metrics_barplot.png", dpi=200)
        plt.close(fig_bar)
        logger.info("Saved bar plot to %s", output_root / "metrics_barplot.png")

        # Line plot grouped by guidance configuration + objective, x-axis is guidance scale
        fig_line, axes_line = plt.subplots(1, 4, figsize=(16, 4), sharex=False)
        config_groups: defaultdict[
            Tuple[str, str, float], List[Tuple[float, float, float, float, float]]
        ] = defaultdict(list)
        for m in metrics:
            cfg = m["config"]
            scale = cfg.get("scale", 0.0)
            group_key = (
                str(cfg.get("objective", "unknown")),
                str(m.get("cfg_mode", "fixed")),
                float(m.get("cfg_scale", 0.0)),
            )
            config_groups[group_key].append(
                (
                    scale,
                    m["fid"],
                    m["inception_score"],
                    m["precision"],
                    m["recall"],
                )
            )

        def _format_guidance_label(group: Tuple[str, str, float]) -> str:
            objective, cfg_mode_label, cfg_scale_label = group
            return (
                f"obj={objective} | cfg_mode={cfg_mode_label} | "
                f"cfg_scale={cfg_scale_label:g}"
            )

        for group_key, values in config_groups.items():
            values_sorted = sorted(values, key=lambda v: v[0])
            xs = [v[0] for v in values_sorted]
            fid_y = [v[1] for v in values_sorted]
            is_y = [v[2] for v in values_sorted]
            prec_y = [v[3] for v in values_sorted]
            rec_y = [v[4] for v in values_sorted]
            style = {
                "marker": "o",
                "linewidth": 1.5,
                "label": _format_guidance_label(group_key),
            }
            axes_line[0].plot(xs, fid_y, **style)
            axes_line[1].plot(xs, is_y, **style)
            axes_line[2].plot(xs, prec_y, **style)
            axes_line[3].plot(xs, rec_y, **style)

        axes_line[0].set_title("FID")
        axes_line[0].set_ylabel("Score")
        axes_line[1].set_title("Inception Score")
        axes_line[2].set_title("Precision")
        axes_line[3].set_title("Recall")
        for ax in axes_line:
            ax.set_xlabel("Guidance scale")
            ax.legend(title="Config", fontsize="small")
            ax.grid(True, linewidth=0.3, alpha=0.6)
        fig_line.tight_layout()
        fig_line.savefig(output_root / "metrics_lineplot.png", dpi=200)
        plt.close(fig_line)
        logger.info("Saved line plot to %s", output_root / "metrics_lineplot.png")

    if is_distributed:
        dist.barrier()


if __name__ == "__main__":
    main()
