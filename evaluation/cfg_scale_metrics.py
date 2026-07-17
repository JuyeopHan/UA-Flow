"""Compute FID, inception score, precision, and recall across CFG scales."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from flow_matching.solver.ode_solver import ODESolver
from flow_matching.utils.cfg import CFGModelWrapper
from torch.multiprocessing import get_context
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from evaluation.cfg_helpers import build_cfg_model
from evaluation.common import (
    BASE_IMAGE_TRANSFORM,
    build_dataset,
    extract_inception_pool_features,
    init_eval_run,
    is_latent_imagenet_dataset,
    load_args,
    load_model,
    map_to_unit_interval,
    MeanVelocityWrapper,
    parse_args_with_hydra,
    prepare_autoencoder,
)
from evaluation.metric import knn_precision_recall_features
from evaluation.metric.fid_statistics import (
    calc_fid,
    FIDStatistics,
    get_covariance,
    PrecomputedFIDStatistics,
)
from evaluation.metric.inception import get_inception_model
from evaluation.runtime_helpers import build_time_grid_with_lfm

LOGGER = logging.getLogger("cfg_scale_metrics")


def _stats_to_state(stats) -> dict:
    return {
        "num_examples": int(stats._num_examples),
        "is_prob_total": stats._is_prob_total.detach().cpu().numpy(),
        "is_total_kl_d": stats._is_total_kl_d.detach().cpu().numpy(),
        "fid_total": stats._fid_total.detach().cpu().numpy(),
        "fid_sigma": stats._fid_sigma.detach().cpu().numpy(),
    }


def _merge_states(states: List[dict]) -> dict:
    if not states:
        raise ValueError("No states to merge.")
    keys = ("is_prob_total", "is_total_kl_d", "fid_total", "fid_sigma")
    merged = {key: None for key in keys}
    merged["num_examples"] = 0
    for state in states:
        merged["num_examples"] += int(state["num_examples"])
        for key in keys:
            if merged[key] is None:
                merged[key] = torch.from_numpy(state[key])
            else:
                merged[key] += torch.from_numpy(state[key])
    return merged


def _mu_sigma_from_state(state: dict) -> tuple[torch.Tensor, torch.Tensor]:
    num_examples = int(state["num_examples"])
    if num_examples <= 0:
        raise ValueError("No examples in merged state.")
    fid_total = state["fid_total"]
    fid_sigma = state["fid_sigma"]
    if isinstance(fid_total, np.ndarray):
        fid_total = torch.from_numpy(fid_total)
    if isinstance(fid_sigma, np.ndarray):
        fid_sigma = torch.from_numpy(fid_sigma)
    mu = fid_total / num_examples
    sigma = get_covariance(fid_sigma, fid_total, num_examples)
    return mu, sigma


def _inception_score_from_state(state: dict, eps: float = 1e-16) -> float:
    num_examples = int(state["num_examples"])
    if num_examples <= 0:
        raise ValueError("No examples in merged state.")
    prob_total = state["is_prob_total"]
    kl_total = state["is_total_kl_d"]
    if isinstance(prob_total, np.ndarray):
        prob_total = torch.from_numpy(prob_total)
    if isinstance(kl_total, np.ndarray):
        kl_total = torch.from_numpy(kl_total)
    mean_probs = prob_total / num_examples
    log_mean_probs = torch.log(mean_probs + eps)
    excess_entropy = prob_total * log_mean_probs
    avg_kl = torch.sum(kl_total - excess_entropy) / num_examples
    return torch.exp(avg_kl).item()


def _compute_precision_recall(
    *,
    real_features: Iterable[torch.Tensor],
    fake_features: Iterable[torch.Tensor],
    k: int,
    row_batch_size: int,
    col_batch_size: int,
    num_gpus: int,
) -> Tuple[float, float]:
    real = torch.cat(list(real_features), dim=0).cpu().numpy()
    fake = torch.cat(list(fake_features), dim=0).cpu().numpy()
    state = knn_precision_recall_features(
        real,
        fake,
        nhood_sizes=[k],
        row_batch_size=row_batch_size,
        col_batch_size=col_batch_size,
        num_gpus=num_gpus,
    )
    precision = float(state["precision"][0])
    recall = float(state["recall"][0])
    return precision, recall


def _write_state_file(state: dict, path: Path) -> None:
    np.savez_compressed(
        path,
        num_examples=state["num_examples"],
        is_prob_total=state["is_prob_total"],
        is_total_kl_d=state["is_total_kl_d"],
        fid_total=state["fid_total"],
        fid_sigma=state["fid_sigma"],
    )


def _read_state_file(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {
            "num_examples": (
                int(data["num_examples"].item())
                if np.ndim(data["num_examples"]) > 0
                else int(data["num_examples"])
            ),
            "is_prob_total": data["is_prob_total"],
            "is_total_kl_d": data["is_total_kl_d"],
            "fid_total": data["fid_total"],
            "fid_sigma": data["fid_sigma"],
        }


def _write_features_file(path: Path, features: Iterable[torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not features:
        np.savez_compressed(path, features=np.empty((0, 2048), dtype=np.float32))
        return
    concatenated = torch.cat(list(features), dim=0).cpu().numpy()
    np.savez_compressed(path, features=concatenated)


def _read_features_file(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        return data["features"]


def _format_cfg_label(cfg_mode: str, cfg_scale: Optional[float]) -> str:
    if cfg_scale is None:
        return cfg_mode
    return f"{cfg_mode}_{cfg_scale:g}"


def _normalize_cfg_scales(cfg_scales: Iterable[float] | str | None) -> List[float]:
    if cfg_scales is None:
        return []
    if isinstance(cfg_scales, str):
        tokens = [t for t in cfg_scales.replace(",", " ").split() if t]
        return [float(token) for token in tokens]
    return [float(scale) for scale in cfg_scales]


def _order_cfg_results(
    results: Iterable[dict],
) -> tuple[List[dict], List[dict], List[dict]]:
    results_list = list(results)
    fixed_results = sorted(
        [r for r in results_list if r.get("cfg_mode") == "fixed"],
        key=lambda x: x["cfg_scale"],
    )
    adaptive_results = sorted(
        [r for r in results_list if r.get("cfg_mode") == "adaptive"],
        key=lambda x: x["cfg_scale"] if x["cfg_scale"] is not None else float("inf"),
    )
    return fixed_results + adaptive_results, fixed_results, adaptive_results


def _write_metrics(
    results: Iterable[dict], output_path: Path
) -> tuple[List[dict], List[dict], List[dict]]:
    ordered_results, fixed_results, adaptive_results = _order_cfg_results(results)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(ordered_results, f, indent=2)
    LOGGER.info("Saved metrics to %s", output_path)
    return ordered_results, fixed_results, adaptive_results


def _build_cfg_specs(
    cfg_scales: Iterable[float] | str | None,
    include_adaptive: bool,
    *,
    adaptive_cfg_scales: Iterable[float] | str | None = None,
    adaptive_cfg_scale: Optional[float] = None,
    skip_fixed: bool = False,
) -> List[Tuple[str, Optional[float]]]:
    normalized_scales = _normalize_cfg_scales(cfg_scales)
    normalized_adaptive = _normalize_cfg_scales(adaptive_cfg_scales)
    fixed = (
        [] if skip_fixed else [("fixed", float(scale)) for scale in normalized_scales]
    )
    adaptive: List[Tuple[str, Optional[float]]] = []
    if normalized_adaptive:
        adaptive = [("adaptive", float(scale)) for scale in normalized_adaptive]
    elif include_adaptive:
        max_scale = None
        if normalized_scales:
            max_scale = max(normalized_scales)
        elif adaptive_cfg_scale is not None:
            max_scale = float(adaptive_cfg_scale)
        if max_scale is None:
            raise ValueError(
                "Adaptive CFG requires a maximum scale; pass --cfg_scales, "
                "--adaptive_cfg_scales, or set cfg_scale in the run args."
            )
        adaptive = [("adaptive", float(max_scale))]
    if not fixed and not adaptive:
        raise ValueError(
            "No CFG modes specified; pass --cfg_scales, --adaptive_cfg_scales, "
            "or --include_adaptive_cfg."
        )
    fixed_sorted = sorted(fixed, key=lambda item: item[1])
    adaptive_sorted = sorted(adaptive, key=lambda item: item[1])
    return fixed_sorted + adaptive_sorted


def _resolve_model_dataset(dataset_name: Optional[str]) -> Optional[str]:
    if dataset_name in {"imagenet_128", "imagenet_256"}:
        return "imagenet"
    return dataset_name


def _shard_target(total: int, rank: int, world_size: int) -> int:
    if total <= 0:
        return 0
    per_rank = total // world_size
    remainder = total % world_size
    return per_rank + (1 if rank < remainder else 0)


def _worker_entry_for_scale(
    device: str,
    cfg_scale: Optional[float],
    cfg_mode: str,
    sample_shape: Tuple[int, ...],
    worker_rank: int,
    run_args_dict: dict,
    user_args_dict: dict,
    fid_samples: int,
    precision_recall_samples: int,
    feature_batch_size: Optional[int],
    worker_num_workers: int,
    state_path: Path,
    error_path: Path,
    features_path: Optional[Path],
) -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    base_seed = user_args_dict.get("seed", 0)
    derived_seed = int(base_seed) + int(worker_rank)
    torch.manual_seed(derived_seed)
    np.random.seed(derived_seed)
    random.seed(derived_seed)

    try:
        run_args_local = argparse.Namespace(**run_args_dict)
        for key in (
            "dataset",
            "data_path",
            "ode_method",
            "ode_nfe",
            "ode_options",
            "use_lfm_sampler",
        ):
            if user_args_dict.get(key, None) is not None:
                setattr(run_args_local, key, user_args_dict[key])
        checkpoint_path = Path(user_args_dict["run_dir"]) / user_args_dict["checkpoint"]
        device_t = torch.device(device)
        model_dataset = _resolve_model_dataset(getattr(run_args_local, "dataset", None))
        model_local, ckpt_args, _, _ = load_model(
            str(checkpoint_path),
            device_t,
            model_dataset,
            override_flow_mode=getattr(run_args_local, "flow_mode", None),
            config_overrides=vars(run_args_local),
        )
        model_local.eval()
        merged_args = argparse.Namespace(**vars(run_args_local))
        for key, value in user_args_dict.items():
            setattr(merged_args, key, value)
        use_autoencoder, decode_fn, latent_shape = prepare_autoencoder(
            args=merged_args, ckpt_args=ckpt_args, device=device_t
        )
        loader_generator = torch.Generator()
        loader_generator.manual_seed(derived_seed)
        loader_local, _ = _build_dataloader(
            dataset_name=run_args_local.dataset,
            data_path=run_args_local.data_path,
            batch_size=user_args_dict["batch_size"],
            num_workers=worker_num_workers,
            allow_download=user_args_dict["allow_download"],
            generator=loader_generator,
        )
        stats, generated, fake_features, _ = _run_sampling_for_scale(
            model=model_local,
            device=device_t,
            args=run_args_local,
            data_loader=loader_local,
            sample_shape=torch.Size(sample_shape),
            cfg_scale=cfg_scale,
            cfg_mode=cfg_mode,
            num_generated=fid_samples,
            precision_recall_samples=precision_recall_samples,
            feature_batch_size=feature_batch_size,
            decode_fn=decode_fn,
            latent_shape=latent_shape,
            use_autoencoder=use_autoencoder,
        )
        state = _stats_to_state(stats)
        state["num_examples"] = generated
        _write_state_file(state, state_path)
        if features_path is not None:
            _write_features_file(features_path, fake_features)
    except Exception as exc:  # pragma: no cover - propagate via file
        import traceback

        error_path.write_text(traceback.format_exc())
        raise exc


def _run_sampling_for_scale(
    model: torch.nn.Module,
    device: torch.device,
    args,
    data_loader: DataLoader,
    sample_shape: torch.Size,
    cfg_scale: Optional[float],
    cfg_mode: str,
    num_generated: int,
    precision_recall_samples: Optional[int] = None,
    feature_batch_size: Optional[int] = None,
    decode_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    latent_shape: Optional[Tuple[int, int, int]] = None,
    use_autoencoder: bool = False,
) -> tuple[FIDStatistics, int, List[torch.Tensor], int]:
    if cfg_mode == "fixed" and cfg_scale is None:
        raise ValueError("cfg_scale must be set when cfg_mode='fixed'.")
    cfg_model, solver = _build_solver(model, args)
    label_iterator = _infinite_labels(data_loader)
    generated = 0
    stats = FIDStatistics(device)
    fake_features: List[torch.Tensor] = []
    num_fake_feats = 0
    pr_target = precision_recall_samples or 0
    feat_batch = feature_batch_size or data_loader.batch_size
    log_every = max(1, num_generated // 10)
    last_logged = 0
    with torch.no_grad():
        while generated < num_generated:
            labels = next(label_iterator)
            labels = labels.to(device, non_blocking=True)
            remaining = num_generated - generated
            if labels.size(0) > remaining:
                labels = labels[:remaining]
            batch = _sample_batch(
                cfg_model=cfg_model,
                solver=solver,
                labels=labels,
                sample_shape=sample_shape,
                cfg_scale=cfg_scale,
                cfg_mode=cfg_mode,
                device=device,
                args=args,
                decode_fn=decode_fn,
                latent_shape=latent_shape,
                use_autoencoder=use_autoencoder,
            )
            stats.update(batch)
            if pr_target > 0 and num_fake_feats < pr_target:
                feature_take = min(pr_target - num_fake_feats, batch.size(0))
                feature_tensor = batch[:feature_take]
                fake_features.append(
                    extract_inception_pool_features(
                        feature_tensor,
                        stats._inception_model,
                        batch_size=feat_batch,
                    ).cpu()
                )
                num_fake_feats += feature_take
            generated += batch.size(0)
            if (generated - last_logged) >= log_every or generated >= num_generated:
                LOGGER.info(
                    "cfg_mode=%s cfg_scale=%s progress: %d / %d samples (batch=%d)",
                    cfg_mode,
                    cfg_scale,
                    generated,
                    num_generated,
                    batch.size(0),
                )
                last_logged = generated
    return stats, generated, fake_features, num_fake_feats


def _normalize_output_path(path: Path | None, default_filename: str) -> Path | None:
    if path is None:
        return None
    if path.is_dir() or path.suffix == "":
        return path / default_filename
    return path


def _build_dataloader(
    dataset_name: str,
    data_path: str,
    batch_size: int,
    num_workers: int,
    allow_download: bool,
    generator: Optional[torch.Generator] = None,
) -> Tuple[DataLoader, torch.Size]:
    use_latent_preprocessing = is_latent_imagenet_dataset(dataset_name)
    transform = None if use_latent_preprocessing else BASE_IMAGE_TRANSFORM
    dataset = build_dataset(
        dataset_name,
        data_path,
        allow_download=allow_download,
        transform=transform,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
        generator=generator,
    )
    sample_shape = dataset[0][0].shape
    LOGGER.info(
        "Built dataloader for %s with %d samples (batch_size=%d, workers=%d)",
        dataset_name,
        len(dataset),
        batch_size,
        num_workers,
    )
    return loader, sample_shape


def _build_distributed_dataloaders(
    dataset_name: str,
    data_path: str,
    batch_size: int,
    num_workers: int,
    allow_download: bool,
    *,
    rank: int,
    world_size: int,
    seed: int,
) -> Tuple[DataLoader, DataLoader, torch.Size]:
    use_latent_preprocessing = is_latent_imagenet_dataset(dataset_name)
    transform = None if use_latent_preprocessing else BASE_IMAGE_TRANSFORM
    dataset = build_dataset(
        dataset_name,
        data_path,
        allow_download=allow_download,
        transform=transform,
    )

    data_sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=False,
    )
    real_sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=False,
    )
    data_sampler.set_epoch(int(seed))
    real_sampler.set_epoch(int(seed) + 1)

    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=data_sampler,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    real_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=real_sampler,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    sample_shape = dataset[0][0].shape
    LOGGER.info(
        "Built distributed dataloaders for %s with %d samples (batch_size=%d, workers=%d, rank=%d/%d)",
        dataset_name,
        len(dataset),
        batch_size,
        num_workers,
        rank,
        world_size,
    )
    return data_loader, real_loader, sample_shape


def _to_precomputed(stats: FIDStatistics) -> PrecomputedFIDStatistics:
    return PrecomputedFIDStatistics(mu=stats.mu.cpu(), sigma=stats.sigma.cpu())


def _save_stats(stats: PrecomputedFIDStatistics, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        mu=stats.mu.cpu().numpy(),
        sigma=stats.sigma.cpu().numpy(),
    )
    LOGGER.info("Saved reference statistics to %s", output_path)


def _infinite_labels(
    loader: Iterable[Tuple[torch.Tensor, torch.Tensor]],
) -> Iterator[torch.Tensor]:
    epoch = 0
    while True:
        sampler = getattr(loader, "sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
            epoch += 1
        for _, labels in loader:
            yield labels


def _collect_reference_state(
    loader: DataLoader,
    device: torch.device,
    max_samples: int,
    *,
    dataset_name: str,
    precision_recall_samples: Optional[int] = None,
    feature_batch_size: Optional[int] = None,
) -> Tuple[dict, int, List[torch.Tensor], int]:
    LOGGER.info(
        "Collecting reference stats on %s for up to %d samples (batch_size=%d, total_batches≈%d)...",
        device,
        max_samples,
        loader.batch_size,
        int(np.ceil(max_samples / float(loader.batch_size))),
    )
    stats = FIDStatistics(device)
    real_features: List[torch.Tensor] = []
    num_real_feats = 0
    pr_target = precision_recall_samples or 0
    feat_batch = feature_batch_size or loader.batch_size
    seen = 0
    with torch.no_grad():
        for images, _ in loader:
            remaining = max_samples - seen
            if remaining <= 0:
                break
            if images.size(0) > remaining:
                images = images[:remaining]
            images = images.to(device, non_blocking=True)
            if is_latent_imagenet_dataset(dataset_name):
                images = map_to_unit_interval(images)
            stats.update(images)
            if pr_target > 0 and num_real_feats < pr_target:
                feature_take = min(pr_target - num_real_feats, images.size(0))
                feature_tensor = images[:feature_take]
                real_features.append(
                    extract_inception_pool_features(
                        feature_tensor,
                        stats._inception_model,
                        batch_size=feat_batch,
                    ).cpu()
                )
                num_real_feats += feature_take
            seen += images.size(0)
            if seen % max(1024, loader.batch_size * 4) == 0:
                LOGGER.info(
                    "Reference stats progress: %d / %d samples", seen, max_samples
                )
    if seen == 0:
        raise ValueError(
            "No reference samples were collected from the provided dataset."
        )
    LOGGER.info("Accumulated %d real samples for reference statistics", seen)
    return _stats_to_state(stats), seen, real_features, num_real_feats


def _collect_reference_stats(
    loader: DataLoader,
    device: torch.device,
    max_samples: int,
    *,
    dataset_name: str,
    precision_recall_samples: Optional[int] = None,
    feature_batch_size: Optional[int] = None,
) -> Tuple[PrecomputedFIDStatistics, int, List[torch.Tensor], int]:
    state, seen, real_features, num_real_feats = _collect_reference_state(
        loader=loader,
        device=device,
        max_samples=max_samples,
        dataset_name=dataset_name,
        precision_recall_samples=precision_recall_samples,
        feature_batch_size=feature_batch_size,
    )
    mu, sigma = _mu_sigma_from_state(state)
    return (
        PrecomputedFIDStatistics(mu=mu, sigma=sigma),
        seen,
        real_features,
        num_real_feats,
    )


def _merge_feature_files(
    feature_paths: Iterable[Path],
    *,
    max_samples: Optional[int] = None,
) -> Tuple[List[torch.Tensor], int]:
    merged: List[torch.Tensor] = []
    total = 0
    for path in feature_paths:
        if not path.exists():
            raise RuntimeError(f"Missing features file {path}")
        feats = _read_features_file(path)
        if feats.size == 0:
            continue
        tensor = torch.from_numpy(feats)
        if max_samples is not None and total + tensor.size(0) > max_samples:
            tensor = tensor[: max_samples - total]
        if tensor.numel() == 0:
            break
        merged.append(tensor)
        total += tensor.size(0)
        if max_samples is not None and total >= max_samples:
            break
    return merged, total


def _create_shared_tmp_dir(
    output_dir: Path,
    *,
    is_distributed: bool,
    is_main_process: bool,
) -> Optional[Path]:
    if not is_distributed:
        return None

    shared_dir = None
    if is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        shared_dir = tempfile.mkdtemp(
            prefix="cfg_scale_metrics_dist_", dir=str(output_dir)
        )

    payload = [shared_dir]
    dist.broadcast_object_list(payload, src=0)
    if payload[0] is None:
        raise RuntimeError("Failed to broadcast distributed temporary directory.")
    return Path(payload[0])


def _build_solver(model: torch.nn.Module, args) -> Tuple[CFGModelWrapper, object]:
    cfg_model = build_cfg_model(
        model,
        cfg_scale=0.0,
        cfg_mode="fixed",
        autocast_dtype=getattr(args, "autocast_dtype", "fp16"),
    )

    velocity_model = cfg_model
    if getattr(args, "flow_mode", "vanilla") == "aleatoric":
        velocity_model = MeanVelocityWrapper(cfg_model)
    solver = ODESolver(velocity_model=velocity_model)
    return cfg_model, solver


def _sample_batch(
    cfg_model: CFGModelWrapper,
    solver,
    labels: torch.Tensor,
    sample_shape: torch.Size,
    cfg_scale: Optional[float],
    cfg_mode: str,
    device: torch.device,
    args,
    *,
    decode_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    latent_shape: Optional[Tuple[int, int, int]] = None,
    use_autoencoder: bool = False,
) -> torch.Tensor:
    cfg_model.reset_nfe_counter()

    ode_opts = getattr(args, "ode_options", {}) or {}
    ode_nfe = getattr(args, "ode_nfe", None) or ode_opts.get("nfe", 1)
    if use_autoencoder:
        if latent_shape is None or decode_fn is None:
            raise ValueError(
                "Autoencoder decoding requires latent_shape and decode_fn."
            )
        x_init = torch.randn(
            (labels.size(0), *latent_shape), dtype=torch.float32, device=device
        )
    else:
        x_init = torch.randn(
            (labels.size(0), *sample_shape), dtype=torch.float32, device=device
        )
    time_grid = build_time_grid_with_lfm(
        ode_nfe=int(ode_nfe),
        edm_schedule=getattr(args, "edm_schedule", False),
        device=device,
        use_lfm_sampler=bool(getattr(args, "use_lfm_sampler", False)),
    )

    cfg_kwargs = {"label": labels, "cfg_mode": cfg_mode}
    if cfg_scale is not None:
        cfg_kwargs["cfg_scale"] = cfg_scale
    samples = solver.sample(
        time_grid=time_grid,
        x_init=x_init,
        method=args.ode_method,
        return_intermediates=False,
        atol=ode_opts.get("atol", 1e-5),
        rtol=ode_opts.get("rtol", 1e-5),
        step_size=ode_opts.get("step_size"),
        **cfg_kwargs,
    )
    if use_autoencoder:
        decoded = decode_fn(samples)
        samples = torch.clamp((decoded + 1.0) * 0.5, min=0.0, max=1.0)
    else:
        samples = torch.clamp(samples * 0.5 + 0.5, min=0.0, max=1.0)
    return torch.floor(samples * 255.0) / 255.0


def evaluate_cfg_scales(
    model: torch.nn.Module,
    device: torch.device,
    args,
    data_loader: DataLoader,
    sample_shape: torch.Size,
    cfg_specs: Iterable[Tuple[str, Optional[float]]],
    fid_reference: PrecomputedFIDStatistics,
    num_generated: int,
    precision_recall_samples: Optional[int],
    feature_batch_size: Optional[int],
    real_features: List[torch.Tensor],
    precision_recall_k: int,
    precision_recall_row_batch: int,
    precision_recall_col_batch: int,
    precision_recall_num_gpus: int,
    decode_fn: Optional[Callable[[torch.Tensor], torch.Tensor]],
    latent_shape: Optional[Tuple[int, int, int]],
    use_autoencoder: bool,
    result_callback: Optional[Callable[[List[dict]], None]] = None,
) -> list[dict]:
    results = []
    num_real_feats = sum(feat.size(0) for feat in real_features) if real_features else 0
    for cfg_mode, scale in cfg_specs:
        stats, generated, fake_features, num_fake_feats = _run_sampling_for_scale(
            model=model,
            device=device,
            args=args,
            data_loader=data_loader,
            sample_shape=sample_shape,
            cfg_scale=scale,
            cfg_mode=cfg_mode,
            num_generated=num_generated,
            precision_recall_samples=precision_recall_samples,
            feature_batch_size=feature_batch_size,
            decode_fn=decode_fn,
            latent_shape=latent_shape,
            use_autoencoder=use_autoencoder,
        )
        if precision_recall_samples and num_fake_feats < precision_recall_samples:
            LOGGER.warning(
                "Collected precision/recall features %d/%d for cfg_mode=%s cfg_scale=%s.",
                num_fake_feats,
                precision_recall_samples,
                cfg_mode,
                scale,
            )
        fid_value = calc_fid(stats, fid_reference)
        precision = None
        recall = None
        if real_features and fake_features:
            precision, recall = _compute_precision_recall(
                real_features=real_features,
                fake_features=fake_features,
                k=precision_recall_k,
                row_batch_size=precision_recall_row_batch,
                col_batch_size=precision_recall_col_batch,
                num_gpus=precision_recall_num_gpus,
            )
        results.append(
            {
                "cfg_mode": cfg_mode,
                "cfg_scale": float(scale) if scale is not None else None,
                "fid": fid_value,
                "inception_score": stats.inception_score,
                "precision": precision,
                "recall": recall,
                "generated": generated,
                "precision_real_samples": num_real_feats,
                "precision_synthetic_samples": num_fake_feats,
            }
        )
        LOGGER.info(
            "cfg_mode=%s cfg_scale=%s -> FID: %.4f | Inception score: %.4f | "
            "precision=%s | recall=%s",
            cfg_mode,
            scale,
            fid_value,
            results[-1]["inception_score"],
            f"{precision:.4f}" if precision is not None else "N/A",
            f"{recall:.4f}" if recall is not None else "N/A",
        )
        if result_callback is not None:
            result_callback(results)
    return results


def _get_args_parser(require_defaults: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument(
        "--run_dir",
        type=Path,
        required=require_defaults,
        help="Run directory containing args.json and checkpoints.",
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoint-999.pth",
        help="Checkpoint filename inside run_dir.",
    )
    parser.add_argument(
        "--cfg_scales",
        type=float,
        nargs="*",
        default=[],
        help="List of classifier-free guidance scales to evaluate.",
    )
    parser.add_argument(
        "--include_adaptive_cfg",
        action="store_true",
        help="Include an adaptive CFG run alongside fixed scales.",
    )
    parser.add_argument(
        "--skip-fixed-cfg",
        "--skip_fixed_cfg",
        dest="skip_fixed_cfg",
        action="store_true",
        help="Skip fixed CFG sweeps and only run adaptive CFG entries.",
    )
    parser.add_argument(
        "--adaptive_cfg_scales",
        type=float,
        nargs="*",
        default=[],
        help="List of maximum CFG scales to evaluate in adaptive mode.",
    )
    parser.add_argument(
        "--fid_samples",
        type=int,
        default=10000,
        help="Number of synthetic samples per cfg scale.",
    )
    parser.add_argument(
        "--real_samples",
        type=int,
        default=50000,
        help="Number of real samples used to compute reference statistics.",
    )
    parser.add_argument(
        "--precision_recall_samples",
        type=int,
        default=None,
        help="Number of generated samples for precision/recall (defaults to fid_samples).",
    )
    parser.add_argument(
        "--precision_recall_real_samples",
        type=int,
        default=None,
        help="Number of real samples for precision/recall (defaults to real_samples).",
    )
    parser.add_argument(
        "--precision_recall_k",
        type=int,
        default=3,
        help="k for k-NN precision/recall.",
    )
    parser.add_argument(
        "--precision_recall_row_batch",
        type=int,
        default=10000,
        help="Row batch size for precision/recall computation.",
    )
    parser.add_argument(
        "--precision_recall_col_batch",
        type=int,
        default=50000,
        help="Column batch size for precision/recall computation.",
    )
    parser.add_argument(
        "--precision_recall_num_gpus",
        type=int,
        default=1,
        help="Number of GPUs used by k-NN precision/recall (1 disables multi-GPU).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for sampling and reference statistics.",
    )
    parser.add_argument(
        "--feature_batch_size",
        type=int,
        default=None,
        help="Batch size for Inception feature extraction (defaults to batch_size).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
        help="Number of dataloader workers.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Deprecated single-device flag; prefer --devices.",
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        default=None,
        help="List of devices to use (e.g., cuda:0 cuda:1). Scales are sharded across devices.",
    )
    parser.add_argument(
        "--nodes",
        type=int,
        default=None,
        help="Shorthand for using the first N local CUDA devices (e.g., --nodes 2).",
    )
    parser.add_argument(
        "--ode_method",
        type=str,
        help="Override ODE method used for sampling (e.g., heun2, dopri5).",
    )
    parser.add_argument(
        "--ode_nfe",
        type=int,
        default=None,
        help="Number of function evaluations for the time grid.",
    )
    parser.add_argument(
        "--ode_options",
        type=json.loads,
        help='JSON dict of ODE solver options (e.g., \'{"nfe":50,"atol":1e-5,"rtol":1e-5}\').',
    )
    parser.add_argument(
        "--use_lfm_sampler",
        action="store_true",
        default=None,
        help="Use a reverse-time grid for LFM checkpoints.",
    )
    parser.add_argument(
        "--use_autoencoder",
        type=lambda x: str(x).lower() in {"1", "true", "yes"},
        default=None,
        help="Decode latent samples with a pretrained autoencoder.",
    )
    parser.add_argument(
        "--pretrained_autoencoder_ckpt",
        type=str,
        default=None,
        help="Autoencoder checkpoint for latent decoding.",
    )
    parser.add_argument(
        "--latent_scale_factor",
        type=float,
        default=None,
        help="Scaling applied to latents before decoding.",
    )
    parser.add_argument(
        "--latent_channels",
        type=int,
        default=None,
        help="Latent channel count.",
    )
    parser.add_argument(
        "--latent_resolution",
        type=int,
        default=None,
        help="Latent spatial resolution.",
    )
    parser.add_argument(
        "--vae_downsample_factor",
        type=int,
        default=None,
        help="VAE downsample factor (used to infer latent resolution).",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=None,
        help="Image size (used to infer latent resolution).",
    )
    parser.add_argument(
        "--autocast_dtype",
        type=str,
        default=None,
        help="Autocast dtype for model and autoencoder (fp16/bf16/float32).",
    )
    parser.add_argument(
        "--dataset",
        choices=["cifar10", "imagenet", "imagenet_128", "imagenet_256"],
        help="Override dataset name from args.json if provided.",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        help="Override dataset root from args.json if provided.",
    )
    parser.add_argument(
        "--real_stats_path",
        type=Path,
        help="Optional .npz file with precomputed reference mu/sigma.",
    )
    parser.add_argument(
        "--save_real_stats_path",
        type=Path,
        help="Optional path to save computed reference statistics.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON path for results (defaults to run_dir/cfg_metrics.json).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--allow_download",
        action="store_true",
        help="Allow downloading datasets (disabled by default for offline runs).",
    )
    parser.add_argument(
        "--dist-url",
        "--dist_url",
        dest="dist_url",
        default="env://",
        help="URL for distributed initialization (matches torchrun defaults).",
    )
    parser.add_argument(
        "--world-size",
        "--world_size",
        dest="world_size",
        type=int,
        default=1,
        help="Total number of distributed processes (set automatically by torchrun).",
    )
    parser.add_argument(
        "--local-rank",
        "--local_rank",
        dest="local_rank",
        type=int,
        default=-1,
        help="Local process rank (set automatically when using torchrun).",
    )
    parser.add_argument(
        "--dist-on-itp", "--dist_on_itp", dest="dist_on_itp", action="store_true"
    )
    return parser


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    return parse_args_with_hydra(
        argv=argv,
        parser_builder=_get_args_parser,
        config_root=Path(__file__).parent,
        default_config_path="../configs/image/result",
        default_config_name="cfg_scale_metrics_imagenet128",
        default_job_name="cfg_scale_metrics",
        path_fields=(
            "run_dir",
            "data_path",
            "real_stats_path",
            "save_real_stats_path",
            "output",
        ),
        required_fields=("run_dir",),
    )


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    use_distributed_launch = (
        args.dist_on_itp
        or ("RANK" in os.environ and "WORLD_SIZE" in os.environ)
        or ("SLURM_PROCID" in os.environ and os.environ.get("SLURM_JOB_NAME") != "bash")
    )

    if use_distributed_launch:
        if args.device is None:
            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        device, rank, world_size, is_distributed, is_main_process = init_eval_run(
            args, logger=LOGGER
        )
    else:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        device = torch.device(
            args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        rank = 0
        world_size = 1
        is_distributed = False
        is_main_process = True

    if is_distributed and (args.devices is not None or args.nodes is not None):
        LOGGER.warning(
            "Running under torchrun/distributed launch; ignoring --devices/--nodes and using one process per GPU."
        )

    run_args = load_args(args.run_dir)
    if args.dataset:
        run_args.dataset = args.dataset
    if args.data_path:
        run_args.data_path = args.data_path
    if args.ode_method:
        run_args.ode_method = args.ode_method
    else:
        run_args.ode_method = getattr(run_args, "ode_method", "heun2")
    if args.ode_nfe is not None:
        run_args.ode_nfe = args.ode_nfe
    if args.ode_options:
        run_args.ode_options = args.ode_options
    else:
        run_args.ode_options = getattr(run_args, "ode_options", {}) or {}
    if args.use_lfm_sampler is not None:
        run_args.use_lfm_sampler = args.use_lfm_sampler
    if args.autocast_dtype:
        run_args.autocast_dtype = args.autocast_dtype

    cfg_specs = _build_cfg_specs(
        args.cfg_scales,
        args.include_adaptive_cfg,
        adaptive_cfg_scales=args.adaptive_cfg_scales,
        adaptive_cfg_scale=getattr(run_args, "cfg_scale", None),
        skip_fixed=args.skip_fixed_cfg,
    )

    feature_batch_size = args.feature_batch_size or args.batch_size
    pr_fake_target = (
        args.precision_recall_samples
        if args.precision_recall_samples is not None
        else args.fid_samples
    )
    pr_real_target = (
        args.precision_recall_real_samples
        if args.precision_recall_real_samples is not None
        else args.real_samples
    )
    collect_precision_recall = pr_fake_target > 0 and pr_real_target > 0

    output_path = (
        _normalize_output_path(args.output, "cfg_metrics.json")
        or args.run_dir / "cfg_metrics.json"
    )
    if is_main_process:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    if is_distributed:
        dist.barrier()

    shared_tmp_dir = _create_shared_tmp_dir(
        output_path.parent,
        is_distributed=is_distributed,
        is_main_process=is_main_process,
    )

    devices = args.devices
    if not is_distributed:
        if devices is None:
            if args.nodes is not None:
                if args.nodes < 1:
                    raise ValueError("--nodes must be >= 1")
                if torch.cuda.is_available():
                    available = torch.cuda.device_count()
                    if available < args.nodes:
                        LOGGER.warning(
                            "Requested %d nodes but only %d CUDA devices available; capping to %d.",
                            args.nodes,
                            available,
                            available,
                        )
                    use = min(args.nodes, available)
                    devices = [f"cuda:{i}" for i in range(use)] or ["cpu"]
                else:
                    LOGGER.warning(
                        "--nodes specified but CUDA is unavailable; falling back to CPU."
                    )
                    devices = ["cpu"]
            elif args.device:
                devices = [args.device]
            elif torch.cuda.is_available():
                devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or [
                    "cpu"
                ]
            else:
                devices = ["cpu"]
        if not torch.cuda.is_available():
            devices = ["cpu"]
        ref_device = torch.device(devices[0])
        if ref_device.type == "cuda" and not torch.cuda.is_available():
            LOGGER.warning("CUDA requested but not available; using CPU instead.")
            ref_device = torch.device("cpu")
        data_loader, sample_shape = _build_dataloader(
            dataset_name=run_args.dataset,
            data_path=run_args.data_path,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            allow_download=args.allow_download,
        )
        real_loader = data_loader
    else:
        devices = [str(device)]
        ref_device = device
        data_loader, real_loader, sample_shape = _build_distributed_dataloaders(
            dataset_name=run_args.dataset,
            data_path=run_args.data_path,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            allow_download=args.allow_download,
            rank=rank,
            world_size=world_size,
            seed=args.seed,
        )

    if is_main_process:
        LOGGER.info("Ensuring Inception weights are cached...")
        _ = get_inception_model()
        LOGGER.info("Inception weights ready.")
    if is_distributed:
        dist.barrier()

    reference_features_path = None
    if collect_precision_recall:
        reference_features_path = (
            output_path.parent
            / f"reference_features_{run_args.dataset}_{pr_real_target}.npz"
        )

    real_features: List[torch.Tensor] = []
    num_real_feats = 0
    real_features_loaded = bool(
        collect_precision_recall
        and reference_features_path is not None
        and reference_features_path.exists()
    )
    if real_features_loaded and is_main_process and reference_features_path is not None:
        feats = _read_features_file(reference_features_path)
        if feats.size > 0:
            tensor = torch.from_numpy(feats)
            if pr_real_target and tensor.size(0) > pr_real_target:
                tensor = tensor[:pr_real_target]
            real_features = [tensor]
            num_real_feats = tensor.size(0)
        LOGGER.info("Loaded reference features from %s", reference_features_path)

    fid_reference = None
    if args.real_stats_path:
        real_stats_path = _normalize_output_path(args.real_stats_path, "fid_stats.npz")
        if is_main_process:
            fid_reference = PrecomputedFIDStatistics.from_adm_reference_batch(
                real_stats_path
            )
            LOGGER.info("Loaded reference statistics from %s", real_stats_path)
        if collect_precision_recall and not real_features_loaded:
            if is_distributed:
                assert shared_tmp_dir is not None
                local_pr_target = _shard_target(pr_real_target, rank, world_size)
                if local_pr_target > 0:
                    _, _, local_real_features, _ = _collect_reference_stats(
                        loader=real_loader,
                        device=device,
                        max_samples=local_pr_target,
                        dataset_name=run_args.dataset,
                        precision_recall_samples=local_pr_target,
                        feature_batch_size=feature_batch_size,
                    )
                    local_feat_path = (
                        shared_tmp_dir / f"reference_features_rank_{rank}.features.npz"
                    )
                    _write_features_file(local_feat_path, local_real_features)
                dist.barrier()
                if is_main_process:
                    feature_paths = [
                        shared_tmp_dir
                        / f"reference_features_rank_{worker_rank}.features.npz"
                        for worker_rank in range(world_size)
                        if _shard_target(pr_real_target, worker_rank, world_size) > 0
                    ]
                    real_features, num_real_feats = _merge_feature_files(
                        feature_paths,
                        max_samples=pr_real_target,
                    )
            else:
                _, _, real_features, num_real_feats = _collect_reference_stats(
                    loader=real_loader,
                    device=ref_device,
                    max_samples=pr_real_target,
                    dataset_name=run_args.dataset,
                    precision_recall_samples=pr_real_target,
                    feature_batch_size=feature_batch_size,
                )
    else:
        if is_distributed:
            assert shared_tmp_dir is not None
            effective_pr_real_target = (
                min(pr_real_target, args.real_samples)
                if collect_precision_recall and not real_features_loaded
                else 0
            )
            local_real_target = _shard_target(args.real_samples, rank, world_size)
            local_pr_target = _shard_target(
                effective_pr_real_target,
                rank,
                world_size,
            )
            if local_real_target > 0:
                state, _, local_real_features, _ = _collect_reference_state(
                    loader=real_loader,
                    device=device,
                    max_samples=local_real_target,
                    dataset_name=run_args.dataset,
                    precision_recall_samples=local_pr_target or None,
                    feature_batch_size=feature_batch_size,
                )
                state_path = shared_tmp_dir / f"reference_stats_rank_{rank}.npz"
                _write_state_file(state, state_path)
                if local_pr_target > 0:
                    feat_path = state_path.with_suffix(".features.npz")
                    _write_features_file(feat_path, local_real_features)
            dist.barrier()
            if is_main_process:
                state_paths = [
                    shared_tmp_dir / f"reference_stats_rank_{worker_rank}.npz"
                    for worker_rank in range(world_size)
                    if _shard_target(args.real_samples, worker_rank, world_size) > 0
                ]
                states = []
                seen = 0
                for state_path in state_paths:
                    if not state_path.exists():
                        raise RuntimeError(
                            f"Missing reference state file from worker: {state_path}"
                        )
                    state = _read_state_file(state_path)
                    states.append(state)
                    seen += state["num_examples"]
                merged_state = _merge_states(states)
                mu, sigma = _mu_sigma_from_state(merged_state)
                fid_reference = PrecomputedFIDStatistics(mu=mu, sigma=sigma)
                if args.save_real_stats_path:
                    stats_path = _normalize_output_path(
                        args.save_real_stats_path, "fid_stats.npz"
                    )
                    _save_stats(fid_reference, stats_path)
                LOGGER.info("Reference stats collected from %d samples", seen)
                if effective_pr_real_target > 0:
                    feature_paths = [
                        (
                            shared_tmp_dir / f"reference_stats_rank_{worker_rank}.npz"
                        ).with_suffix(".features.npz")
                        for worker_rank in range(world_size)
                        if _shard_target(
                            effective_pr_real_target, worker_rank, world_size
                        )
                        > 0
                    ]
                    real_features, num_real_feats = _merge_feature_files(
                        feature_paths,
                        max_samples=effective_pr_real_target,
                    )
        else:
            (
                fid_reference,
                seen,
                collected_features,
                collected_num_feats,
            ) = _collect_reference_stats(
                loader=real_loader,
                device=ref_device,
                max_samples=args.real_samples,
                dataset_name=run_args.dataset,
                precision_recall_samples=pr_real_target
                if collect_precision_recall and not real_features_loaded
                else None,
                feature_batch_size=feature_batch_size,
            )
            if not real_features_loaded:
                real_features = collected_features
                num_real_feats = collected_num_feats
            if args.save_real_stats_path:
                stats_path = _normalize_output_path(
                    args.save_real_stats_path, "fid_stats.npz"
                )
                _save_stats(fid_reference, stats_path)
            LOGGER.info("Reference stats collected from %d samples", seen)

    if is_main_process and fid_reference is None:
        raise RuntimeError("Reference statistics were not initialized.")

    if (
        is_main_process
        and collect_precision_recall
        and reference_features_path is not None
        and not real_features_loaded
    ):
        _write_features_file(reference_features_path, real_features)
        LOGGER.info("Saved reference features to %s", reference_features_path)

    if is_main_process and collect_precision_recall and num_real_feats < pr_real_target:
        LOGGER.warning(
            "Collected precision/recall real features %d/%d.",
            num_real_feats,
            pr_real_target,
        )

    def _write_snapshot(current_results: List[dict]) -> None:
        _write_metrics(current_results, output_path)

    results: List[dict] = []
    if is_distributed:
        checkpoint_path = args.run_dir / args.checkpoint
        model_dataset = _resolve_model_dataset(getattr(run_args, "dataset", None))
        model, ckpt_args, _, _ = load_model(
            str(checkpoint_path),
            device,
            model_dataset,
            override_flow_mode=getattr(run_args, "flow_mode", None),
            config_overrides=vars(run_args),
        )
        model.eval()
        merged_args = argparse.Namespace(**vars(run_args))
        for key, value in vars(args).items():
            setattr(merged_args, key, value)
        use_autoencoder, decode_fn, latent_shape = prepare_autoencoder(
            args=merged_args,
            ckpt_args=ckpt_args,
            device=device,
        )
        effective_pr_fake_target = min(pr_fake_target, args.fid_samples)
        assert shared_tmp_dir is not None
        for cfg_mode, scale in cfg_specs:
            cfg_label = _format_cfg_label(cfg_mode, scale)
            local_target = _shard_target(args.fid_samples, rank, world_size)
            local_pr_target = _shard_target(
                effective_pr_fake_target if collect_precision_recall else 0,
                rank,
                world_size,
            )
            LOGGER.info(
                "Rank %d evaluating cfg_mode=%s cfg_scale=%s with %d local samples",
                rank,
                cfg_mode,
                scale,
                local_target,
            )
            if local_target > 0:
                stats, generated, fake_features, _ = _run_sampling_for_scale(
                    model=model,
                    device=device,
                    args=run_args,
                    data_loader=data_loader,
                    sample_shape=sample_shape,
                    cfg_scale=scale,
                    cfg_mode=cfg_mode,
                    num_generated=local_target,
                    precision_recall_samples=local_pr_target or None,
                    feature_batch_size=feature_batch_size,
                    decode_fn=decode_fn,
                    latent_shape=latent_shape,
                    use_autoencoder=use_autoencoder,
                )
                state = _stats_to_state(stats)
                state["num_examples"] = generated
                state_path = shared_tmp_dir / f"cfg_{cfg_label}_rank_{rank}.npz"
                _write_state_file(state, state_path)
                if collect_precision_recall and local_pr_target > 0:
                    _write_features_file(
                        state_path.with_suffix(".features.npz"), fake_features
                    )
            dist.barrier()
            if is_main_process:
                state_paths = [
                    shared_tmp_dir / f"cfg_{cfg_label}_rank_{worker_rank}.npz"
                    for worker_rank in range(world_size)
                    if _shard_target(args.fid_samples, worker_rank, world_size) > 0
                ]
                states = []
                total_generated = 0
                for state_path in state_paths:
                    if not state_path.exists():
                        raise RuntimeError(
                            f"Missing state file from worker: {state_path}"
                        )
                    state = _read_state_file(state_path)
                    states.append(state)
                    total_generated += state["num_examples"]
                merged_state = _merge_states(states)
                mu, sigma = _mu_sigma_from_state(merged_state)
                merged_stats = PrecomputedFIDStatistics(mu=mu, sigma=sigma)
                fid_value = calc_fid(merged_stats, fid_reference)
                inception_score = _inception_score_from_state(merged_state)

                fake_features = []
                num_fake_feats = 0
                if collect_precision_recall and effective_pr_fake_target > 0:
                    feature_paths = [
                        (
                            shared_tmp_dir / f"cfg_{cfg_label}_rank_{worker_rank}.npz"
                        ).with_suffix(".features.npz")
                        for worker_rank in range(world_size)
                        if _shard_target(
                            effective_pr_fake_target, worker_rank, world_size
                        )
                        > 0
                    ]
                    fake_features, num_fake_feats = _merge_feature_files(
                        feature_paths,
                        max_samples=effective_pr_fake_target,
                    )
                    if num_fake_feats < pr_fake_target:
                        LOGGER.warning(
                            "Collected precision/recall features %d/%d for cfg_mode=%s cfg_scale=%s.",
                            num_fake_feats,
                            pr_fake_target,
                            cfg_mode,
                            scale,
                        )
                precision = None
                recall = None
                if real_features and fake_features:
                    precision, recall = _compute_precision_recall(
                        real_features=real_features,
                        fake_features=fake_features,
                        k=args.precision_recall_k,
                        row_batch_size=args.precision_recall_row_batch,
                        col_batch_size=args.precision_recall_col_batch,
                        num_gpus=args.precision_recall_num_gpus,
                    )
                results.append(
                    {
                        "cfg_mode": cfg_mode,
                        "cfg_scale": float(scale) if scale is not None else None,
                        "fid": fid_value,
                        "inception_score": inception_score,
                        "precision": precision,
                        "recall": recall,
                        "generated": total_generated,
                        "precision_real_samples": num_real_feats,
                        "precision_synthetic_samples": num_fake_feats,
                    }
                )
                LOGGER.info(
                    "cfg_mode=%s cfg_scale=%s -> FID: %.4f | Inception score: %.4f | precision=%s | recall=%s (samples=%d)",
                    cfg_mode,
                    scale,
                    fid_value,
                    inception_score,
                    f"{precision:.4f}" if precision is not None else "N/A",
                    f"{recall:.4f}" if recall is not None else "N/A",
                    total_generated,
                )
                _write_snapshot(results)
            dist.barrier()
    else:
        devices = [str(d) for d in devices]
        if len(devices) == 1:
            checkpoint_path = args.run_dir / args.checkpoint
            model_dataset = _resolve_model_dataset(getattr(run_args, "dataset", None))
            model, ckpt_args, _, _ = load_model(
                str(checkpoint_path),
                ref_device,
                model_dataset,
                override_flow_mode=getattr(run_args, "flow_mode", None),
                config_overrides=vars(run_args),
            )
            model.eval()
            merged_args = argparse.Namespace(**vars(run_args))
            for key, value in vars(args).items():
                setattr(merged_args, key, value)
            use_autoencoder, decode_fn, latent_shape = prepare_autoencoder(
                args=merged_args, ckpt_args=ckpt_args, device=ref_device
            )
            results = evaluate_cfg_scales(
                model=model,
                device=ref_device,
                args=run_args,
                data_loader=data_loader,
                sample_shape=sample_shape,
                cfg_specs=cfg_specs,
                fid_reference=fid_reference,
                num_generated=args.fid_samples,
                precision_recall_samples=pr_fake_target
                if collect_precision_recall
                else None,
                feature_batch_size=feature_batch_size,
                real_features=real_features,
                precision_recall_k=args.precision_recall_k,
                precision_recall_row_batch=args.precision_recall_row_batch,
                precision_recall_col_batch=args.precision_recall_col_batch,
                precision_recall_num_gpus=args.precision_recall_num_gpus,
                decode_fn=decode_fn,
                latent_shape=latent_shape,
                use_autoencoder=use_autoencoder,
                result_callback=_write_snapshot,
            )
        else:
            ctx = get_context("spawn")
            worker_num_workers = 0
            for cfg_mode, scale in cfg_specs:
                cfg_label = _format_cfg_label(cfg_mode, scale)
                LOGGER.info(
                    "Evaluating cfg_mode=%s cfg_scale=%s across devices %s",
                    cfg_mode,
                    scale,
                    devices,
                )
                per_worker = int(np.ceil(args.fid_samples / float(len(devices))))
                pr_per_worker = (
                    int(np.ceil(pr_fake_target / float(len(devices))))
                    if collect_precision_recall
                    else 0
                )
                processes = []
                tmp_dir = Path(tempfile.mkdtemp(prefix="cfg_stats_"))
                for worker_rank, dev in enumerate(devices):
                    state_path = (
                        tmp_dir / f"cfg_{cfg_label}_dev_{dev.replace(':', '_')}.npz"
                    )
                    err_path = state_path.with_suffix(".err")
                    feat_path = (
                        state_path.with_suffix(".features.npz")
                        if collect_precision_recall
                        else None
                    )
                    p = ctx.Process(
                        target=_worker_entry_for_scale,
                        args=(
                            dev,
                            scale,
                            cfg_mode,
                            tuple(sample_shape),
                            worker_rank,
                            vars(run_args),
                            vars(args),
                            per_worker,
                            pr_per_worker,
                            feature_batch_size,
                            worker_num_workers,
                            state_path,
                            err_path,
                            feat_path,
                        ),
                    )
                    p.start()
                    processes.append((p, state_path, err_path, feat_path, dev))

                states = []
                total_generated = 0
                fake_features: List[torch.Tensor] = []
                num_fake_feats = 0
                for p, state_path, err_path, feat_path, dev in processes:
                    p.join()
                    if err_path.exists():
                        raise RuntimeError(
                            f"Worker on {dev} failed:\n{err_path.read_text()}"
                        )
                    if not state_path.exists():
                        raise RuntimeError(f"Missing state file from worker {dev}")
                    state = _read_state_file(state_path)
                    LOGGER.info(
                        "Worker %s finished cfg_mode=%s cfg_scale=%s with %d samples",
                        dev,
                        cfg_mode,
                        scale,
                        state["num_examples"],
                    )
                    total_generated += state["num_examples"]
                    states.append(state)

                merged_state = _merge_states(states)
                mu, sigma = _mu_sigma_from_state(merged_state)
                merged_stats = PrecomputedFIDStatistics(mu=mu, sigma=sigma)
                fid_value = calc_fid(merged_stats, fid_reference)
                inception_score = _inception_score_from_state(merged_state)
                if collect_precision_recall:
                    for _, _, _, feat_path, _ in processes:
                        if feat_path is None or not feat_path.exists():
                            continue
                        feats = _read_features_file(feat_path)
                        if feats.size == 0:
                            continue
                        fake_features.append(torch.from_numpy(feats))
                    num_fake_feats = sum(feat.size(0) for feat in fake_features)
                    if num_fake_feats > pr_fake_target:
                        trimmed = torch.cat(fake_features, dim=0)[:pr_fake_target]
                        fake_features = [trimmed]
                        num_fake_feats = trimmed.size(0)
                    if num_fake_feats < pr_fake_target:
                        LOGGER.warning(
                            "Collected precision/recall features %d/%d for cfg_mode=%s cfg_scale=%s.",
                            num_fake_feats,
                            pr_fake_target,
                            cfg_mode,
                            scale,
                        )
                precision = None
                recall = None
                if real_features and fake_features:
                    precision, recall = _compute_precision_recall(
                        real_features=real_features,
                        fake_features=fake_features,
                        k=args.precision_recall_k,
                        row_batch_size=args.precision_recall_row_batch,
                        col_batch_size=args.precision_recall_col_batch,
                        num_gpus=args.precision_recall_num_gpus,
                    )
                results.append(
                    {
                        "cfg_mode": cfg_mode,
                        "cfg_scale": float(scale) if scale is not None else None,
                        "fid": fid_value,
                        "inception_score": inception_score,
                        "precision": precision,
                        "recall": recall,
                        "generated": total_generated,
                        "precision_real_samples": num_real_feats,
                        "precision_synthetic_samples": num_fake_feats,
                    }
                )
                LOGGER.info(
                    "cfg_mode=%s cfg_scale=%s -> FID: %.4f | Inception score: %.4f | precision=%s | recall=%s (samples=%d)",
                    cfg_mode,
                    scale,
                    fid_value,
                    inception_score,
                    f"{precision:.4f}" if precision is not None else "N/A",
                    f"{recall:.4f}" if recall is not None else "N/A",
                    total_generated,
                )
                _write_snapshot(results)

    if is_distributed:
        dist.barrier()
    if not is_main_process:
        return

    results, fixed_results, adaptive_results = _write_metrics(results, output_path)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x_fixed = [r["cfg_scale"] for r in fixed_results if r["cfg_scale"] is not None]
    x_adaptive = [
        r["cfg_scale"] for r in adaptive_results if r["cfg_scale"] is not None
    ]
    x_ticks = sorted(set(x_fixed + x_adaptive))
    fid_fixed = [r["fid"] for r in fixed_results]
    fid_adaptive = [r["fid"] for r in adaptive_results]
    is_fixed = [r["inception_score"] for r in fixed_results]
    is_adaptive = [r["inception_score"] for r in adaptive_results]
    prec_fixed = [
        r["precision"] if r.get("precision") is not None else np.nan
        for r in fixed_results
    ]
    prec_adaptive = [
        r["precision"] if r.get("precision") is not None else np.nan
        for r in adaptive_results
    ]
    rec_fixed = [
        r["recall"] if r.get("recall") is not None else np.nan for r in fixed_results
    ]
    rec_adaptive = [
        r["recall"] if r.get("recall") is not None else np.nan for r in adaptive_results
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    axes = axes.flatten()
    axes[0].plot(x_fixed, fid_fixed, marker="o", color="C0", label="fixed")
    if adaptive_results:
        axes[0].plot(
            x_adaptive,
            fid_adaptive,
            marker="s",
            color="C3",
            linestyle="--",
            label="adaptive",
        )
    axes[0].set_title("FID")
    axes[0].set_ylabel("Score")
    axes[1].plot(x_fixed, is_fixed, marker="o", color="C0", label="fixed")
    if adaptive_results:
        axes[1].plot(
            x_adaptive,
            is_adaptive,
            marker="s",
            color="C3",
            linestyle="--",
            label="adaptive",
        )
    axes[1].set_title("Inception Score")
    axes[2].plot(x_fixed, prec_fixed, marker="o", color="C0", label="fixed")
    if adaptive_results:
        axes[2].plot(
            x_adaptive,
            prec_adaptive,
            marker="s",
            color="C3",
            linestyle="--",
            label="adaptive",
        )
    axes[2].set_title("Precision")
    axes[2].set_ylabel("Score")
    axes[3].plot(x_fixed, rec_fixed, marker="o", color="C0", label="fixed")
    if adaptive_results:
        axes[3].plot(
            x_adaptive,
            rec_adaptive,
            marker="s",
            color="C3",
            linestyle="--",
            label="adaptive",
        )
    axes[3].set_title("Recall")
    for ax in axes:
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([f"{tick:g}" for tick in x_ticks], rotation=45, ha="right")
        ax.grid(True, linewidth=0.3, alpha=0.6)
        if adaptive_results:
            ax.legend()
    fig.tight_layout()
    plot_path = output_path.with_suffix(".png")
    fig.savefig(plot_path, dpi=200)
    LOGGER.info("Saved plot to %s", plot_path)
    if shared_tmp_dir is not None:
        shutil.rmtree(shared_tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
