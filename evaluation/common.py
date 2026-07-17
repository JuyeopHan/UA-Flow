"""Shared utilities for evaluation scripts."""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import (
    Callable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TYPE_CHECKING,
    Union,
)

import numpy as np

import torch
import torch.distributed as dist
import torch.nn.functional as F
from diffusers import AutoencoderKL

from flow_matching.solver.covariance_kernels import (
    Heun2CovarianceTerms,
    estimate_covariance_term_monte_carlo_from_mean_fn,
    estimate_heun2_covariance_terms_random_probes_from_mean_fns,
    estimate_covariance_term_random_probes_from_mean_fn,
)
from flow_matching.utils import (
    autocast_context,
    compute_aleatoric_uncertainty,
    MeanVelocityWrapper,
    propagate_variance_euler,
    propagate_variance_heun2,
)
from models.ema import EMA
from models.latent_dit_wrapper import _prepare_state_dict, LatentDiTWrapper
from models.model_configs import instantiate_model
from scipy import linalg
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import inception_v3, Inception_V3_Weights
from torchvision.transforms.v2 import Compose, ToDtype, ToImage
from torchvision.utils import save_image
from training import distributed_mode
from training.data_transform import center_crop_arr
from training.edm_time_discretization import get_time_discretization

from evaluation.autocast_helpers import resolve_autocast_dtype
from evaluation.metric.fid_statistics import get_covariance, PrecomputedFIDStatistics

from evaluation.metric import calc_fid, FIDStatistics, knn_precision_recall_features


LOGGER = logging.getLogger(__name__)


COMPONENT_ORDER: Tuple[str, ...] = ("aleatoric",)
BASE_IMAGE_TRANSFORM = Compose([ToImage(), ToDtype(torch.float32, scale=True)])
LATENT_IMAGENET_DATASETS = {"imagenet_128", "imagenet_256"}
INCEPTION_RESIZE = 342
INCEPTION_CROP = 299
INCEPTION_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
INCEPTION_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _extract_label_embedding_size(
    state_dict: Mapping[str, object],
) -> Optional[int]:
    for key, value in state_dict.items():
        if not key.endswith("y_embedder.embedding_table.weight"):
            continue
        if torch.is_tensor(value):
            return int(value.shape[0])
    return None


def _align_latent_dit_args(
    ckpt_args: argparse.Namespace,
    state_dict: Mapping[str, object],
    *,
    flow_mode: Optional[str],
) -> None:
    cleaned = _prepare_state_dict(state_dict)
    if flow_mode == "aleatoric":
        has_sigma_head = any(k.startswith("log_sigma_head.") for k in cleaned)
        if has_sigma_head and not getattr(ckpt_args, "use_separate_sigma_head", False):
            LOGGER.info(
                "Detected separate sigma head in checkpoint; enabling use_separate_sigma_head."
            )
            ckpt_args.use_separate_sigma_head = True

    num_classes = int(getattr(ckpt_args, "num_classes", 1000))
    label_dropout = float(getattr(ckpt_args, "label_dropout", 0.0))
    embed_size = _extract_label_embedding_size(cleaned)
    if embed_size is None:
        return

    expected = num_classes + (1 if label_dropout > 0 else 0)
    if embed_size == expected:
        return
    if embed_size == num_classes + 1 and label_dropout <= 0:
        LOGGER.info(
            "Checkpoint has %d label embeddings; enabling cfg embedding for load.",
            embed_size,
        )
        ckpt_args.label_dropout = 1e-8
        return
    if embed_size == num_classes and label_dropout > 0:
        LOGGER.warning(
            "Checkpoint has %d label embeddings; disabling label_dropout for load.",
            embed_size,
        )
        ckpt_args.label_dropout = 0.0
        return

    adjusted_num_classes = embed_size - (1 if label_dropout > 0 else 0)
    if adjusted_num_classes <= 0:
        adjusted_num_classes = embed_size
        ckpt_args.label_dropout = 0.0
    if adjusted_num_classes != num_classes:
        LOGGER.warning(
            "Adjusting num_classes from %d to %d to match checkpoint labels.",
            num_classes,
            adjusted_num_classes,
        )
        ckpt_args.num_classes = adjusted_num_classes


def _strip_module_prefix(
    state_dict: Mapping[str, object],
) -> Mapping[str, object]:
    if not any(k.startswith("module.") for k in state_dict):
        return state_dict
    return {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }


def _sync_ema_shadow_params(model: EMA) -> None:
    params = [p for p in model.model.parameters() if p.requires_grad]
    if len(params) != len(model.shadow_params):
        LOGGER.warning(
            "EMA shadow params count (%d) does not match trainable params (%d).",
            len(model.shadow_params),
            len(params),
        )
        return
    for shadow, param in zip(model.shadow_params, params):
        shadow.data.copy_(param.data)


def load_model(
    checkpoint_path: str,
    device: torch.device,
    dataset_name: Optional[str],
    override_flow_mode: Optional[str],
    *,
    config_overrides: Optional[Union[argparse.Namespace, Mapping[str, object]]] = None,
) -> tuple[torch.nn.Module, argparse.Namespace, str, str]:
    """Restore a trained flow-matching model along with its metadata."""

    torch.serialization.add_safe_globals([argparse.Namespace])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_args_raw = (
        checkpoint["args"]
        if isinstance(checkpoint, dict) and "args" in checkpoint
        else None
    )
    if isinstance(config_overrides, Mapping):
        config_overrides = argparse.Namespace(**config_overrides)
    if ckpt_args_raw is None:
        if config_overrides is None:
            raise ValueError(
                "Checkpoint does not contain serialized arguments; provide config_overrides to load."
            )
        ckpt_args = argparse.Namespace(**vars(config_overrides))
    else:
        ckpt_args = argparse.Namespace(**vars(ckpt_args_raw))
        if config_overrides is not None:
            for key, value in vars(config_overrides).items():
                setattr(ckpt_args, key, value)
    ckpt_args = apply_default_model_args(ckpt_args)
    init_from_vanilla = getattr(ckpt_args, "init_from_vanilla", None)
    if isinstance(init_from_vanilla, (str, Path)):
        init_path = Path(init_from_vanilla)
        if not init_path.exists():
            LOGGER.warning(
                "init_from_vanilla checkpoint %s not found; skipping vanilla init.",
                init_path,
            )
            ckpt_args.init_from_vanilla = None

    dataset = dataset_name or getattr(ckpt_args, "dataset", None)
    if dataset is None:
        raise ValueError(
            "Dataset must be specified via --dataset or config_overrides when checkpoint metadata is missing."
        )

    ckpt_flow_mode = getattr(ckpt_args, "flow_mode", None)
    flow_mode = override_flow_mode or ckpt_flow_mode
    state_dict = (
        checkpoint["model"]
        if isinstance(checkpoint, dict) and "model" in checkpoint
        else checkpoint
    )

    def _has_ema_state(raw_state) -> bool:
        if not isinstance(raw_state, Mapping):
            return False
        keys = raw_state.keys()
        return any(k.startswith("shadow_params") or k == "num_updates" for k in keys)

    if getattr(ckpt_args, "use_ema", False) and not _has_ema_state(state_dict):
        raise ValueError(
            "EMA requested but checkpoint lacks EMA buffers; cannot proceed without EMA."
        )

    def _load_state(model, raw_state):
        if isinstance(model, EMA):
            state = _strip_module_prefix(raw_state)
            try:
                model.load_state_dict(state, strict=True)
            except RuntimeError as exc:
                LOGGER.warning(
                    "Strict EMA load failed (%s); retrying with strict=False.", exc
                )
                try:
                    model.load_state_dict(state, strict=False)
                except RuntimeError as fallback_exc:
                    LOGGER.warning(
                        "EMA load failed (%s); loading into base model.",
                        fallback_exc,
                    )
                    cleaned = _prepare_state_dict(raw_state, model=model.model)
                    model.model.load_state_dict(cleaned, strict=False)
                    _sync_ema_shadow_params(model)
            return

        cleaned = _prepare_state_dict(raw_state, model=model)
        try:
            model.load_state_dict(cleaned, strict=True)
        except RuntimeError as exc:
            LOGGER.warning("Strict load failed (%s); retrying with strict=False.", exc)
            model.load_state_dict(cleaned, strict=False)

    # Latent DiT checkpoints
    if hasattr(ckpt_args, "model_type"):
        _align_latent_dit_args(ckpt_args, state_dict, flow_mode=flow_mode)
        latent_resolution = getattr(
            ckpt_args,
            "latent_resolution",
            int(getattr(ckpt_args, "image_size", 256))
            // int(getattr(ckpt_args, "vae_downsample_factor", 8)),
        )
        latent_channels = int(getattr(ckpt_args, "latent_channels", 4))
        num_classes = int(getattr(ckpt_args, "num_classes", 1000))
        label_dropout = float(getattr(ckpt_args, "label_dropout", 0.0))
        flow_kwargs = {
            "min_log_sigma": getattr(ckpt_args, "min_log_sigma", -7.0),
            "max_log_sigma": getattr(ckpt_args, "max_log_sigma", 5.0),
        }
        model = LatentDiTWrapper(
            model_type=getattr(ckpt_args, "model_type"),
            img_resolution=latent_resolution,
            in_channels=latent_channels,
            num_classes=num_classes,
            label_dropout=label_dropout,
            flow_mode=flow_mode,
            min_log_sigma=flow_kwargs["min_log_sigma"],
            max_log_sigma=flow_kwargs["max_log_sigma"],
            init_from_vanilla=getattr(ckpt_args, "init_from_vanilla", None),
            use_separate_sigma_head=getattr(
                ckpt_args, "use_separate_sigma_head", False
            ),
        )
        _load_state(model, state_dict)
        model.to(device)
        model.eval()
        model.train(False)
        return model, ckpt_args, dataset, flow_mode

    flow_kwargs = None
    if flow_mode == "aleatoric":
        use_separate_sigma_head = getattr(ckpt_args, "use_separate_sigma_head", False)
        if not use_separate_sigma_head:
            use_separate_sigma_head = bool(
                getattr(ckpt_args, "init_from_vanilla", None)
            )
        flow_kwargs = {
            "min_log_sigma": getattr(ckpt_args, "min_log_sigma", -7.0),
            "max_log_sigma": getattr(ckpt_args, "max_log_sigma", 5.0),
            "use_separate_sigma_head": use_separate_sigma_head,
        }

    model = instantiate_model(
        architechture=dataset,
        use_ema=getattr(ckpt_args, "use_ema", False),
        flow_mode=flow_mode or "vanilla",
        flow_kwargs=flow_kwargs,
    )

    _load_state(model, state_dict)
    model.to(device)
    model.eval()
    model.train(False)
    return model, ckpt_args, dataset, flow_mode


def _coerce_path_fields(args: argparse.Namespace, fields: Sequence[str]) -> None:
    for name in fields:
        value = getattr(args, name, None)
        if value is not None and not isinstance(value, Path):
            setattr(args, name, Path(value))


def _validate_required_fields(
    args: argparse.Namespace, required_fields: Sequence[str]
) -> None:
    missing = [field for field in required_fields if not getattr(args, field, None)]
    if missing:
        raise ValueError(f"Missing required arguments: {', '.join(missing)}")


def parse_args_with_hydra(
    *,
    argv: Optional[Sequence[str]],
    parser_builder: Callable[[bool], argparse.ArgumentParser],
    config_root: Path,
    default_config_path: str,
    default_config_name: str,
    default_job_name: str,
    path_fields: Sequence[str],
    required_fields: Sequence[str],
) -> argparse.Namespace:
    """Compose Hydra config, then merge into argparse defaults."""
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument(
        "--use-hydra",
        action="store_true",
        help=(
            "Compose evaluation config with Hydra before handing off to argparse. "
            "Overrides after this flag follow Hydra dotlist semantics."
        ),
    )
    bootstrap.add_argument(
        "--use_hydra",
        action="store_true",
        dest="use_hydra",
        help=argparse.SUPPRESS,
    )
    bootstrap.add_argument(
        "--config-path",
        default=default_config_path,
        help="Directory (relative to the caller) that holds Hydra config files.",
    )
    bootstrap.add_argument(
        "--config_path",
        dest="config_path",
        default=default_config_path,
        help=argparse.SUPPRESS,
    )
    bootstrap.add_argument(
        "--config-name",
        default=default_config_name,
        help="Hydra config name (YAML file without extension).",
    )
    bootstrap.add_argument(
        "--config_name",
        dest="config_name",
        default=default_config_name,
        help=argparse.SUPPRESS,
    )
    bootstrap.add_argument(
        "--job-name",
        default=default_job_name,
        help="Optional job name forwarded to Hydra's initialization.",
    )
    bootstrap_args, bootstrap_overrides = bootstrap.parse_known_args(argv)

    parser = parser_builder(require_defaults=not bootstrap_args.use_hydra)
    parser.add_argument("-h", "--help", action="help", default=argparse.SUPPRESS)
    if not bootstrap_args.use_hydra:
        args = parser.parse_args(argv)
        _coerce_path_fields(args, path_fields)
        return args

    try:
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
    except ImportError as exc:  # pragma: no cover - user environment guard
        raise ImportError(
            "Hydra is required when --use-hydra is set. Install hydra-core or drop the flag."
        ) from exc

    default_args = parser.parse_args([])
    cli_args, hydra_overrides = parser.parse_known_args(bootstrap_overrides)
    config_dir = (config_root / bootstrap_args.config_path).resolve()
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

    args = argparse.Namespace(**OmegaConf.to_container(merged_cfg, resolve=True))
    _coerce_path_fields(args, path_fields)
    _validate_required_fields(args, required_fields)
    return args


def is_latent_imagenet_dataset(dataset_name: str) -> bool:
    return dataset_name in LATENT_IMAGENET_DATASETS


def resolve_imagenet_size(
    dataset_name: str, image_size: Optional[int] = None
) -> Optional[int]:
    if dataset_name in LATENT_IMAGENET_DATASETS:
        return int(dataset_name.split("_", maxsplit=1)[1])
    return image_size


def build_latent_imagenet_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Lambda(partial(center_crop_arr, image_size=image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )


def build_dataset(
    dataset_name: str,
    data_path: str,
    *,
    allow_download: bool,
    image_size: Optional[int] = None,
    transform: Optional[Callable] = None,
) -> torch.utils.data.Dataset:
    """Create an evaluation dataset with ImageNet variant support."""
    if is_latent_imagenet_dataset(dataset_name):
        resolved_size = resolve_imagenet_size(dataset_name, image_size)
        if resolved_size is None:
            raise ValueError(f"Image size is required for dataset '{dataset_name}'.")
        transform = transform or build_latent_imagenet_transform(resolved_size)
        return datasets.ImageNet(data_path, split="train", transform=transform)
    if dataset_name == "imagenet":
        transform = transform or BASE_IMAGE_TRANSFORM
        return datasets.ImageFolder(data_path, transform=transform)
    if dataset_name == "cifar10":
        return datasets.CIFAR10(
            root=data_path,
            train=True,
            download=allow_download,
            transform=transform or BASE_IMAGE_TRANSFORM,
        )
    raise ValueError(f"Unsupported dataset {dataset_name}.")


def load_args(run_dir: Path) -> SimpleNamespace:
    args_path = run_dir / "args.json"
    if not args_path.exists():
        raise FileNotFoundError(f"args.json not found in {run_dir}")
    with args_path.open() as handle:
        args_dict = json.load(handle)
    return SimpleNamespace(**args_dict)


def _hydrate_aleatoric_flags(args: SimpleNamespace, checkpoint: dict) -> None:
    """Ensure aleatoric architectural flags match the checkpoint metadata."""

    ckpt_args = checkpoint.get("args")
    if ckpt_args is None:
        return

    if getattr(args, "init_from_vanilla", None):
        return

    if getattr(ckpt_args, "use_separate_sigma_head", False):
        args.use_separate_sigma_head = True


def apply_default_model_args(args: argparse.Namespace) -> argparse.Namespace:
    """Fill missing model-related attributes with safe defaults for loading/eval."""

    defaults = {
        "use_ema": True,
        "flow_mode": "vanilla",
        "min_log_sigma": -7.0,
        "max_log_sigma": 5.0,
        "use_separate_sigma_head": False,
        "init_from_vanilla": None,
        "autocast_dtype": "fp16",
        "vae_downsample_factor": 8,
        "num_classes": 1000,
        "label_dropout": 0.0,
        "cfg_scale": 0.0,
    }
    for key, value in defaults.items():
        if not hasattr(args, key):
            setattr(args, key, value)
    return args


def _unwrap_eval_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the base model after removing DDP or EMA wrappers."""

    module = model.module if isinstance(model, DistributedDataParallel) else model
    return getattr(module, "model", module)


def infer_num_classes(model: torch.nn.Module) -> Optional[int]:
    """Infer the number of classes if the model exposes conditional embeddings."""

    base = _unwrap_eval_model(model)
    num_classes = getattr(base, "num_classes", None)
    if num_classes is None:
        backbone = getattr(base, "backbone", None)
        if backbone is not None:
            num_classes = getattr(backbone, "num_classes", None)
    if num_classes is None:
        return None
    try:
        num_classes = int(num_classes)
    except (TypeError, ValueError):
        return None
    return num_classes if num_classes > 0 else None


def is_conditional_model(model: torch.nn.Module) -> bool:
    """Return True if the model appears to be class-conditional."""

    return infer_num_classes(model) is not None


def load_model_from_checkpoint(
    args: SimpleNamespace, checkpoint_path: Path
) -> torch.nn.Module:
    flow_mode = getattr(args, "flow_mode", "vanilla")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    _hydrate_aleatoric_flags(args, checkpoint)
    args = apply_default_model_args(args)

    flow_kwargs = None
    if flow_mode == "aleatoric":
        use_separate_sigma_head = getattr(args, "use_separate_sigma_head", False)
        if not use_separate_sigma_head:
            use_separate_sigma_head = bool(getattr(args, "init_from_vanilla", None))
        flow_kwargs = {
            "min_log_sigma": args.min_log_sigma,
            "max_log_sigma": args.max_log_sigma,
            "use_separate_sigma_head": use_separate_sigma_head,
        }

    model = instantiate_model(
        architechture=args.dataset,
        use_ema=args.use_ema,
        flow_mode=flow_mode,
        flow_kwargs=flow_kwargs,
    )
    state_dict = checkpoint.get("model", checkpoint)
    model.load_state_dict(state_dict)
    return model


def load_autoencoder(
    checkpoint: str | Path,
    device: torch.device,
    *,
    autocast_dtype: str = "fp16",
) -> AutoencoderKL:
    """Load a pretrained autoencoder for decoding latents."""

    autoencoder = AutoencoderKL.from_pretrained(str(checkpoint)).to(device)
    autoencoder.eval()
    for param in autoencoder.parameters():
        param.requires_grad = False

    # Warm-up autocast dtype validation
    with autocast_context(device, dtype=autocast_dtype):
        _ = autoencoder.config
    return autoencoder


def build_decode_fn(
    autoencoder: AutoencoderKL,
    *,
    scale_factor: float,
    autocast_dtype: str = "fp16",
) -> Callable[[torch.Tensor], torch.Tensor]:
    autoencoder_device = next(autoencoder.parameters()).device

    def decode(latents: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            scaled = latents / scale_factor
            if scaled.device != autoencoder_device:
                scaled = scaled.to(autoencoder_device)
            dtype = autocast_dtype if autoencoder_device.type == "cuda" else "none"
            with autocast_context(autoencoder_device, dtype=dtype):
                decoded = autoencoder.decode(scaled).sample
        return decoded.clamp(-1.0, 1.0)

    return decode


def resolve_autoencoder_settings(
    args: argparse.Namespace, ckpt_args: argparse.Namespace
) -> Tuple[bool, Optional[Tuple[int, int, int]], Optional[float], Optional[str], str]:
    use_autoencoder = bool(
        getattr(args, "use_autoencoder", False)
        or getattr(ckpt_args, "model_type", None) is not None
        or getattr(ckpt_args, "latent_scale_factor", None) is not None
    )
    if not use_autoencoder:
        return False, None, None, None, "fp16"

    latent_scale = (
        getattr(args, "latent_scale_factor", None)
        or getattr(ckpt_args, "latent_scale_factor", None)
        or 0.18215
    )
    latent_channels = (
        getattr(args, "latent_channels", None)
        or getattr(ckpt_args, "latent_channels", None)
        or 4
    )
    latent_resolution = getattr(args, "latent_resolution", None) or getattr(
        ckpt_args, "latent_resolution", None
    )
    if latent_resolution is None:
        image_size = getattr(args, "image_size", None) or getattr(
            ckpt_args, "image_size", None
        )
        vae_downsample = getattr(args, "vae_downsample_factor", None) or getattr(
            ckpt_args, "vae_downsample_factor", None
        )
        if image_size is not None and vae_downsample is not None:
            latent_resolution = int(image_size) // int(vae_downsample)
    if latent_resolution is None:
        raise ValueError(
            "latent_resolution must be set when using autoencoder decoding."
        )
    autoencoder_ckpt = getattr(args, "pretrained_autoencoder_ckpt", None) or getattr(
        ckpt_args, "pretrained_autoencoder_ckpt", None
    )
    if autoencoder_ckpt is None:
        raise ValueError(
            "pretrained_autoencoder_ckpt must be set when using autoencoder decoding."
        )
    autocast_dtype = resolve_autocast_dtype(
        getattr(args, "autocast_dtype", None), ckpt_args
    )
    latent_shape = (
        int(latent_channels),
        int(latent_resolution),
        int(latent_resolution),
    )
    return (
        True,
        latent_shape,
        float(latent_scale),
        str(autoencoder_ckpt),
        autocast_dtype,
    )


def prepare_autoencoder(
    *,
    args: argparse.Namespace,
    ckpt_args: argparse.Namespace,
    device: torch.device,
) -> Tuple[
    bool,
    Optional[Callable[[torch.Tensor], torch.Tensor]],
    Optional[Tuple[int, int, int]],
]:
    (
        use_autoencoder,
        latent_shape,
        latent_scale,
        autoencoder_ckpt,
        autocast_dtype,
    ) = resolve_autoencoder_settings(args, ckpt_args)
    if not use_autoencoder:
        return False, None, None
    autoencoder = load_autoencoder(
        autoencoder_ckpt, device, autocast_dtype=autocast_dtype
    )
    decode_fn = build_decode_fn(
        autoencoder, scale_factor=float(latent_scale), autocast_dtype=autocast_dtype
    )
    return True, decode_fn, latent_shape


def build_time_grid(
    ode_nfe: int,
    edm_schedule: bool,
    device: torch.device,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Construct a monotone time grid for ODE sampling."""
    if edm_schedule:
        grid = get_time_discretization(ode_nfe)
    else:
        grid = torch.linspace(0.0, 1.0, ode_nfe + 1, dtype=dtype)
    return grid.to(device=device, dtype=dtype)


def prepare_dataset(
    dataset_name: str,
    data_path: str,
    *,
    allow_download: bool,
    batch_size: int,
    num_workers: int,
    shuffle: bool = True,
    drop_last: bool = False,
    transform: Optional[Callable] = None,
    image_size: Optional[int] = None,
) -> DataLoader:
    """Create a DataLoader for CIFAR-10 or ImageNet variants using default transforms."""
    dataset = build_dataset(
        dataset_name,
        data_path,
        allow_download=allow_download,
        image_size=image_size,
        transform=transform,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
    )


def collect_real_samples(
    loader: DataLoader,
    num_samples: int,
    device: torch.device,
    *,
    map_to_unit: bool,
) -> torch.Tensor:
    chunks: List[torch.Tensor] = []
    total = 0
    data_iter = iter(loader)
    while total < num_samples:
        try:
            samples, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            samples, _ = next(data_iter)
        take = min(samples.size(0), num_samples - total)
        samples = samples[:take].to(device, non_blocking=True)
        if map_to_unit:
            samples = map_to_unit_interval(samples)
        chunks.append(samples.cpu())
        total += take
    return torch.cat(chunks, dim=0)


def maybe_map_to_unit_interval(images: torch.Tensor, dataset_name: str) -> torch.Tensor:
    if is_latent_imagenet_dataset(dataset_name):
        return map_to_unit_interval(images)
    return images


class UnitIntervalDataset(torch.utils.data.Dataset):
    """Wrap a dataset to map normalized images back to [0, 1]."""

    def __init__(self, dataset: torch.utils.data.Dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        sample = self.dataset[index]
        if isinstance(sample, (tuple, list)) and len(sample) >= 2:
            image, label = sample[0], sample[1]
            return map_to_unit_interval(image), label
        return map_to_unit_interval(sample)

    def __getattr__(self, name: str):
        return getattr(self.dataset, name)


def preprocess_for_inception(images: torch.Tensor) -> torch.Tensor:
    """Resize/crop/normalize so tensors match the Inception-V3 training recipe."""
    needs_batch_dim = images.dim() == 3
    if needs_batch_dim:
        images = images.unsqueeze(0)
    images = images.to(dtype=torch.float32)
    resized = F.interpolate(
        images,
        size=(INCEPTION_RESIZE, INCEPTION_RESIZE),
        mode="bilinear",
        align_corners=False,
    )
    if INCEPTION_RESIZE != INCEPTION_CROP:
        delta = INCEPTION_RESIZE - INCEPTION_CROP
        offset = delta // 2
        resized = resized[
            :, :, offset : offset + INCEPTION_CROP, offset : offset + INCEPTION_CROP
        ]
    mean = INCEPTION_MEAN.to(device=resized.device, dtype=resized.dtype)
    std = INCEPTION_STD.to(device=resized.device, dtype=resized.dtype)
    normalized = (resized - mean) / std
    return normalized if not needs_batch_dim else normalized.squeeze(0)


def map_to_unit_interval(samples: torch.Tensor) -> torch.Tensor:
    """Clamp model outputs in [-1, 1] into [0, 1] for metrics and saving."""

    return (samples.clamp(-1.0, 1.0) + 1.0) * 0.5


def json_safe(value):
    """Convert nested containers to JSON-serializable structures."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return value


def to_inception_uint8(images: torch.Tensor) -> torch.Tensor:
    """Convert float images in [0, 1] to uint8 for the metric Inception model."""
    images = images.to(dtype=torch.float32).clamp(0.0, 1.0)
    return (255 * images).to(torch.uint8)


def inception_score_from_logits(logits: torch.Tensor, eps: float = 1e-16) -> float:
    """Compute the Inception Score from logits, matching FIDStatistics."""
    if logits.numel() == 0:
        raise ValueError("No logits provided for Inception Score.")
    logits = logits.to(dtype=torch.float64)
    probs = torch.softmax(logits, dim=1)
    prob_total = torch.sum(probs, dim=0)
    kl_total = torch.sum(probs * torch.log(probs + eps), dim=0)
    num_examples = logits.shape[0]
    mean_probs = prob_total / num_examples
    log_mean_probs = torch.log(mean_probs + eps)
    excess_entropy = prob_total * log_mean_probs
    avg_kl = torch.sum(kl_total - excess_entropy) / num_examples
    return torch.exp(avg_kl).item()


def fid_stats_from_features(features: torch.Tensor) -> PrecomputedFIDStatistics:
    """Compute FID mean/covariance from Inception features."""
    if features.numel() == 0:
        raise ValueError("No features provided for FID statistics.")
    feats = features.to(dtype=torch.float64)
    total = feats.sum(dim=0)
    sigma = feats.t().mm(feats)
    mu = total / feats.shape[0]
    cov = get_covariance(sigma, total, feats.shape[0])
    return PrecomputedFIDStatistics(mu=mu, sigma=cov)


def normalize_covariance_mode(mode: str) -> str:
    """Normalize covariance mode to the uncertainty solver's expected spelling."""
    mode = mode.lower()
    if mode in {"zero", "zeros"}:
        return "zeros"
    if mode in {"random_probes", "monte_carlo"}:
        return mode
    raise ValueError(f"Unsupported covariance mode '{mode}'.")


def decode_and_map_to_unit_interval(
    samples: torch.Tensor,
    decode_fn: Optional[Callable[[torch.Tensor], torch.Tensor]],
) -> torch.Tensor:
    """Decode samples (if needed) and map them to [0, 1]."""

    images = decode_fn(samples) if decode_fn is not None else samples
    return map_to_unit_interval(images)


def build_uncertainty_map(
    uncertainty: torch.Tensor,
    *,
    sqrt: bool = True,
    clip_quantile: Optional[float] = 0.01,
) -> torch.Tensor:
    """Reduce and normalize per-pixel uncertainty into a single-channel heatmap."""

    if uncertainty.dim() != 4:
        raise ValueError("Uncertainty tensor must have shape (B, C, H, W).")
    reduced = uncertainty.mean(dim=1, keepdim=True)
    if sqrt:
        reduced = torch.sqrt(reduced.clamp(min=0.0))
    batch = reduced.shape[0]
    flat = reduced.view(batch, -1)
    if clip_quantile is not None and 0.0 < clip_quantile < 0.5:
        lower = torch.quantile(flat, clip_quantile, dim=1, keepdim=True)
        upper = torch.quantile(flat, 1.0 - clip_quantile, dim=1, keepdim=True)
        reduced = reduced.clamp(
            min=lower.view(batch, 1, 1, 1), max=upper.view(batch, 1, 1, 1)
        )
        flat = reduced.view(batch, -1)
    min_val = flat.min(dim=1).values.view(batch, 1, 1, 1)
    max_val = flat.max(dim=1).values.view(batch, 1, 1, 1)
    denom = max_val - min_val
    normalized = (reduced - min_val) / (denom + 1e-8)
    normalized = torch.where(denom <= 1e-8, torch.zeros_like(normalized), normalized)
    return normalized


def save_image_grid(images: torch.Tensor, path: Path, *, nrow: int) -> None:
    """Save a grid of images to disk."""

    save_image(images.detach().cpu(), path, nrow=nrow)


def ensure_tensor(data: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Normalize stored numpy/tensor payloads into a torch.Tensor."""
    if isinstance(data, torch.Tensor):
        return data
    return torch.from_numpy(np.asarray(data))


def load_tensor(path: Path) -> torch.Tensor:
    """Load cached tensors saved either directly or under a 'features' dict entry."""
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, torch.Tensor):
        return payload
    if isinstance(payload, dict) and "features" in payload:
        return payload["features"]
    raise ValueError(f"Expected tensor or dict with 'features' in {path}")


def load_generated_cache(
    path: Path,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Load generated features/logits from cache."""
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, torch.Tensor):
        return payload, None
    if isinstance(payload, dict):
        features = payload.get("features")
        logits = payload.get("logits")
        if features is None:
            raise ValueError(f"Generated cache missing 'features' in {path}")
        return ensure_tensor(features), (
            ensure_tensor(logits) if logits is not None else None
        )
    raise ValueError(f"Expected tensor or dict with 'features' in {path}")


def load_uncertainties(path: Path) -> torch.Tensor:
    """Return per-sample uncertainty tensors from cache."""
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, torch.Tensor):
        return payload
    if isinstance(payload, dict):
        uncertainty = payload.get("uncertainty")
        if uncertainty is None:
            uncertainty = payload.get("aleatoric")
        if uncertainty is None:
            raise ValueError("Uncertainty cache missing required keys.")
        return ensure_tensor(uncertainty)
    raise ValueError(
        "Uncertainty cache must be a tensor or dict with 'uncertainty' or 'aleatoric'."
    )


def load_uncertainties_with_source(
    path: Path,
) -> Tuple[torch.Tensor, Optional[str]]:
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, torch.Tensor):
        return payload, None
    if isinstance(payload, dict):
        uncertainty = payload.get("uncertainty")
        if uncertainty is None:
            uncertainty = payload.get("aleatoric")
        if uncertainty is None:
            raise ValueError("Uncertainty cache missing required keys.")
        return ensure_tensor(uncertainty), payload.get("source")
    raise ValueError(
        "Uncertainty cache must be a tensor or dict with 'uncertainty' or 'aleatoric'."
    )


def resolve_cache_file(path: Path, default_filename: str) -> Path:
    """Allow users to pass a directory for cache outputs by appending a default file."""
    try:
        if path.exists() and path.is_dir():
            return path / default_filename
    except OSError:
        pass
    return path


def local_sample_count(total_samples: int) -> int:
    """Return how many samples the current process should generate."""
    if not distributed_mode.is_dist_avail_and_initialized():
        return total_samples
    world_size = distributed_mode.get_world_size()
    rank = distributed_mode.get_rank()
    per_rank = math.ceil(total_samples / world_size)
    start = rank * per_rank
    end = min(total_samples, start + per_rank)
    return max(0, end - start)


def gather_distributed_tensors(
    features: Optional[torch.Tensor],
    uncertainty: Optional[torch.Tensor],
    logits: Optional[torch.Tensor],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Gather per-rank tensors onto the main process."""
    if not distributed_mode.is_dist_avail_and_initialized():
        return features, uncertainty, logits

    payload: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
    if (
        features is not None
        and uncertainty is not None
        and logits is not None
        and features.numel() > 0
    ):
        payload = (features.cpu(), uncertainty.cpu(), logits.cpu())

    gathered = gather_to_main(payload)
    if not distributed_mode.is_main_process():
        return None, None, None

    feat_list: List[torch.Tensor] = []
    unc_list: List[torch.Tensor] = []
    logit_list: List[torch.Tensor] = []
    if gathered is not None:
        for entry in gathered:
            if entry is None:
                continue
            feat_list.append(entry[0])
            unc_list.append(entry[1])
            logit_list.append(entry[2])

    if not feat_list:
        raise RuntimeError("No samples were generated across distributed workers.")

    return (
        torch.cat(feat_list, dim=0),
        torch.cat(unc_list, dim=0),
        torch.cat(logit_list, dim=0),
    )


def sample_indices(total: int, desired: int, seed: int) -> List[int]:
    """Pick a deterministic subset of indices for reproducible caching."""
    if desired > total:
        raise ValueError(
            f"Requested {desired} samples but dataset only has {total} items."
        )
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(total, generator=generator)
    return perm[:desired].tolist()


def init_eval_run(
    args: argparse.Namespace, logger: Optional[logging.Logger] = None
) -> Tuple[torch.device, int, int, bool, bool]:
    """Shared distributed/device/seed setup for evaluation scripts."""

    distributed_mode.init_distributed_mode(args)
    rank = distributed_mode.get_rank()
    world_size = distributed_mode.get_world_size()
    is_distributed = distributed_mode.is_dist_avail_and_initialized()
    is_main_process = distributed_mode.is_main_process()

    base_seed = getattr(args, "seed", 0)
    torch.manual_seed(base_seed)
    np.random.seed(base_seed)
    torch.manual_seed(base_seed + rank)
    np.random.seed(base_seed + rank)

    device = (
        torch.device(f"cuda:{args.gpu}")
        if getattr(args, "distributed", False)
        else torch.device(args.device if torch.cuda.is_available() else "cpu")
    )

    if getattr(args, "distributed", False) and logger is not None:
        logger.info(
            "Initialized DDP rank %d/%d on device %s (local_rank=%d)",
            rank,
            world_size,
            device,
            getattr(args, "gpu", -1),
        )

    return device, rank, world_size, is_distributed, is_main_process


def gather_to_main(payload) -> Optional[Sequence]:
    """Gather arbitrary payloads to rank 0. Returns list on rank0, None otherwise."""

    if not distributed_mode.is_dist_avail_and_initialized():
        return [payload]

    gathered = [None for _ in range(distributed_mode.get_world_size())]
    dist.all_gather_object(gathered, payload)
    if not distributed_mode.is_main_process():
        return None
    return [item for item in gathered if item is not None]


def build_inception(device: torch.device) -> torch.nn.Module:
    """Instantiate an ImageNet-pretrained Inception-V3 feature extractor."""
    weights = Inception_V3_Weights.IMAGENET1K_V1
    model = inception_v3(weights=weights, aux_logits=True)
    model.aux_logits = False
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    return model


@torch.no_grad()
def extract_inception_features(
    images: torch.Tensor, model: torch.nn.Module, batch_size: int
) -> torch.Tensor:
    """Extract pooled Inception features for a batch of images (chunks supported)."""
    device = next(model.parameters()).device
    feats: List[torch.Tensor] = []
    for start in range(0, images.size(0), batch_size):
        end = min(start + batch_size, images.size(0))
        batch = images[start:end].to(device, non_blocking=True)
        proc = preprocess_for_inception(batch)
        feats.append(model(proc).detach().cpu())
    return torch.cat(feats, dim=0)


def extract_inception_pool_features(
    images: torch.Tensor,
    inception_model: torch.nn.Module,
    *,
    batch_size: Optional[int] = None,
) -> torch.Tensor:
    images = images.to(dtype=torch.float32).clamp(0.0, 1.0)
    chunk_size = batch_size or images.size(0)
    pooled: List[torch.Tensor] = []
    device = next(inception_model.parameters()).device
    for start in range(0, images.size(0), chunk_size):
        end = min(start + chunk_size, images.size(0))
        inception_input = (images[start:end].to(device) * 255.0).to(torch.uint8)
        with torch.no_grad():
            features = inception_model(inception_input)["2048"]
        if isinstance(features, (list, tuple)):
            features = torch.stack(list(features))
        pooled.append(features.to(torch.float32))
    return torch.cat(pooled, dim=0)


def update_fid_stats(
    stats: "FIDStatistics", images: torch.Tensor, *, batch_size: int
) -> None:
    chunk_size = max(1, batch_size)
    for start in range(0, images.size(0), chunk_size):
        end = min(start + chunk_size, images.size(0))
        batch = images[start:end].to(stats._device, non_blocking=True)
        stats.update(batch)


def compute_feature_stats(features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute mean and covariance with small jitter for numerical stability."""
    mu = np.mean(features, axis=0)
    centered = features - mu
    cov = centered.T @ centered / max(len(features) - 1, 1)
    return mu.astype(np.float64), cov


def fid_from_stats(
    mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray
) -> float:
    """Compute FID given precomputed means/covariances (matches percentile eval)."""
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if not np.isfinite(covmean).all():
        covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return float(fid)


def compute_uncertainty_components(
    prediction,
    flow_mode: str,
) -> torch.Tensor:
    """Return aleatoric variance for a model output."""

    if flow_mode != "aleatoric":
        raise ValueError(f"Unsupported flow mode '{flow_mode}'.")

    decomposition = compute_aleatoric_uncertainty(prediction)

    return decomposition.aleatoric.to(dtype=prediction.mean.dtype)


@dataclass
class BatchUncertaintyResult:
    state_means: torch.Tensor
    velocity_means: torch.Tensor
    final_uncertainty: torch.Tensor
    state_uncertainty_snapshots: Optional[List[torch.Tensor]] = None
    flow_uncertainty_snapshots: Optional[List[torch.Tensor]] = None
    snapshot_indices: Optional[List[int]] = None


def estimate_covariance_term_random_probes(
    model: torch.nn.Module,
    x_t: torch.Tensor,
    t: torch.Tensor,
    conditioning: Mapping[str, torch.Tensor],
    state_variance: torch.Tensor,
    *,
    num_probes: int,
) -> torch.Tensor:
    """
    Approximate diag(J_t) ⊙ Var[x_t] for a single variance field using random probes.
    """

    if num_probes <= 0:
        return torch.zeros_like(state_variance)

    def velocity_mean_fn(input_tensor: torch.Tensor) -> torch.Tensor:
        with autocast_context(input_tensor.device):
            prediction = model(
                input_tensor,
                t,
                extra=dict(conditioning),
            )
            if not hasattr(prediction, "mean"):
                raise ValueError("Model output must expose a 'mean' attribute.")
            return prediction.mean

    return estimate_covariance_term_random_probes_from_mean_fn(
        velocity_mean_fn=velocity_mean_fn,
        x_t=x_t,
        state_variance=state_variance,
        num_probes=num_probes,
    )


def estimate_heun2_covariance_terms_random_probes(
    model: torch.nn.Module,
    x_t: torch.Tensor,
    x_pred: torch.Tensor,
    t: torch.Tensor,
    t_next: torch.Tensor,
    conditioning: Mapping[str, torch.Tensor],
    state_variance: torch.Tensor,
    stage1_velocity_variance: torch.Tensor,
    *,
    dt: torch.Tensor,
    num_probes: int,
) -> Heun2CovarianceTerms:
    """Approximate the Heun2 covariance terms with shared random probes."""
    if num_probes <= 0:
        return Heun2CovarianceTerms.zeros_like(state_variance)

    def stage1_velocity_mean_fn(input_tensor: torch.Tensor) -> torch.Tensor:
        with autocast_context(input_tensor.device):
            prediction = model(
                input_tensor,
                t,
                extra=dict(conditioning),
            )
        if not hasattr(prediction, "mean"):
            raise ValueError("Model output must expose a 'mean' attribute.")
        return prediction.mean

    def stage2_velocity_mean_fn(input_tensor: torch.Tensor) -> torch.Tensor:
        with autocast_context(input_tensor.device):
            prediction = model(
                input_tensor,
                t_next,
                extra=dict(conditioning),
            )
        if not hasattr(prediction, "mean"):
            raise ValueError("Model output must expose a 'mean' attribute.")
        return prediction.mean

    return estimate_heun2_covariance_terms_random_probes_from_mean_fns(
        stage1_velocity_mean_fn=stage1_velocity_mean_fn,
        stage2_velocity_mean_fn=stage2_velocity_mean_fn,
        x_t=x_t,
        x_pred=x_pred,
        state_variance=state_variance,
        stage1_velocity_variance=stage1_velocity_variance,
        dt=dt,
        num_probes=num_probes,
    )


__all__: Tuple[str, ...] = (
    "parse_args_with_hydra",
    "load_args",
    "load_model",
    "load_model_from_checkpoint",
    "apply_default_model_args",
    "is_latent_imagenet_dataset",
    "resolve_imagenet_size",
    "build_latent_imagenet_transform",
    "build_dataset",
    "compute_uncertainty_components",
    "compute_batch_uncertainty",
    "build_time_grid",
    "prepare_dataset",
    "collect_real_samples",
    "BASE_IMAGE_TRANSFORM",
    "maybe_map_to_unit_interval",
    "UnitIntervalDataset",
    "preprocess_for_inception",
    "map_to_unit_interval",
    "MeanVelocityWrapper",
    "json_safe",
    "to_inception_uint8",
    "inception_score_from_logits",
    "fid_stats_from_features",
    "normalize_covariance_mode",
    "decode_and_map_to_unit_interval",
    "build_uncertainty_map",
    "save_image_grid",
    "ensure_tensor",
    "load_tensor",
    "load_generated_cache",
    "load_uncertainties",
    "load_uncertainties_with_source",
    "resolve_cache_file",
    "local_sample_count",
    "gather_distributed_tensors",
    "sample_indices",
    "init_eval_run",
    "gather_to_main",
    "build_inception",
    "extract_inception_features",
    "extract_inception_pool_features",
    "update_fid_stats",
    "compute_feature_stats",
    "fid_from_stats",
    "load_autoencoder",
    "build_decode_fn",
    "resolve_autoencoder_settings",
    "prepare_autoencoder",
)


def estimate_covariance_term_monte_carlo(
    model: torch.nn.Module,
    x_t: torch.Tensor,
    t: torch.Tensor,
    conditioning: Mapping[str, torch.Tensor],
    state_variance: torch.Tensor,
    *,
    num_samples: int,
) -> torch.Tensor:
    """Approximate diag(Cov[x_t, u_t]) using Monte Carlo samples."""

    if num_samples <= 0:
        return torch.zeros_like(state_variance)

    def velocity_mean_fn(input_tensor: torch.Tensor) -> torch.Tensor:
        with autocast_context(input_tensor.device):
            prediction = model(input_tensor, t, extra=dict(conditioning))
        if not hasattr(prediction, "mean"):
            raise ValueError("Model output must expose a 'mean' attribute.")
        return prediction.mean

    return estimate_covariance_term_monte_carlo_from_mean_fn(
        velocity_mean_fn=velocity_mean_fn,
        x_t=x_t,
        state_variance=state_variance,
        num_samples=num_samples,
    )


def compute_batch_uncertainty(
    model: torch.nn.Module,
    states: torch.Tensor,
    time_grid: torch.Tensor,
    conditioning: Mapping[str, torch.Tensor],
    *,
    flow_mode: str,
    covariance_mode: str,
    covariance_probe_samples: int,
    covariance_monte_carlo_samples: int,
    uncertainty_update_interval: int,
    variance_propagation: str = "euler",
    snapshot_interval: Optional[int] = None,
    uncertainty_start_step: int = 0,
    uncertainty_stop_steps_from_end: int = 0,
) -> BatchUncertaintyResult:
    """Track uncertainty statistics across the solver rollout."""

    num_steps = time_grid.numel()
    if uncertainty_start_step < 0 or uncertainty_start_step >= num_steps:
        raise ValueError("uncertainty_start_step must satisfy 0 <= start < num_steps.")
    if (
        uncertainty_stop_steps_from_end < 0
        or uncertainty_stop_steps_from_end >= num_steps
    ):
        raise ValueError(
            "uncertainty_stop_steps_from_end must satisfy 0 <= value < num_steps."
        )
    active_stop_idx = max(
        uncertainty_start_step,
        min(num_steps - 1, num_steps - 1 - uncertainty_stop_steps_from_end),
    )
    batch_size = states.shape[1]
    device = states.device
    capture_snapshots = snapshot_interval is not None and snapshot_interval > 0
    state_snapshots: Optional[List[torch.Tensor]] = [] if capture_snapshots else None
    flow_snapshots: Optional[List[torch.Tensor]] = [] if capture_snapshots else None
    snapshot_indices: List[int] = [] if capture_snapshots else []
    variance_propagation = variance_propagation.lower()
    if variance_propagation not in {"euler", "heun2"}:
        raise ValueError(
            f"Unsupported variance propagation '{variance_propagation}'."
        )
    if variance_propagation == "heun2":
        if covariance_mode == "monte_carlo":
            raise ValueError(
                "variance_propagation='heun2' does not support covariance_mode="
                "'monte_carlo'. Use 'zeros' or 'random_probes'."
            )

    state_uncertainty_means = torch.zeros(num_steps, batch_size, device=device)
    velocity_uncertainty_means = torch.zeros(num_steps, batch_size, device=device)
    aleatoric_var = torch.zeros_like(states[0])
    update_stride = max(1, uncertainty_update_interval)
    steps_since_update = 0
    pending_dt = 0.0
    direction = 1.0 if float(time_grid[-1]) >= float(time_grid[0]) else -1.0
    uncertainty_anchor_x_t: Optional[torch.Tensor] = None
    uncertainty_anchor_time: Optional[torch.Tensor] = None
    uncertainty_anchor_mean: Optional[torch.Tensor] = None
    uncertainty_anchor_aleatoric: Optional[torch.Tensor] = None

    with torch.no_grad():
        for idx in range(num_steps - 1):
            t = torch.full((batch_size,), float(time_grid[idx]), device=device)
            x_t = states[idx]
            with autocast_context(device):
                prediction = model(x_t, t, extra=dict(conditioning))
            per_sample_aleatoric = compute_uncertainty_components(
                prediction, flow_mode=flow_mode
            )
            velocity_uncertainty_means[idx] = per_sample_aleatoric.view(
                batch_size, -1
            ).mean(dim=1)

            dt = float(torch.abs(time_grid[idx + 1] - time_grid[idx]))
            is_last_step = idx == num_steps - 2
            ale_prev = aleatoric_var

            within_window = idx >= uncertainty_start_step and idx < active_stop_idx
            diag_covariance_aleatoric = None
            heun2_covariances = None
            per_sample_aleatoric_next = None
            do_update = False
            if within_window:
                if steps_since_update == 0:
                    uncertainty_anchor_x_t = x_t
                    uncertainty_anchor_time = time_grid[idx]
                    uncertainty_anchor_mean = prediction.mean
                    uncertainty_anchor_aleatoric = per_sample_aleatoric
                pending_dt += dt
                steps_since_update += 1
                do_update = steps_since_update >= update_stride or is_last_step
                if do_update:
                    if variance_propagation == "heun2":
                        if (
                            uncertainty_anchor_x_t is None
                            or uncertainty_anchor_time is None
                            or uncertainty_anchor_mean is None
                            or uncertainty_anchor_aleatoric is None
                        ):
                            raise RuntimeError(
                                "Heun2 variance propagation requires an uncertainty "
                                "anchor for grouped updates."
                            )
                        dt_tensor = time_grid[idx + 1] - uncertainty_anchor_time
                        x_pred = uncertainty_anchor_x_t + dt_tensor * uncertainty_anchor_mean
                        t_next = torch.full(
                            (batch_size,),
                            float(time_grid[idx + 1]),
                            device=device,
                        )
                        with autocast_context(device):
                            prediction_next = model(
                                x_pred,
                                t_next,
                                extra=dict(conditioning),
                            )
                        per_sample_aleatoric_next = compute_uncertainty_components(
                            prediction_next, flow_mode=flow_mode
                        )
                        if (
                            covariance_mode == "random_probes"
                            and covariance_probe_samples > 0
                        ):
                            with torch.enable_grad():
                                heun2_covariances = (
                                    estimate_heun2_covariance_terms_random_probes(
                                        model=model,
                                        x_t=uncertainty_anchor_x_t,
                                        x_pred=x_pred,
                                        t=torch.full(
                                            (batch_size,),
                                            float(uncertainty_anchor_time),
                                            device=device,
                                        ),
                                        t_next=t_next,
                                        conditioning=conditioning,
                                        state_variance=ale_prev,
                                        stage1_velocity_variance=(
                                            uncertainty_anchor_aleatoric
                                        ),
                                        dt=dt_tensor,
                                        num_probes=covariance_probe_samples,
                                    )
                                )
                        else:
                            heun2_covariances = Heun2CovarianceTerms.zeros_like(
                                ale_prev
                            )
                    else:
                        if (
                            covariance_mode == "random_probes"
                            and covariance_probe_samples > 0
                        ):
                            with torch.enable_grad():
                                diag_covariance_aleatoric = (
                                    estimate_covariance_term_random_probes(
                                        model=model,
                                        x_t=x_t,
                                        t=t,
                                        conditioning=conditioning,
                                        state_variance=ale_prev,
                                        num_probes=covariance_probe_samples,
                                    )
                                )
                        elif (
                            covariance_mode == "monte_carlo"
                            and covariance_monte_carlo_samples > 0
                        ):
                            diag_covariance_aleatoric = (
                                estimate_covariance_term_monte_carlo(
                                    model=model,
                                    x_t=x_t,
                                    t=t,
                                    conditioning=conditioning,
                                    state_variance=ale_prev,
                                    num_samples=covariance_monte_carlo_samples,
                                )
                            )

            if do_update:
                if variance_propagation == "heun2":
                    if heun2_covariances is None or per_sample_aleatoric_next is None:
                        raise RuntimeError(
                            "Heun2 variance propagation requires stage-2 terms."
                        )
                    if uncertainty_anchor_aleatoric is None or uncertainty_anchor_time is None:
                        raise RuntimeError(
                            "Heun2 variance propagation requires an uncertainty anchor."
                        )
                    ale_next = propagate_variance_heun2(
                        ale_prev,
                        uncertainty_anchor_aleatoric,
                        per_sample_aleatoric_next,
                        time_grid[idx + 1] - uncertainty_anchor_time,
                        covariance_x_k1=heun2_covariances.state_stage1,
                        covariance_x_k2=heun2_covariances.state_stage2,
                        covariance_k1_k2_state=heun2_covariances.stage_cross_state,
                        covariance_k1_k2_noise=heun2_covariances.stage_cross_noise,
                    )
                else:
                    effective_dt = pending_dt * direction
                    ale_next = propagate_variance_euler(
                        ale_prev,
                        per_sample_aleatoric,
                        effective_dt,
                        covariance_term=diag_covariance_aleatoric,
                    )
                aleatoric_var = ale_next
                state_uncertainty_means[idx + 1] = ale_next.view(batch_size, -1).mean(
                    dim=1
                )
                pending_dt = 0.0
                steps_since_update = 0
                uncertainty_anchor_x_t = None
                uncertainty_anchor_time = None
                uncertainty_anchor_mean = None
                uncertainty_anchor_aleatoric = None
            else:
                # Retain previous values when outside the propagation window or awaiting update.
                state_uncertainty_means[idx + 1] = state_uncertainty_means[idx]

            if capture_snapshots:
                snapshot_idx = idx + 1
                save_this_step = (
                    snapshot_idx % snapshot_interval == 0
                    if snapshot_interval is not None and snapshot_interval > 0
                    else False
                )
                if save_this_step or snapshot_idx == num_steps - 1:
                    snapshot_indices.append(snapshot_idx)
                    if state_snapshots is not None:
                        state_snapshots.append(aleatoric_var.detach().cpu())
                    if flow_snapshots is not None:
                        flow_snapshots.append(per_sample_aleatoric.detach().cpu())

    if num_steps > 1:
        velocity_uncertainty_means[-1] = velocity_uncertainty_means[-2]
    final_uncertainty = aleatoric_var
    return BatchUncertaintyResult(
        state_means=state_uncertainty_means,
        velocity_means=velocity_uncertainty_means,
        final_uncertainty=final_uncertainty,
        state_uncertainty_snapshots=state_snapshots,
        flow_uncertainty_snapshots=flow_snapshots,
        snapshot_indices=snapshot_indices if capture_snapshots else None,
    )


# ---------------------------------------------------------------------------
# Shared evaluation helpers (used across multiple evaluation scripts)
# ---------------------------------------------------------------------------


def add_common_eval_args(
    parser: argparse.ArgumentParser, *, require_defaults: bool = True
) -> None:
    """Add evaluation arguments shared across quantitative evaluation scripts."""

    parser.add_argument("--checkpoint", required=require_defaults, help="Path to model checkpoint.")
    parser.add_argument(
        "--dataset",
        choices=["cifar10", "imagenet", "imagenet_128", "imagenet_256"],
        help="Dataset name (overrides checkpoint metadata if provided).",
    )
    parser.add_argument(
        "--data_path", required=require_defaults, type=str, help="Root directory containing the dataset."
    )
    parser.add_argument(
        "--allow_download",
        action="store_true",
        help="Allow torchvision to download datasets if missing.",
    )
    parser.add_argument("--device", default="cuda", help="Device to run evaluation on.")
    parser.add_argument(
        "--num_reference", type=int, default=50000,
        help="Number of real reference samples used for metrics.",
    )
    parser.add_argument(
        "--num_generated", type=int, default=10000,
        help="Number of synthetic samples to generate.",
    )
    parser.add_argument(
        "--batch_size", type=int, default=64,
        help="Batch size for sampling and feature extraction.",
    )
    parser.add_argument("--num_workers", type=int, default=4, help="Number of workers for data loading.")
    parser.add_argument("--ode_method", default="heun2", help="ODE solver method.")
    parser.add_argument(
        "--ode_nfe", type=int, default=50,
        help="Number of function evaluations for ODE solver.",
    )
    parser.add_argument("--edm_schedule", action="store_true", help="Use EDM-inspired time discretization.")
    parser.add_argument("--use_lfm_sampler", action="store_true", help="Sample with a reverse-time grid (t=1->0).")
    parser.add_argument("--atol", type=float, default=1e-5, help="Absolute tolerance for adaptive solvers.")
    parser.add_argument("--rtol", type=float, default=1e-5, help="Relative tolerance for adaptive solvers.")
    parser.add_argument("--step_size", type=float, default=None, help="Fixed step size for solvers.")
    parser.add_argument(
        "--variance_propagation",
        choices=("euler", "heun2"),
        default="euler",
        help="Variance propagation rule used by uncertainty-aware sampling.",
    )
    parser.add_argument("--cfg_scale", type=float, default=0.0, help="Classifier-free guidance scale.")
    parser.add_argument("--cfg_mode", choices=["fixed", "adaptive"], default="fixed", help="CFG mode.")
    parser.add_argument(
        "--autocast_dtype", type=str, default="fp16",
        help="Autocast dtype for model inference (fp16/bf16/float32).",
    )
    parser.add_argument("--use_autoencoder", action="store_true", help="Decode latent samples with a pretrained autoencoder.")
    parser.add_argument(
        "--pretrained_autoencoder_ckpt",
        type=str,
        default="stabilityai/sd-vae-ft-mse",
        help="Path or identifier for the pretrained autoencoder.",
    )
    parser.add_argument("--latent_scale_factor", type=float, default=0.18215, help="Scale factor for latent space.")
    parser.add_argument("--latent_channels", type=int, default=4, help="Number of latent channels.")
    parser.add_argument("--latent_resolution", type=int, default=None, help="Spatial latent resolution.")
    parser.add_argument("--k_precision_recall", type=int, default=3, help="k for k-NN precision/recall.")
    parser.add_argument("--row_batch_size", type=int, default=10000, help="Row batch size for k-NN distance blocks.")
    parser.add_argument("--col_batch_size", type=int, default=50000, help="Column batch size for k-NN distance blocks.")
    parser.add_argument("--output_dir", default="outputs/eval", help="Directory to store results.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility.")
    parser.add_argument("--dist_url", default="env://", help="URL for distributed initialization.")
    parser.add_argument("--world_size", type=int, default=1, help="Total number of distributed processes.")
    parser.add_argument("--local_rank", type=int, default=-1, help="Local process rank.")
    parser.add_argument("--dist_on_itp", action="store_true")


def prepare_eval_dataloaders(
    base_loader: DataLoader,
    batch_size: int,
    num_workers: int,
    *,
    world_size: int,
    rank: int,
    is_distributed: bool,
) -> Tuple[DataLoader, DataLoader]:
    """Return ``(data_loader, real_loader)`` with optional distributed sampling.

    ``data_loader`` uses a ``DistributedSampler`` when running distributed.
    ``real_loader`` is a plain shuffled loader for collecting reference stats.
    """

    from torch.utils.data.distributed import DistributedSampler

    dataset = base_loader.dataset
    if is_distributed:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
        data_loader: DataLoader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
        )
    else:
        data_loader = base_loader

    real_loader: DataLoader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    return data_loader, real_loader


def collect_real_stats_and_features(
    loader: DataLoader,
    device: torch.device,
    num_samples: int,
    *,
    use_latent_preprocessing: bool,
    inception_model: torch.nn.Module,
    batch_size: int,
    logger: Optional[logging.Logger] = None,
) -> Tuple[FIDStatistics, torch.Tensor]:
    """Collect ``num_samples`` real images; return FID statistics + inception features."""

    if logger is not None:
        logger.info("Collecting %d real samples", num_samples)
    real_stats = FIDStatistics(device=device)
    feature_chunks: List[torch.Tensor] = []
    total = 0
    data_iter = iter(loader)
    while total < num_samples:
        try:
            batch, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch, _ = next(data_iter)
        take = min(batch.size(0), num_samples - total)
        batch = batch[:take].to(device, non_blocking=True)
        if use_latent_preprocessing:
            batch = map_to_unit_interval(batch)
        real_stats.update(batch)
        feature_chunks.append(
            extract_inception_pool_features(batch, inception_model, batch_size=batch_size).cpu()
        )
        total += take
    return real_stats, torch.cat(feature_chunks, dim=0)


def compute_fid_precision_recall(
    real_stats: FIDStatistics,
    real_features: torch.Tensor,
    synthetic_stats: FIDStatistics,
    gathered_fake_feats: torch.Tensor,
    *,
    k_precision_recall: int,
    row_batch_size: int,
    col_batch_size: int,
    is_distributed: bool,
) -> Tuple[float, float, float, float]:
    """Compute FID, inception score, precision, recall from precomputed features.

    Returns ``(fid, inception_score, precision, recall)``.
    """

    fid = float(calc_fid(real_stats, synthetic_stats))
    inception_score = float(synthetic_stats.inception_score)
    num_gpus = (
        1
        if is_distributed
        else (torch.cuda.device_count() if torch.cuda.is_available() else 1)
    )
    pr_state = knn_precision_recall_features(
        real_features.cpu().numpy(),
        gathered_fake_feats.cpu().numpy(),
        nhood_sizes=[k_precision_recall],
        row_batch_size=row_batch_size,
        col_batch_size=col_batch_size,
        num_gpus=num_gpus,
    )
    return fid, float(pr_state["precision"][0]), float(pr_state["recall"][0]), inception_score
