# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
"""
Precompute and store VAE latents to speed up latent-space training.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from diffusers import AutoencoderKL
from torch.utils.data import DataLoader, DistributedSampler

from flow_matching.utils import autocast_context
from training import distributed_mode
from training.data_transform import get_latent_dataset, _dtype_from_string

logger = logging.getLogger(__name__)


def _prepare_autoencoder(
    args: argparse.Namespace, device: torch.device
) -> Tuple[AutoencoderKL, float]:
    autoencoder = AutoencoderKL.from_pretrained(args.pretrained_autoencoder_ckpt).to(device)
    autoencoder.eval()
    for param in autoencoder.parameters():
        param.requires_grad = False

    scale_factor = args.latent_scale_factor
    if scale_factor is None:
        scale_factor = float(getattr(autoencoder.config, "scaling_factor", 1.0))
    return autoencoder, scale_factor


def _dtype_to_name(dtype: torch.dtype) -> str:
    mapping = {
        torch.float32: "float32",
        torch.float16: "float16",
        torch.bfloat16: "bfloat16",
    }
    if dtype not in mapping:
        return str(dtype).replace("torch.", "")
    return mapping[dtype]


def _write_shard(
    output_dir: Path,
    shard_idx: int,
    rank: int,
    latents: List[torch.Tensor],
    labels: List[torch.Tensor],
) -> dict:
    shard_latents = torch.cat(latents, dim=0).cpu()
    shard_labels = torch.cat(labels, dim=0).cpu() if labels else None
    shard_name = f"latents_r{rank:03d}_{shard_idx:05d}.pt"
    shard_path = output_dir / shard_name
    torch.save({"latents": shard_latents, "labels": shard_labels}, shard_path)
    return {"file": shard_name, "num_samples": int(shard_latents.shape[0]), "rank": rank}


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Cache latents for latent flow-matching training", add_help=True)
    parser.add_argument("--dataset", default="imagenet_128", type=str)
    parser.add_argument("--data_path", default="./data", type=str)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--vae_downsample_factor", type=int, default=8)
    parser.add_argument("--latent_scale_factor", type=float, default=None)
    parser.add_argument(
        "--pretrained_autoencoder_ckpt",
        type=str,
        default="stabilityai/sd-vae-ft-mse",
        help="HuggingFace repo or local path for the first-stage autoencoder.",
    )
    parser.add_argument("--output_dir", required=True, help="Directory where cached latents are saved.")
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--num_workers", default=8, type=int)
    parser.add_argument("--pin_mem", action="store_true", help="Pin dataloader memory.")
    parser.add_argument(
        "--latent_dtype",
        default="float16",
        choices=["float16", "fp16", "bfloat16", "bf16", "float32", "fp32"],
        help="Precision used for stored latents.",
    )
    parser.add_argument(
        "--autocast_dtype",
        default="none",
        choices=["fp16", "bf16", "none"],
        help="Optional autocast dtype used during VAE encoding.",
    )
    parser.add_argument("--shard_size", default=2048, type=int, help="Number of samples per shard.")
    parser.add_argument(
        "--max_batches",
        default=None,
        type=int,
        help="Optional cap on batches to process (for quick tests).",
    )
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing cache directory.")
    parser.add_argument("--dist_url", default="env://", help="URL used to set up distributed training.")
    parser.add_argument("--dist_on_itp", action="store_true", help="Use ITP for distributed init.")
    parser.add_argument("--world_size", default=1, type=int, help="World size for multi-node jobs.")
    parser.add_argument("--local_rank", default=-1, type=int, help="Local rank passed by torchrun.")
    return parser


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    distributed_mode.init_distributed_mode(args)
    rank = distributed_mode.get_rank()
    world_size = distributed_mode.get_world_size()
    is_main = distributed_mode.is_main_process()

    device = torch.device(args.device)
    if getattr(args, "distributed", False):
        device = torch.device("cuda", args.gpu)

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    latent_dtype = _dtype_from_string(args.latent_dtype)
    dataset, has_labels = get_latent_dataset(args)
    if getattr(dataset, "latent_shape", None) is not None:
        raise ValueError("Provide raw image data (not an existing latent cache) when precomputing latents.")

    sampler = None
    if world_size > 1:
        sampler = DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False
        )
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
    )

    output_dir = Path(args.output_dir)
    metadata_path = output_dir / "metadata.json"
    if metadata_path.exists() and not args.overwrite and is_main:
        raise FileExistsError(
            f"Found existing latent cache at {metadata_path}. Use --overwrite to replace it."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    autoencoder, scale_factor = _prepare_autoencoder(args, device)
    latent_shape = None

    shards: List[dict] = []
    shard_latents: List[torch.Tensor] = []
    shard_labels: List[torch.Tensor] = []
    shard_buffer_size = 0
    shard_idx = 0
    logger.info("Starting latent caching to %s [rank %d/%d]", output_dir, rank, world_size)
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(data_loader):
            images = images.to(device, non_blocking=True)
            labels = torch.as_tensor(labels)
            with autocast_context(device, dtype=args.autocast_dtype):
                latents = autoencoder.encode(images).latent_dist.sample()
            latents = latents * scale_factor
            if latent_dtype is not None:
                latents = latents.to(latent_dtype)

            shard_latents.append(latents.cpu())
            if has_labels:
                shard_labels.append(labels.cpu())
            shard_buffer_size += latents.shape[0]

            if latent_shape is None:
                latent_shape = list(latents.shape[1:])

            flush_shard = shard_buffer_size >= args.shard_size
            flush_final = args.max_batches is not None and (batch_idx + 1) >= args.max_batches
            if flush_shard or flush_final:
                shard_record = _write_shard(output_dir, shard_idx, rank, shard_latents, shard_labels)
                shards.append(shard_record)
                shard_idx += 1
                shard_latents.clear()
                shard_labels.clear()
                shard_buffer_size = 0

            if args.max_batches is not None and (batch_idx + 1) >= args.max_batches:
                logger.info("Stopping early after %d batches per --max_batches.", args.max_batches)
                break

    if shard_latents:
        shard_record = _write_shard(output_dir, shard_idx, rank, shard_latents, shard_labels)
        shards.append(shard_record)

    # Synchronize and gather shard manifests across ranks.
    all_shards = shards
    all_shapes = [latent_shape]
    if distributed_mode.is_dist_avail_and_initialized():
        import torch.distributed as dist

        dist.barrier()
        shard_gather = [None for _ in range(world_size)]
        dist.all_gather_object(shard_gather, shards)
        all_shards = [entry for sublist in shard_gather for entry in sublist]

        shape_gather = [None for _ in range(world_size)]
        dist.all_gather_object(shape_gather, latent_shape)
        all_shapes = shape_gather
        dist.barrier()

    if is_main:
        latent_shape_final = next((shape for shape in all_shapes if shape is not None), None)
        total_samples = int(sum(shard["num_samples"] for shard in all_shards))
        if latent_shape_final is None:
            raise RuntimeError("No latents were written; check dataset and batching configuration.")

        metadata = {
            "version": 1,
            "dataset": args.dataset,
            "image_size": args.image_size,
            "vae_downsample_factor": args.vae_downsample_factor,
            "latent_shape": latent_shape_final,
            "scale_factor": float(scale_factor),
            "dtype": _dtype_to_name(latent_dtype or torch.float32),
            "has_labels": bool(has_labels),
            "num_samples": total_samples,
            "pretrained_autoencoder_ckpt": args.pretrained_autoencoder_ckpt,
            "shards": all_shards,
        }
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        logger.info(
            "Finished writing %d samples across %d shard(s) to %s",
            total_samples,
            len(all_shards),
            metadata_path,
        )


if __name__ == "__main__":
    main(get_args_parser().parse_args())
