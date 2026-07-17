# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
"""Image and latent-space data transforms."""

from __future__ import annotations

import bisect
import json
from pathlib import Path
from functools import partial
from typing import Tuple

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from torchvision.datasets import ImageNet
from torchvision.transforms.v2 import Compose, RandomHorizontalFlip, ToDtype, ToImage


def get_train_transform():
    transform_list = [
        ToImage(),
        RandomHorizontalFlip(),
        ToDtype(torch.float32, scale=True),
    ]
    return Compose(transform_list)


def center_crop_arr(pil_image: Image.Image, image_size: int) -> Image.Image:
    """Center-crop an image after downscaling."""

    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y : crop_y + image_size, crop_x : crop_x + image_size])


def _resolve_data_root(args) -> str:
    data_root = getattr(args, "data_path", None) or getattr(args, "datadir", None)
    if data_root is None:
        raise ValueError("Data root must be provided via args.data_path or args.datadir.")
    return data_root


def _dtype_from_string(name: str | None) -> torch.dtype | None:
    """Return a torch dtype from a human-readable string."""

    if name is None or name == "auto":
        return None
    normalized = name.lower()
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported dtype '{name}'. Expected one of {sorted(mapping.keys())}.")
    return mapping[normalized]


class CachedLatentDataset(torch.utils.data.Dataset):
    """Dataset that reads cached latent tensors saved to disk."""

    def __init__(self, cache_dir: str | Path, dtype: torch.dtype | None = None):
        self.cache_dir = Path(cache_dir)
        meta_path = self.cache_dir / "metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"metadata.json not found in latent cache directory '{self.cache_dir}'."
            )
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        self.metadata = metadata
        self.has_labels = bool(metadata.get("has_labels", True))
        self.scale_factor = float(metadata.get("scale_factor", 1.0))
        latent_shape = metadata.get("latent_shape")
        self.latent_shape = tuple(latent_shape) if latent_shape else None

        self.dtype = dtype if dtype is not None else _dtype_from_string(metadata.get("dtype"))
        self.shards = metadata.get("shards", [])
        if not self.shards:
            raise ValueError(f"No shards listed in metadata for cached latents at '{self.cache_dir}'.")

        self.cumulative_sizes = []
        total = 0
        for shard in self.shards:
            length = int(shard["num_samples"])
            total += length
            self.cumulative_sizes.append(total)
        self.total_len = total

        self._loaded_shard_idx = None
        self._loaded_latents = None
        self._loaded_labels = None

    def __len__(self) -> int:
        return self.total_len

    def _load_shard(self, shard_idx: int) -> None:
        shard_info = self.shards[shard_idx]
        shard_path = self.cache_dir / shard_info["file"]
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing shard '{shard_info['file']}' in '{self.cache_dir}'.")

        payload = torch.load(shard_path, map_location="cpu")
        latents = payload["latents"]
        labels = payload.get("labels")
        if self.dtype is not None and latents.dtype != self.dtype:
            latents = latents.to(self.dtype)

        self._loaded_shard_idx = shard_idx
        self._loaded_latents = latents
        self._loaded_labels = labels

    def __getitem__(self, index: int):
        if index < 0 or index >= self.total_len:
            raise IndexError(f"Index {index} out of range for dataset of size {self.total_len}.")

        shard_idx = bisect.bisect_right(self.cumulative_sizes, index)
        shard_start = 0 if shard_idx == 0 else self.cumulative_sizes[shard_idx - 1]
        local_idx = index - shard_start

        if shard_idx != self._loaded_shard_idx:
            self._load_shard(shard_idx)

        latents = self._loaded_latents[local_idx]
        if self._loaded_labels is None:
            label = torch.tensor(0, dtype=torch.long)
        else:
            label = self._loaded_labels[local_idx]
        return latents, label


def get_latent_dataset(args) -> Tuple[torch.utils.data.Dataset, bool]:
    """Return dataset and label-availability flag for latent-space training."""

    dataset_name = args.dataset
    data_root = _resolve_data_root(args)
    image_size = getattr(args, "image_size", 128)
    latent_cache_dir = getattr(args, "latent_cache_dir", None)
    cache_dtype = _dtype_from_string(getattr(args, "latent_cache_dtype", None))

    if latent_cache_dir:
        dataset = CachedLatentDataset(cache_dir=latent_cache_dir, dtype=cache_dtype)
        latent_resolution = image_size // getattr(args, "vae_downsample_factor", 8)
        if dataset.latent_shape is not None and dataset.latent_shape[-1] != latent_resolution:
            raise ValueError(
                f"Cached latents resolution {dataset.latent_shape[-1]} does not match expected {latent_resolution}."
            )
        has_labels = dataset.has_labels
        return dataset, has_labels

    if dataset_name not in {"imagenet_256", "imagenet_128", "imagenet"}:
        raise NotImplementedError(f"Unsupported dataset '{dataset_name}'. Only ImageNet variants are supported.")

    dataset = ImageNet(
        data_root,
        split="train",
        transform=transforms.Compose(
            [
                transforms.Lambda(partial(center_crop_arr, image_size=image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        ),
    )
    has_labels = True
    return dataset, has_labels


def get_dataset(args):
    dataset, _ = get_latent_dataset(args)
    return dataset
