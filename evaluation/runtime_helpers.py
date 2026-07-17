"""Shared runtime helpers for evaluation scripts."""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader


def iter_batches(
    data_loader: DataLoader,
) -> Iterable[Tuple[torch.Tensor, torch.Tensor]]:
    """Yield batches forever by cycling through a dataloader."""
    while True:
        for samples, labels in data_loader:
            yield samples, labels


def reduce_fid_stats(stats, *, is_distributed: bool) -> None:
    """All-reduce FID/IS accumulators across distributed workers."""
    if not is_distributed:
        return
    dist.all_reduce(stats._is_prob_total, op=dist.ReduceOp.SUM)
    dist.all_reduce(stats._is_total_kl_d, op=dist.ReduceOp.SUM)
    dist.all_reduce(stats._fid_sigma, op=dist.ReduceOp.SUM)
    dist.all_reduce(stats._fid_total, op=dist.ReduceOp.SUM)
    num_examples = torch.tensor(
        stats._num_examples, device=stats._fid_total.device, dtype=torch.long
    )
    dist.all_reduce(num_examples, op=dist.ReduceOp.SUM)
    stats._num_examples = int(num_examples.item())


def resolve_optional_bool_from_ckpt(
    value: Optional[bool], ckpt_args: object, field_name: str
) -> bool:
    """Resolve optional bool from explicit value, then checkpoint args, then False."""
    if value is None:
        return bool(getattr(ckpt_args, field_name, False))
    return bool(value)


def resolve_use_lfm_sampler_flag(value: Optional[bool], ckpt_args: object) -> bool:
    """Resolve use_lfm_sampler flag from config/CLI value and checkpoint defaults."""
    return resolve_optional_bool_from_ckpt(value, ckpt_args, "use_lfm_sampler")


def build_time_grid_with_lfm(
    *,
    ode_nfe: int,
    edm_schedule: bool,
    device: torch.device,
    use_lfm_sampler: bool,
) -> torch.Tensor:
    """Build evaluation time grid and optionally reverse it for LFM sampling."""
    from evaluation.common import build_time_grid

    time_grid = build_time_grid(
        ode_nfe=ode_nfe, edm_schedule=edm_schedule, device=device
    )
    if use_lfm_sampler:
        time_grid = torch.flip(time_grid, dims=[0])
    return time_grid
