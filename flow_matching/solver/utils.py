# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

from math import ceil
from typing import Union

import torch
from torch import Tensor


def normalize_time(t: Union[Tensor, float], x: Tensor) -> Tensor:
    if not torch.is_tensor(t):
        t = torch.as_tensor(t, device=x.device, dtype=x.dtype)
    if t.dim() == 0:
        return torch.full((x.shape[0],), float(t), device=x.device, dtype=x.dtype)
    return t


def build_time_discretization(time_grid: Tensor, step_size: float) -> Tensor:
    t_init = float(time_grid[0].item())
    t_final = float(time_grid[-1].item())
    direction = 1.0 if t_final >= t_init else -1.0
    step = abs(step_size)
    n_steps = ceil(abs(t_final - t_init) / step)
    values = [t_init + direction * step * i for i in range(n_steps)] + [t_final]
    return torch.tensor(values, device=time_grid.device, dtype=time_grid.dtype)


def time_reached(t_out: Tensor, t_step: Tensor, direction: int) -> bool:
    if direction > 0:
        return bool(t_out <= t_step)
    return bool(t_out >= t_step)


def linear_interp(
    x0: Tensor, x1: Tensor, t0: Tensor, t1: Tensor, t_out: Tensor
) -> Tensor:
    if torch.equal(t0, t1):
        return x1
    alpha = (t_out - t0) / (t1 - t0)
    return x0 + alpha.to(x0.dtype) * (x1 - x0)


def get_nearest_times(time_grid: Tensor, t_discretization: Tensor) -> Tensor:
    distances = torch.cdist(
        time_grid.unsqueeze(1),
        t_discretization.unsqueeze(1),
        compute_mode="donot_use_mm_for_euclid_dist",
    )
    nearest_indices = distances.argmin(dim=1)

    return t_discretization[nearest_indices]
