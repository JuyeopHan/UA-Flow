"""Shared aleatoric flow output container used across backbones."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class AleatoricFlowOutput:
    """Container for aleatoric flow predictions."""

    mean: torch.Tensor
    log_sigma: torch.Tensor

    @property
    def sigma(self) -> torch.Tensor:
        return torch.exp(self.log_sigma)
