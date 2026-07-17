"""Based on TiTok VQGAN evaluator.

This file contains a class to evalute the reconstruction results.

Copyright (2024) Bytedance Ltd. and/or its affiliates

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg

from .inception import get_inception_model


def get_covariance(
    sigma: torch.Tensor, total: torch.Tensor, num_examples: int
) -> torch.Tensor:
    """Computes covariance of the input tensor.

    Args:
        sigma: A torch.Tensor, sum of outer products of input features.
        total: A torch.Tensor, sum of all input features.
        num_examples: An integer, number of examples in the input tensor.
    Returns:
        A torch.Tensor, covariance of the input tensor.
    """
    if num_examples <= 1:
        return torch.zeros_like(sigma)

    sub_matrix = torch.outer(total, total)
    sub_matrix = sub_matrix / num_examples

    return (sigma - sub_matrix) / (num_examples - 1)


@dataclass
class PrecomputedFIDStatistics:
    mu: torch.Tensor
    sigma: torch.Tensor

    @classmethod
    def from_adm_reference_batch(cls, filename: Path | str):
        adm_reference_batch = np.load(filename, allow_pickle=False)
        return cls(
            mu=torch.from_numpy(adm_reference_batch["mu"]),
            sigma=torch.from_numpy(adm_reference_batch["sigma"]),
        )


class FIDStatistics:
    def __init__(self, device: torch.device):
        self._device = device

        # Variables related to Inception score and rFID.
        self._fid_num_features = 2048
        self._is_num_features = 1008
        self._is_eps = 1e-16

        # Inception model
        self._inception_model = get_inception_model().to(self._device)
        self._inception_model.eval()

        self.reset_metrics()

    def reset_metrics(self):
        """Resets all metrics."""
        self._num_examples = 0
        self._num_updates = 0

        self._is_prob_total = torch.zeros(
            self._is_num_features, dtype=torch.float64, device=self._device
        )
        self._is_total_kl_d = torch.zeros(
            self._is_num_features, dtype=torch.float64, device=self._device
        )
        self._fid_sigma = torch.zeros(
            (self._fid_num_features, self._fid_num_features),
            dtype=torch.float64,
            device=self._device,
        )
        self._fid_total = torch.zeros(
            self._fid_num_features,
            dtype=torch.float64,
            device=self._device,
        )

    @torch.no_grad()
    def update(
        self,
        images: torch.Tensor,
    ):
        """Updates the FID statistics with the given images.

        Args:
            images: Image batch
        """

        images = images.to(dtype=torch.float32).clamp(0.0, 1.0)

        batch_size = images.shape[0]
        self._num_examples += batch_size
        self._num_updates += 1

        # FID statistics
        inception_input_images = (255 * images).to(torch.uint8)
        inception_features = self._inception_model(inception_input_images)

        for f in inception_features["2048"]:
            self._fid_total += f
            self._fid_sigma += torch.outer(f, f)

        # Inception Score statistics
        inception_logits = inception_features["logits_unbiased"]
        inception_probs = F.softmax(inception_logits, dim=-1)
        prob_sum = torch.sum(inception_probs, 0, dtype=torch.float64)
        log_prob = torch.log(inception_probs + self._is_eps)
        kl_sum = torch.sum(inception_probs * log_prob, 0, dtype=torch.float64)
        self._is_prob_total += prob_sum
        self._is_total_kl_d += kl_sum

    @property
    def inception_score(self) -> float:
        if self._num_examples < 1:
            raise ValueError("No examples to evaluate.")

        mean_probs = self._is_prob_total / self._num_examples
        log_mean_probs = torch.log(mean_probs + self._is_eps)
        if log_mean_probs.dtype != self._is_prob_total.dtype:
            log_mean_probs = log_mean_probs.to(self._is_prob_total.dtype)
        excess_entropy = self._is_prob_total * log_mean_probs
        avg_kl_d = torch.sum(self._is_total_kl_d - excess_entropy) / self._num_examples

        inception_score = torch.exp(avg_kl_d).item()
        return inception_score

    @property
    def mu(self) -> torch.Tensor:
        if self._num_examples < 1:
            raise ValueError("No examples to evaluate.")
        return self._fid_total / self._num_examples

    @property
    def sigma(self) -> torch.Tensor:
        if self._num_examples < 1:
            raise ValueError("No examples to evaluate.")
        return get_covariance(self._fid_sigma, self._fid_total, self._num_examples)


FIDStatisticsType = PrecomputedFIDStatistics | FIDStatistics


def calc_fid(a: FIDStatisticsType, b: FIDStatisticsType) -> float:
    fid_eps = 1e-6

    mu_a, mu_b = a.mu.cpu(), b.mu.cpu()
    sigma_a, sigma_b = a.sigma.cpu(), b.sigma.cpu()

    diff = mu_a - mu_b

    # Product might be almost singular.
    covmean, _ = linalg.sqrtm(sigma_a.mm(sigma_b).numpy(), disp=False)
    # Numerical error might give slight imaginary component.
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError("Imaginary component {}".format(m))
        covmean = covmean.real

    tr_covmean = np.trace(covmean)

    if not np.isfinite(covmean).all():
        tr_covmean = np.sum(np.sqrt((
            (np.diag(sigma_a) * FID_EPS) * (np.diag(sigma_b) * FID_EPS))
            / (FID_EPS * FID_EPS)
        ))

    fid = float(
        diff.dot(diff).item()
        + torch.trace(sigma_a)
        + torch.trace(sigma_b)
        - 2 * tr_covmean
    )
    if torch.isnan(torch.tensor(fid)) or torch.isinf(torch.tensor(fid)):
        warnings.warn(
            "The product of covariance of train and test features is out of bounds."
        )

    return fid


__all__ = [
    "PrecomputedFIDStatistics",
    "FIDStatistics",
    "FIDStatisticsType",
    "calc_fid",
    "get_covariance",
]
