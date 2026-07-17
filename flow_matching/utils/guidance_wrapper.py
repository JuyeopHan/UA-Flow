"""Model wrapper supporting classifier, uncertainty, and classifier-free guidance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Literal, Optional, TYPE_CHECKING

import torch
import torch.nn.functional as F

from torch import Tensor
from torch.nn import Module

from flow_matching.utils.model_wrapper import ModelWrapper
from flow_matching.utils.utils import autocast_context, gradient

if TYPE_CHECKING:
    # Imported only for type checking to avoid circular imports at runtime.
    from flow_matching.path.scheduler.scheduler import Scheduler

GuidanceType = Literal["none", "classifier", "variance"]
VarianceGuidanceObjective = Literal[
    "mean_variance",
    "mean_quadratic",
    "mean_log_sigma",
    "max_variance",
    "threshold_variance",
]


@dataclass
class GuidanceConfig:
    """Configuration for guidance-aware sampling.

    Attributes:
        guidance_type (GuidanceType): Guidance source, either ``"classifier"`` or variance-based ``"variance"`` (``"none"`` disables guidance).
        objective (VarianceGuidanceObjective): Variance objective matching options A--E in the research note.
        scale (float): Guidance scale (``w`` in the note); sign controls variance increase/reduction.
        interval (int): Apply guidance every ``interval`` model evaluations.
        start_step (int): First function evaluation (NFE) where guidance is active.
        end_step (Optional[int]): Stop applying guidance once ``call_idx >= end_step``. ``None`` means no cap.
        min_time (float): Only apply guidance when ``t >= min_time``.
        max_time (float): Only apply guidance when ``t <= max_time``.
        variance_threshold (float): Threshold for option E (``threshold_variance``).
        classifier_fn (Optional[Callable[[Tensor, Tensor, dict], Tensor]]): Callable producing per-sample log-probabilities or logits for classifier guidance.
        scheduler (Optional[Scheduler]): Probability-path scheduler used to compute the ``b_t`` factor for classifier guidance.
        clamp_guidance_norm (Optional[float]): Optional per-sample norm cap for the added guidance term.
        target_key (str): Key in conditioning containing labels for classifier guidance.
        reverse_time (bool): Flip guidance sign when sampling runs from t=1→0 (e.g., LFM reverse-time grids).
    """

    guidance_type: GuidanceType = "none"
    objective: VarianceGuidanceObjective = "mean_variance"
    scale: float = 0.0
    interval: int = 1
    start_step: int = 0
    end_step: Optional[int] = None
    min_time: float = 0.0
    max_time: float = 1.0
    variance_threshold: float = 0.0
    classifier_fn: Optional[Callable[[Tensor, Tensor, dict], Tensor]] = None
    scheduler: Optional[Scheduler] = None
    clamp_guidance_norm: Optional[float] = None
    target_key: str = "label"
    reverse_time: bool = False


def _normalize_time(t: Tensor, x: Tensor) -> Tensor:
    if t.dim() == 0:
        return torch.full((x.shape[0],), float(t), device=x.device, dtype=x.dtype)
    return t


def _extract_conditioning(extras: Dict) -> Dict:
    if "extra" in extras and isinstance(extras["extra"], dict):
        return extras["extra"]
    return {k: v for k, v in extras.items() if k != "extra"}


def _split_prediction(
    prediction, require_sigma: bool = False
) -> tuple[Tensor, Optional[Tensor]]:
    if hasattr(prediction, "mean"):
        velocity = prediction.mean
    else:
        velocity = prediction

    log_sigma = None
    if hasattr(prediction, "log_sigma"):
        log_sigma = prediction.log_sigma
    elif hasattr(prediction, "sigma"):
        log_sigma = torch.log(torch.clamp(prediction.sigma, min=1e-12))
    elif require_sigma:
        raise ValueError(
            "Variance guidance requested but the model output does not include (log_)sigma."
        )

    return velocity, log_sigma


class GuidedModelWrapper(ModelWrapper):
    """Wrap a velocity model with configurable guidance."""

    def __init__(
        self,
        model: Module,
        config: GuidanceConfig,
        *,
        autocast_dtype: Optional[str] = None,
    ) -> None:
        super().__init__(model)
        self.config = config
        self.call_counter = 0
        self.autocast_dtype = autocast_dtype

    def forward(self, x: Tensor, t: Tensor, **extras) -> Tensor:
        cfg = self.config
        conditioning = _extract_conditioning(extras)

        apply_guidance = self._should_apply_guidance(t)
        self.call_counter += 1

        grad_context = torch.enable_grad() if apply_guidance else torch.no_grad()
        with grad_context:
            x_in = x.detach()
            if apply_guidance:
                x_in = x_in.requires_grad_(True)

            t_in = _normalize_time(t, x_in)

            with autocast_context(x.device, dtype=self.autocast_dtype):
                prediction = self.model(x=x_in, t=t_in, extra=conditioning)
            velocity, log_sigma = _split_prediction(
                prediction,
                require_sigma=apply_guidance and cfg.guidance_type == "variance",
            )

            if not apply_guidance or cfg.scale == 0.0 or cfg.guidance_type == "none":
                return velocity.detach()

            if cfg.guidance_type == "classifier":
                guidance = self._classifier_guidance(
                    x=x_in, t=t_in, conditioning=conditioning
                )
            elif cfg.guidance_type == "variance":
                guidance = self._variance_guidance(x=x_in, log_sigma=log_sigma, t=t_in)
            else:
                guidance = torch.zeros_like(velocity)

            guidance = self._guidance_sign() * self._maybe_clip_guidance(guidance)
            guided_velocity = velocity + guidance

        return guided_velocity.detach()

    def reset_counter(self) -> None:
        self.call_counter = 0

    def get_nfe(self) -> int:
        return self.call_counter

    def _should_apply_guidance(self, t: Tensor) -> bool:
        cfg = self.config
        if cfg.guidance_type == "none" or cfg.scale == 0.0:
            return False
        step = self.call_counter
        if step < cfg.start_step:
            return False
        if cfg.end_step is not None and step >= cfg.end_step:
            return False
        interval = max(1, cfg.interval)
        if (step - cfg.start_step) % interval != 0:
            return False
        t_min = torch.as_tensor(cfg.min_time, device=t.device, dtype=t.dtype)
        t_max = torch.as_tensor(cfg.max_time, device=t.device, dtype=t.dtype)
        if t.min() < t_min or t.max() > t_max:
            return False
        return True

    def _classifier_guidance(self, x: Tensor, t: Tensor, conditioning: dict) -> Tensor:
        cfg = self.config
        if cfg.classifier_fn is None:
            raise ValueError("classifier_fn must be set for classifier guidance.")

        logits_or_logp = cfg.classifier_fn(x, t, conditioning)
        if logits_or_logp.dim() == 1 or (
            logits_or_logp.dim() == 2 and logits_or_logp.shape[1] == 1
        ):
            selected_logp = logits_or_logp.view(-1)
        else:
            labels = conditioning.get(cfg.target_key, None)
            if labels is None:
                raise ValueError(
                    f"Expected labels in extras['{cfg.target_key}'] for classifier guidance."
                )
            log_probs = F.log_softmax(logits_or_logp, dim=1)
            selected_logp = log_probs.gather(1, labels.view(-1, 1)).squeeze(1)

        grad_logp = gradient(selected_logp.sum(), x)
        b_t = self._classifier_coefficient(t)
        b_t = b_t.view(-1, *([1] * (grad_logp.dim() - 1)))

        return cfg.scale * b_t * grad_logp

    def _classifier_coefficient(self, t: Tensor) -> Tensor:
        cfg = self.config
        if cfg.scheduler is None:
            return torch.ones_like(t)
        sched = cfg.scheduler(t)
        alpha_t = sched.alpha_t
        sigma_t = sched.sigma_t
        d_alpha_t = sched.d_alpha_t
        d_sigma_t = sched.d_sigma_t
        eps = torch.as_tensor(1e-8, device=t.device, dtype=t.dtype)
        return -(
            d_sigma_t * sigma_t * alpha_t - d_alpha_t * sigma_t.pow(2)
        ) / torch.clamp(alpha_t, min=eps)

    def _variance_guidance(
        self, x: Tensor, log_sigma: Optional[Tensor], t: Tensor
    ) -> Tensor:
        if log_sigma is None:
            raise ValueError(
                "Variance guidance requires model outputs with a log_sigma attribute."
            )
        variance = torch.exp(2.0 * log_sigma)

        score = self._variance_score(variance=variance, log_sigma=log_sigma)
        grad_score = gradient(score.sum(), x)
        b_t = self._classifier_coefficient(t)
        b_t = b_t.view(-1, *([1] * (grad_score.dim() - 1)))
        return self.config.scale * b_t * grad_score

    def _variance_score(self, variance: Tensor, log_sigma: Tensor) -> Tensor:
        cfg = self.config
        batch = variance.shape[0]
        log_sigma_flat = log_sigma.view(batch, -1)
        variance_flat = variance.view(batch, -1)

        if cfg.objective == "mean_variance":
            score = -torch.pow(variance_flat.mean(dim=1), 2)
        elif cfg.objective == "mean_std":
            score = -torch.pow(torch.exp(log_sigma_flat).mean(dim=1), 2)
        elif cfg.objective == "mean_quadratic":
            score = -torch.pow(torch.pow(variance_flat, 2).mean(dim=1), 2)
        else:
            raise ValueError(f"Unknown variance guidance objective '{cfg.objective}'.")
        return score

    def _maybe_clip_guidance(self, guidance: Tensor) -> Tensor:
        clamp_norm = self.config.clamp_guidance_norm
        if clamp_norm is None:
            return guidance
        flat = guidance.view(guidance.shape[0], -1)
        norms = flat.norm(dim=1).clamp_min(1e-12)
        factors = (clamp_norm / norms).clamp(max=1.0)
        reshape_dims = (guidance.shape[0],) + (1,) * (guidance.dim() - 1)
        return guidance * factors.view(reshape_dims)

    def _guidance_sign(self) -> float:
        return -1.0 if self.config.reverse_time else 1.0
