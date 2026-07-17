"""Uncertainty-aware ODE solver that reuses model evaluations.

Footnotes
---------
[^1]: Variance propagation defaults to the same Euler-style update as the
      evaluation utilities, but fixed-step Heun2 sampling can optionally use
      the dedicated Heun2 variance rule from
      ``docs/heun2_variance_propagation.md``.
[^2]: DOPRI5 integration reuses internal torchdiffeq helpers for the tableau,
      error control, and interpolation; this avoids reimplementing the method
      while keeping the uncertainty bookkeeping in one loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Tuple, Union

import torch
from models.aleatoric_output import AleatoricFlowOutput
from torch import Tensor
from torchdiffeq._impl.dopri5 import _DORMAND_PRINCE_SHAMPINE_TABLEAU, DPS_C_MID
from torchdiffeq._impl.interp import _interp_evaluate, _interp_fit
from torchdiffeq._impl.misc import (
    _compute_error_ratio,
    _optimal_step_size,
    _rms_norm,
    _select_initial_step,
    Perturb,
)
from torchdiffeq._impl.rk_common import _ButcherTableau, _runge_kutta_step

from flow_matching.solver.covariance_kernels import (
    Heun2CovarianceTerms,
    estimate_covariance_term_monte_carlo_from_mean_fn,
    estimate_heun2_covariance_terms_random_probes_from_mean_fns,
    estimate_covariance_term_random_probes_from_mean_fn,
)

from flow_matching.solver.solver import Solver
from flow_matching.solver.utils import (
    build_time_discretization,
    linear_interp,
    normalize_time,
    time_reached,
)
from flow_matching.utils import (
    autocast_context,
    compute_aleatoric_uncertainty,
    propagate_variance_euler,
    propagate_variance_heun2,
)


def estimate_covariance_term_random_probes(
    model: Callable[..., object],
    x_t: Tensor,
    t: Tensor,
    model_extras: Mapping[str, object],
    state_variance: Tensor,
    *,
    num_probes: int,
    autocast_dtype: Optional[str],
) -> Tensor:
    """
    Approximate diag(J_t) ⊙ Var[x_t] for a single variance field using random probes.
    """
    if num_probes <= 0:
        return torch.zeros_like(state_variance)

    def velocity_mean_fn(input_tensor: Tensor) -> Tensor:
        with autocast_context(input_tensor.device, dtype=autocast_dtype):
            prediction = model(x=input_tensor, t=t, **model_extras)
        if not hasattr(prediction, "mean"):
            raise ValueError("Model output must expose a 'mean' attribute.")
        return prediction.mean

    return estimate_covariance_term_random_probes_from_mean_fn(
        velocity_mean_fn=velocity_mean_fn,
        x_t=x_t,
        state_variance=state_variance,
        num_probes=num_probes,
    )


def estimate_covariance_term_monte_carlo(
    model: Callable[..., object],
    x_t: Tensor,
    t: Tensor,
    model_extras: Mapping[str, object],
    state_variance: Tensor,
    *,
    num_samples: int,
    autocast_dtype: Optional[str],
) -> Tensor:
    """Approximate diag(Cov[x_t, u_t]) using Monte Carlo samples."""
    if num_samples <= 0:
        return torch.zeros_like(state_variance)

    def velocity_mean_fn(input_tensor: Tensor) -> Tensor:
        with autocast_context(input_tensor.device, dtype=autocast_dtype):
            prediction = model(x=input_tensor, t=t, **model_extras)
        if not hasattr(prediction, "mean"):
            raise ValueError("Model output must expose a 'mean' attribute.")
        return prediction.mean

    return estimate_covariance_term_monte_carlo_from_mean_fn(
        velocity_mean_fn=velocity_mean_fn,
        x_t=x_t,
        state_variance=state_variance,
        num_samples=num_samples,
    )


def estimate_heun2_covariance_terms_random_probes(
    model: Callable[..., object],
    x_t: Tensor,
    x_pred: Tensor,
    t: Tensor,
    t_next: Tensor,
    model_extras: Mapping[str, object],
    state_variance: Tensor,
    stage1_velocity_variance: Tensor,
    *,
    dt: Tensor,
    num_probes: int,
    autocast_dtype: Optional[str],
) -> Heun2CovarianceTerms:
    """Approximate the Heun2 covariance terms using shared random probes."""
    if num_probes <= 0:
        return Heun2CovarianceTerms.zeros_like(state_variance)

    def stage1_velocity_mean_fn(input_tensor: Tensor) -> Tensor:
        with autocast_context(input_tensor.device, dtype=autocast_dtype):
            prediction = model(
                x=input_tensor,
                t=normalize_time(t, input_tensor),
                **model_extras,
            )
        if not hasattr(prediction, "mean"):
            raise ValueError("Model output must expose a 'mean' attribute.")
        return prediction.mean

    def stage2_velocity_mean_fn(input_tensor: Tensor) -> Tensor:
        with autocast_context(input_tensor.device, dtype=autocast_dtype):
            prediction = model(
                x=input_tensor,
                t=normalize_time(t_next, input_tensor),
                **model_extras,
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


def estimate_velocity_variance_monte_carlo(
    model: Callable[..., object],
    x_t: Tensor,
    t: Tensor,
    model_extras: Mapping[str, object],
    state_variance: Tensor,
    *,
    num_samples: int,
    autocast_dtype: Optional[str],
) -> Tensor:
    """Approximate Var[u_t] using Monte Carlo samples of x_t."""
    if num_samples <= 0:
        return torch.zeros_like(state_variance)
    if not torch.any(state_variance):
        return torch.zeros_like(state_variance)

    base_state = x_t.detach()
    std = torch.sqrt(torch.clamp(state_variance.detach(), min=0.0))
    t_in = normalize_time(t, base_state)
    sum_velocity = torch.zeros_like(base_state)
    sum_sq_velocity = torch.zeros_like(base_state)

    with torch.no_grad():
        for _ in range(num_samples):
            noise = torch.randn_like(std)
            sampled_state = base_state + noise * std
            with autocast_context(sampled_state.device, dtype=autocast_dtype):
                prediction = model(x=sampled_state, t=t_in, **model_extras)
            if not hasattr(prediction, "mean"):
                raise ValueError("Model output must expose a 'mean' attribute.")
            velocity = prediction.mean
            sum_velocity.add_(velocity)
            sum_sq_velocity.add_(velocity * velocity)

    mean_velocity = sum_velocity / float(num_samples)
    variance = sum_sq_velocity / float(num_samples) - mean_velocity * mean_velocity
    return torch.clamp(variance, min=0.0)


@dataclass
class UncertaintyResult:
    state_uncertainty: Tensor
    flow_uncertainty: Tensor
    internal_time_grid: Tensor


@dataclass
class UncertaintyTrajectory:
    states: Tensor
    time_grid: Tensor
    uncertainty: UncertaintyResult


class UncertaintyODESolver(Solver):
    """ODE solver that propagates aleatoric uncertainty alongside sampling."""

    def __init__(
        self,
        velocity_model: Union[Callable[..., object], torch.nn.Module],
        *,
        autocast_dtype: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.velocity_model = velocity_model
        self.autocast_dtype = autocast_dtype

    def sample(
        self,
        x_init: Tensor,
        step_size: Optional[float],
        method: str = "euler",
        atol: float = 1e-5,
        rtol: float = 1e-5,
        time_grid: Tensor = torch.tensor([0.0, 1.0]),
        return_intermediates: bool = False,
        enable_grad: bool = False,
        **model_extras,
    ) -> Tensor:
        result = self.sample_with_uncertainty(
            x_init=x_init,
            step_size=step_size,
            method=method,
            atol=atol,
            rtol=rtol,
            time_grid=time_grid,
            return_intermediates=return_intermediates,
            enable_grad=enable_grad,
            **model_extras,
        )
        return result.states

    def sample_with_uncertainty(
        self,
        *,
        x_init: Tensor,
        step_size: Optional[float],
        method: str = "euler",
        atol: float = 1e-5,
        rtol: float = 1e-5,
        time_grid: Tensor = torch.tensor([0.0, 1.0]),
        return_intermediates: bool = False,
        enable_grad: bool = False,
        store_uncertainty_trajectory: bool = True,
        covariance_mode: str = "zeros",
        covariance_probe_samples: Optional[int] = None,
        covariance_monte_carlo_samples: Optional[int] = None,
        velocity_variance_mode: str = "single",
        velocity_variance_monte_carlo_samples: Optional[int] = None,
        variance_propagation: str = "euler",
        uncertainty_update_interval: int = 1,
        uncertainty_start_step: int = 0,
        uncertainty_stop_steps_from_end: int = 0,
        **model_extras,
    ) -> UncertaintyTrajectory:
        valid_cov_modes = {"zeros", "random_probes", "monte_carlo"}
        if covariance_mode not in valid_cov_modes:
            raise ValueError(
                f"Unsupported covariance mode '{covariance_mode}'. "
                f"Use one of {sorted(valid_cov_modes)}."
            )
        probe_samples = int(covariance_probe_samples or 0)
        monte_carlo_samples = int(covariance_monte_carlo_samples or 0)
        velocity_mc_samples = int(velocity_variance_monte_carlo_samples or 0)
        velocity_variance_mode = velocity_variance_mode.lower()
        valid_velocity_modes = {"single", "total"}
        if velocity_variance_mode not in valid_velocity_modes:
            raise ValueError(
                f"Unsupported velocity variance mode '{velocity_variance_mode}'. "
                f"Use one of {sorted(valid_velocity_modes)}."
            )
        if covariance_mode == "random_probes" and probe_samples <= 0:
            raise ValueError(
                "covariance_probe_samples must be > 0 when covariance_mode is "
                "'random_probes'."
            )
        if covariance_mode == "monte_carlo" and monte_carlo_samples <= 0:
            raise ValueError(
                "covariance_monte_carlo_samples must be > 0 when covariance_mode "
                "is 'monte_carlo'."
            )
        if velocity_variance_mode == "total" and velocity_mc_samples <= 0:
            raise ValueError(
                "velocity_variance_monte_carlo_samples must be > 0 when "
                "velocity_variance_mode is 'total'."
            )
        variance_propagation = variance_propagation.lower()
        valid_variance_propagation = {"euler", "heun2"}
        if variance_propagation not in valid_variance_propagation:
            raise ValueError(
                f"Unsupported variance propagation '{variance_propagation}'. "
                f"Use one of {sorted(valid_variance_propagation)}."
            )

        method = method.lower()
        _validate_variance_propagation(
            variance_propagation=variance_propagation,
            method=method,
            covariance_mode=covariance_mode,
            velocity_variance_mode=velocity_variance_mode,
            uncertainty_update_interval=uncertainty_update_interval,
        )
        if method in {"euler", "midpoint", "heun2", "heun3", "rk4"}:
            return self._sample_fixed(
                x_init=x_init,
                step_size=step_size,
                method=method,
                time_grid=time_grid,
                return_intermediates=return_intermediates,
                enable_grad=enable_grad,
                store_uncertainty_trajectory=store_uncertainty_trajectory,
                covariance_mode=covariance_mode,
                covariance_probe_samples=probe_samples,
                covariance_monte_carlo_samples=monte_carlo_samples,
                velocity_variance_mode=velocity_variance_mode,
                velocity_variance_monte_carlo_samples=velocity_mc_samples,
                variance_propagation=variance_propagation,
                uncertainty_update_interval=uncertainty_update_interval,
                uncertainty_start_step=uncertainty_start_step,
                uncertainty_stop_steps_from_end=uncertainty_stop_steps_from_end,
                **model_extras,
            )
        if method == "dopri5":
            return self._sample_dopri5(
                x_init=x_init,
                atol=atol,
                rtol=rtol,
                time_grid=time_grid,
                return_intermediates=return_intermediates,
                enable_grad=enable_grad,
                store_uncertainty_trajectory=store_uncertainty_trajectory,
                covariance_mode=covariance_mode,
                covariance_probe_samples=probe_samples,
                covariance_monte_carlo_samples=monte_carlo_samples,
                velocity_variance_mode=velocity_variance_mode,
                velocity_variance_monte_carlo_samples=velocity_mc_samples,
                variance_propagation=variance_propagation,
                uncertainty_update_interval=uncertainty_update_interval,
                uncertainty_start_step=uncertainty_start_step,
                uncertainty_stop_steps_from_end=uncertainty_stop_steps_from_end,
                **model_extras,
            )
        raise ValueError(
            f"Unsupported method '{method}'. Use euler/midpoint/heun2/heun3/rk4 or "
            "dopri5."
        )

    def _sample_fixed(
        self,
        *,
        x_init: Tensor,
        step_size: Optional[float],
        method: str,
        time_grid: Tensor,
        return_intermediates: bool,
        enable_grad: bool,
        store_uncertainty_trajectory: bool,
        covariance_mode: str,
        covariance_probe_samples: int,
        covariance_monte_carlo_samples: int,
        velocity_variance_mode: str,
        velocity_variance_monte_carlo_samples: int,
        variance_propagation: str,
        uncertainty_update_interval: int,
        uncertainty_start_step: int,
        uncertainty_stop_steps_from_end: int,
        **model_extras,
    ) -> UncertaintyTrajectory:
        time_grid = time_grid.to(x_init.device)
        if time_grid.ndim != 1 or time_grid.numel() < 2:
            raise ValueError("time_grid must be a 1D tensor with at least 2 entries.")

        if not (
            torch.all(time_grid[1:] > time_grid[:-1])
            or torch.all(time_grid[1:] < time_grid[:-1])
        ):
            raise ValueError("time_grid must be strictly increasing or decreasing.")

        t_discretization = (
            time_grid
            if step_size is None
            else build_time_discretization(time_grid, step_size)
        )
        output_direct = step_size is None
        num_outputs = time_grid.numel()
        device = x_init.device

        if not store_uncertainty_trajectory and return_intermediates:
            raise ValueError(
                "store_uncertainty_trajectory=False requires return_intermediates=False."
            )
        if store_uncertainty_trajectory:
            state_uncertainty = torch.zeros(
                (num_outputs, *x_init.shape), device=device, dtype=x_init.dtype
            )
            flow_uncertainty = torch.zeros(
                (num_outputs, *x_init.shape), device=device, dtype=x_init.dtype
            )
        else:
            state_uncertainty = None
            flow_uncertainty = None
            last_state_uncertainty = torch.zeros_like(x_init)
            last_flow_uncertainty = torch.zeros_like(x_init)
        aleatoric_var = torch.zeros_like(x_init)
        mc_velocity_var = (
            torch.zeros_like(x_init) if velocity_variance_mode == "total" else None
        )

        if return_intermediates:
            states = torch.empty(
                (num_outputs, *x_init.shape), device=device, dtype=x_init.dtype
            )
            states[0] = x_init
        else:
            states = x_init

        pending_dt = 0.0
        steps_since_update = 0
        update_stride = max(1, uncertainty_update_interval)
        uncertainty_anchor_x_t: Optional[Tensor] = None
        uncertainty_anchor_t0: Optional[Tensor] = None
        uncertainty_anchor_mean_t: Optional[Tensor] = None
        uncertainty_anchor_aleatoric_t: Optional[Tensor] = None

        active_start_idx, active_stop_idx = _resolve_active_indices(
            num_outputs=num_outputs,
            start=uncertainty_start_step,
            stop_from_end=uncertainty_stop_steps_from_end,
        )
        direction = 1 if time_grid[-1] >= time_grid[0] else -1
        active_start_time = time_grid[active_start_idx]
        active_stop_time = time_grid[active_stop_idx]

        output_idx = 1
        x_t = x_init
        t0 = t_discretization[0]

        with torch.set_grad_enabled(enable_grad):
            initial_prediction = self._model_prediction(x_t, t0, **model_extras)
            self._validate_aleatoric_output(initial_prediction)
            mean_t, aleatoric_t = self._extract_components(initial_prediction)
            if velocity_variance_mode == "total" and mc_velocity_var is not None:
                per_sample_velocity = aleatoric_t + mc_velocity_var
            else:
                per_sample_velocity = aleatoric_t
            if store_uncertainty_trajectory:
                flow_uncertainty[0] = per_sample_velocity
            else:
                last_flow_uncertainty = per_sample_velocity

            for idx in range(t_discretization.numel() - 1):
                t1 = t_discretization[idx + 1]
                dt = t1 - t0
                dt_abs = float(torch.abs(dt))

                prediction = (
                    initial_prediction
                    if idx == 0
                    else self._model_prediction(x_t, t0, **model_extras)
                )
                mean_t, aleatoric_t = self._extract_components(prediction)

                within_window = _within_window(
                    t0, active_start_time, active_stop_time, direction
                )
                do_update = False
                diag_covariance = None
                heun2_covariances = None
                aleatoric_t_next = None
                if within_window:
                    if steps_since_update == 0:
                        uncertainty_anchor_x_t = x_t
                        uncertainty_anchor_t0 = t0
                        uncertainty_anchor_mean_t = mean_t
                        uncertainty_anchor_aleatoric_t = aleatoric_t
                    pending_dt += dt_abs
                    steps_since_update += 1
                    is_last_step = idx == t_discretization.numel() - 2
                    exiting_window = _exiting_window(t1, active_stop_time, direction)
                    do_update = steps_since_update >= update_stride or is_last_step
                    do_update = do_update or exiting_window
                    if do_update:
                        if variance_propagation == "heun2":
                            if (
                                uncertainty_anchor_x_t is None
                                or uncertainty_anchor_t0 is None
                                or uncertainty_anchor_mean_t is None
                                or uncertainty_anchor_aleatoric_t is None
                            ):
                                raise RuntimeError(
                                    "Heun2 variance propagation requires an uncertainty "
                                    "anchor for grouped updates."
                                )
                            effective_dt = t1 - uncertainty_anchor_t0
                            x_pred = (
                                uncertainty_anchor_x_t
                                + effective_dt * uncertainty_anchor_mean_t
                            )
                            prediction_end = self._model_prediction(
                                x_pred, t1, **model_extras
                            )
                            (
                                _,
                                aleatoric_t_next,
                            ) = self._extract_components(prediction_end)
                            if covariance_mode == "random_probes":
                                with torch.enable_grad():
                                    heun2_covariances = (
                                        estimate_heun2_covariance_terms_random_probes(
                                            model=self.velocity_model,
                                            x_t=uncertainty_anchor_x_t,
                                            x_pred=x_pred,
                                            t=uncertainty_anchor_t0,
                                            t_next=t1,
                                            model_extras=model_extras,
                                            state_variance=aleatoric_var,
                                            stage1_velocity_variance=(
                                                uncertainty_anchor_aleatoric_t
                                            ),
                                            dt=effective_dt,
                                            num_probes=covariance_probe_samples,
                                            autocast_dtype=self.autocast_dtype,
                                        )
                                    )
                            else:
                                heun2_covariances = Heun2CovarianceTerms.zeros_like(
                                    aleatoric_var
                                )
                        else:
                            diag_covariance = _compute_covariance_term(
                                model=self.velocity_model,
                                x_t=x_t,
                                t=t0,
                                model_extras=model_extras,
                                covariance_mode=covariance_mode,
                                covariance_probe_samples=covariance_probe_samples,
                                covariance_monte_carlo_samples=(
                                    covariance_monte_carlo_samples
                                ),
                                state_variance=aleatoric_var,
                                autocast_dtype=self.autocast_dtype,
                            )

                if do_update:
                    if variance_propagation == "heun2":
                        if aleatoric_t_next is None or heun2_covariances is None:
                            raise RuntimeError(
                                "Heun2 variance propagation requires stage-2 terms."
                            )
                        if uncertainty_anchor_aleatoric_t is None or uncertainty_anchor_t0 is None:
                            raise RuntimeError(
                                "Heun2 variance propagation requires an uncertainty anchor."
                            )
                        effective_dt = t1 - uncertainty_anchor_t0
                        aleatoric_var = propagate_variance_heun2(
                            aleatoric_var,
                            uncertainty_anchor_aleatoric_t,
                            aleatoric_t_next,
                            effective_dt,
                            covariance_x_k1=heun2_covariances.state_stage1,
                            covariance_x_k2=heun2_covariances.state_stage2,
                            covariance_k1_k2_state=(
                                heun2_covariances.stage_cross_state
                            ),
                            covariance_k1_k2_noise=(
                                heun2_covariances.stage_cross_noise
                            ),
                        )
                    else:
                        effective_dt = pending_dt * direction
                        velocity_variance_t = aleatoric_t
                        if (
                            velocity_variance_mode == "total"
                            and mc_velocity_var is not None
                        ):
                            mc_velocity_var = estimate_velocity_variance_monte_carlo(
                                model=self.velocity_model,
                                x_t=x_t,
                                t=t0,
                                model_extras=model_extras,
                                state_variance=aleatoric_var,
                                num_samples=velocity_variance_monte_carlo_samples,
                                autocast_dtype=self.autocast_dtype,
                            )
                            velocity_variance_t = aleatoric_t + mc_velocity_var
                        aleatoric_var = propagate_variance_euler(
                            aleatoric_var,
                            velocity_variance_t,
                            effective_dt,
                            covariance_term=diag_covariance,
                        )
                    pending_dt = 0.0
                    steps_since_update = 0
                    uncertainty_anchor_x_t = None
                    uncertainty_anchor_t0 = None
                    uncertainty_anchor_mean_t = None
                    uncertainty_anchor_aleatoric_t = None
                    if not store_uncertainty_trajectory:
                        last_state_uncertainty = aleatoric_var

                if velocity_variance_mode == "total" and mc_velocity_var is not None:
                    per_sample_velocity = aleatoric_t + mc_velocity_var
                else:
                    per_sample_velocity = aleatoric_t
                if not store_uncertainty_trajectory:
                    last_flow_uncertainty = per_sample_velocity

                x_next = _fixed_step_update(
                    method=method,
                    x_t=x_t,
                    t0=t0,
                    t1=t1,
                    dt=dt,
                    mean_t=mean_t,
                    model=self,
                    model_extras=model_extras,
                )

                if store_uncertainty_trajectory:
                    output_idx = _fill_outputs(
                        output_idx=output_idx,
                        num_outputs=num_outputs,
                        time_grid=time_grid,
                        t0=t0,
                        t1=t1,
                        x_t=x_t,
                        x_next=x_next,
                        output_direct=output_direct,
                        return_intermediates=return_intermediates,
                        states=states,
                        state_uncertainty=state_uncertainty,
                        flow_uncertainty=flow_uncertainty,
                        aleatoric_var=aleatoric_var,
                        per_sample_aleatoric=per_sample_velocity,
                        direction=direction,
                    )

                x_t = x_next
                t0 = t1

        if store_uncertainty_trajectory and output_idx < num_outputs:
            output_idx = _fill_outputs(
                output_idx=output_idx,
                num_outputs=num_outputs,
                time_grid=time_grid,
                t0=t0,
                t1=t0,
                x_t=x_t,
                x_next=x_t,
                output_direct=True,
                return_intermediates=return_intermediates,
                states=states,
                state_uncertainty=state_uncertainty,
                flow_uncertainty=flow_uncertainty,
                aleatoric_var=aleatoric_var,
                per_sample_aleatoric=flow_uncertainty[output_idx - 1],
                direction=direction,
            )
        if not store_uncertainty_trajectory:
            last_state_uncertainty = aleatoric_var
            state_uncertainty = last_state_uncertainty.unsqueeze(0)
            flow_uncertainty = last_flow_uncertainty.unsqueeze(0)

        if not return_intermediates:
            states = x_t

        internal_times = t_discretization.detach().clone()
        result = UncertaintyResult(
            state_uncertainty=state_uncertainty,
            flow_uncertainty=flow_uncertainty,
            internal_time_grid=internal_times,
        )
        return UncertaintyTrajectory(
            states=states, time_grid=time_grid, uncertainty=result
        )

    def _sample_dopri5(
        self,
        *,
        x_init: Tensor,
        atol: float,
        rtol: float,
        time_grid: Tensor,
        return_intermediates: bool,
        enable_grad: bool,
        store_uncertainty_trajectory: bool,
        covariance_mode: str,
        covariance_probe_samples: int,
        covariance_monte_carlo_samples: int,
        velocity_variance_mode: str,
        velocity_variance_monte_carlo_samples: int,
        variance_propagation: str,
        uncertainty_update_interval: int,
        uncertainty_start_step: int,
        uncertainty_stop_steps_from_end: int,
        **model_extras,
    ) -> UncertaintyTrajectory:
        time_grid = time_grid.to(x_init.device)
        if time_grid.ndim != 1 or time_grid.numel() < 2:
            raise ValueError("time_grid must be a 1D tensor with at least 2 entries.")
        if not (
            torch.all(time_grid[1:] > time_grid[:-1])
            or torch.all(time_grid[1:] < time_grid[:-1])
        ):
            raise ValueError("time_grid must be strictly increasing or decreasing.")

        direction = 1 if time_grid[-1] >= time_grid[0] else -1
        time_sign = 1.0 if direction > 0 else -1.0
        t_eval = time_grid * time_sign
        t_eval = t_eval.to(dtype=torch.float64)
        num_outputs = time_grid.numel()
        device = x_init.device

        if not store_uncertainty_trajectory and return_intermediates:
            raise ValueError(
                "store_uncertainty_trajectory=False requires return_intermediates=False."
            )
        if store_uncertainty_trajectory:
            state_uncertainty = torch.zeros(
                (num_outputs, *x_init.shape), device=device, dtype=x_init.dtype
            )
            flow_uncertainty = torch.zeros(
                (num_outputs, *x_init.shape), device=device, dtype=x_init.dtype
            )
        else:
            state_uncertainty = None
            flow_uncertainty = None
            last_state_uncertainty = torch.zeros_like(x_init)
            last_flow_uncertainty = torch.zeros_like(x_init)
        aleatoric_var = torch.zeros_like(x_init)
        mc_velocity_var = (
            torch.zeros_like(x_init) if velocity_variance_mode == "total" else None
        )

        if return_intermediates:
            states = torch.empty(
                (num_outputs, *x_init.shape), device=device, dtype=x_init.dtype
            )
            states[0] = x_init
        else:
            states = x_init

        active_start_idx, active_stop_idx = _resolve_active_indices(
            num_outputs=num_outputs,
            start=uncertainty_start_step,
            stop_from_end=uncertainty_stop_steps_from_end,
        )
        active_start_time = t_eval[active_start_idx]
        active_stop_time = t_eval[active_stop_idx]

        update_stride = max(1, uncertainty_update_interval)
        pending_dt = 0.0
        steps_since_update = 0

        rtol_t = torch.as_tensor(rtol, dtype=t_eval.dtype, device=device)
        atol_t = torch.as_tensor(atol, dtype=t_eval.dtype, device=device)

        tableau = _ButcherTableau(
            alpha=_DORMAND_PRINCE_SHAMPINE_TABLEAU.alpha.to(
                device=device, dtype=x_init.dtype
            ),
            beta=[
                b.to(device=device, dtype=x_init.dtype)
                for b in _DORMAND_PRINCE_SHAMPINE_TABLEAU.beta
            ],
            c_sol=_DORMAND_PRINCE_SHAMPINE_TABLEAU.c_sol.to(
                device=device, dtype=x_init.dtype
            ),
            c_error=_DORMAND_PRINCE_SHAMPINE_TABLEAU.c_error.to(
                device=device, dtype=x_init.dtype
            ),
        )
        mid = DPS_C_MID.to(device=device, dtype=x_init.dtype)

        t0 = t_eval[0]
        t_end = t_eval[-1]
        x_t = x_init
        output_idx = 1
        internal_times: List[Tensor] = [t0 * time_sign]

        with torch.set_grad_enabled(enable_grad):
            prediction = self._model_prediction(x_t, t0 * time_sign, **model_extras)
            self._validate_aleatoric_output(prediction)
            mean_start, aleatoric_start = self._extract_components(prediction)
            if velocity_variance_mode == "total" and mc_velocity_var is not None:
                per_sample_velocity = aleatoric_start + mc_velocity_var
            else:
                per_sample_velocity = aleatoric_start
            if store_uncertainty_trajectory:
                flow_uncertainty[0] = per_sample_velocity
            else:
                last_flow_uncertainty = per_sample_velocity
            f0 = mean_start * time_sign

            def _initial_func(t: Tensor, y: Tensor) -> Tensor:
                pred = self._model_prediction(y, t * time_sign, **model_extras)
                return self._extract_mean(pred) * time_sign

            dt = _select_initial_step(
                _initial_func,
                t0,
                x_t,
                4,
                rtol_t,
                atol_t,
                _rms_norm,
                f0=f0,
            )

            n_steps = 0
            max_steps = 2**31 - 1
            min_step = torch.as_tensor(0.0, dtype=t_eval.dtype, device=device)
            max_step = torch.as_tensor(float("inf"), dtype=t_eval.dtype, device=device)
            safety = torch.as_tensor(0.9, dtype=t_eval.dtype, device=device)
            ifactor = torch.as_tensor(10.0, dtype=t_eval.dtype, device=device)
            dfactor = torch.as_tensor(0.2, dtype=t_eval.dtype, device=device)

            while t0 < t_end:
                n_steps += 1
                if n_steps > max_steps:
                    raise RuntimeError("Maximum number of steps exceeded in dopri5.")

                dt = dt.clamp(min_step, max_step)
                dt = torch.min(dt, t_end - t0)
                t1 = t0 + dt
                end_cache: Dict[str, Tensor] = {}

                def func(
                    t_stage: Tensor, y_stage: Tensor, perturb: Perturb = Perturb.NONE
                ) -> Tensor:
                    pred = self._model_prediction(
                        y_stage, t_stage * time_sign, **model_extras
                    )
                    mean_stage = self._extract_mean(pred)
                    if perturb is Perturb.PREV:
                        end_cache["aleatoric"] = self._extract_aleatoric(pred)
                        end_cache["mean"] = mean_stage
                    return mean_stage * time_sign

                y1, f1, y1_error, k = _runge_kutta_step(
                    func, x_t, f0, t0, dt, t1, tableau=tableau
                )
                error_ratio = _compute_error_ratio(
                    y1_error, rtol_t, atol_t, x_t, y1, _rms_norm
                )
                accept_step = error_ratio <= 1
                if dt <= min_step:
                    accept_step = True

                if accept_step:
                    dt_abs = float(dt)
                    within_window = _within_window(
                        t0, active_start_time, active_stop_time, 1
                    )
                    do_update = False
                    diag_covariance = None
                    if within_window:
                        pending_dt += dt_abs
                        steps_since_update += 1
                        exiting_window = _exiting_window(t1, active_stop_time, 1)
                        do_update = steps_since_update >= update_stride
                        do_update = do_update or exiting_window or t1 >= t_end
                        if do_update:
                            diag_covariance = _compute_covariance_term(
                                model=self.velocity_model,
                                x_t=x_t,
                                t=t0 * time_sign,
                                model_extras=model_extras,
                                covariance_mode=covariance_mode,
                                covariance_probe_samples=covariance_probe_samples,
                                covariance_monte_carlo_samples=(
                                    covariance_monte_carlo_samples
                                ),
                                state_variance=aleatoric_var,
                                autocast_dtype=self.autocast_dtype,
                            )

                    if do_update:
                        effective_dt = pending_dt * time_sign
                        velocity_variance_t = aleatoric_start
                        if (
                            velocity_variance_mode == "total"
                            and mc_velocity_var is not None
                        ):
                            mc_velocity_var = estimate_velocity_variance_monte_carlo(
                                model=self.velocity_model,
                                x_t=x_t,
                                t=t0 * time_sign,
                                model_extras=model_extras,
                                state_variance=aleatoric_var,
                                num_samples=velocity_variance_monte_carlo_samples,
                                autocast_dtype=self.autocast_dtype,
                            )
                            velocity_variance_t = aleatoric_start + mc_velocity_var
                        aleatoric_var = propagate_variance_euler(
                            aleatoric_var,
                            velocity_variance_t,
                            effective_dt,
                            covariance_term=diag_covariance,
                        )
                        pending_dt = 0.0
                        steps_since_update = 0
                        if not store_uncertainty_trajectory:
                            last_state_uncertainty = aleatoric_var

                    dt_y = dt.to(dtype=x_t.dtype)
                    interp_coeff = _interp_fit(
                        x_t,
                        y1,
                        x_t + torch.sum(k * (dt_y * mid), dim=-1).view_as(x_t),
                        k[..., 0],
                        k[..., -1],
                        dt_y,
                    )

                    if store_uncertainty_trajectory:
                        if (
                            velocity_variance_mode == "total"
                            and mc_velocity_var is not None
                        ):
                            per_sample_velocity = aleatoric_start + mc_velocity_var
                        else:
                            per_sample_velocity = aleatoric_start
                        output_idx = _fill_outputs(
                            output_idx=output_idx,
                            num_outputs=num_outputs,
                            time_grid=t_eval,
                            t0=t0,
                            t1=t1,
                            x_t=x_t,
                            x_next=y1,
                            output_direct=False,
                            return_intermediates=return_intermediates,
                            states=states,
                            state_uncertainty=state_uncertainty,
                            flow_uncertainty=flow_uncertainty,
                            aleatoric_var=aleatoric_var,
                            per_sample_aleatoric=per_sample_velocity,
                            direction=1,
                            interp_coeff=interp_coeff,
                        )

                    x_t = y1
                    t0 = t1
                    f0 = f1
                    aleatoric_start = end_cache.get("aleatoric", aleatoric_start)
                    mean_start = end_cache.get("mean", mean_start)
                    if not store_uncertainty_trajectory:
                        if (
                            velocity_variance_mode == "total"
                            and mc_velocity_var is not None
                        ):
                            last_flow_uncertainty = aleatoric_start + mc_velocity_var
                        else:
                            last_flow_uncertainty = aleatoric_start
                    internal_times.append(t0 * time_sign)

                dt = _optimal_step_size(dt, error_ratio, safety, ifactor, dfactor, 5)

        if store_uncertainty_trajectory and output_idx < num_outputs:
            output_idx = _fill_outputs(
                output_idx=output_idx,
                num_outputs=num_outputs,
                time_grid=t_eval,
                t0=t0,
                t1=t0,
                x_t=x_t,
                x_next=x_t,
                output_direct=True,
                return_intermediates=return_intermediates,
                states=states,
                state_uncertainty=state_uncertainty,
                flow_uncertainty=flow_uncertainty,
                aleatoric_var=aleatoric_var,
                per_sample_aleatoric=flow_uncertainty[output_idx - 1],
                direction=1,
            )
        if not store_uncertainty_trajectory:
            last_state_uncertainty = aleatoric_var
            state_uncertainty = last_state_uncertainty.unsqueeze(0)
            flow_uncertainty = last_flow_uncertainty.unsqueeze(0)

        if not return_intermediates:
            states = x_t

        internal_times_tensor = torch.stack(internal_times)
        result = UncertaintyResult(
            state_uncertainty=state_uncertainty,
            flow_uncertainty=flow_uncertainty,
            internal_time_grid=internal_times_tensor,
        )
        return UncertaintyTrajectory(
            states=states, time_grid=time_grid, uncertainty=result
        )

    def _model_prediction(self, x: Tensor, t: Union[Tensor, float], **extras) -> object:
        t_in = normalize_time(t, x)
        with autocast_context(x.device, dtype=self.autocast_dtype):
            return self.velocity_model(x=x, t=t_in, **extras)

    def _validate_aleatoric_output(self, prediction: object) -> None:
        if not isinstance(prediction, AleatoricFlowOutput):
            raise ValueError(
                "Velocity model must return AleatoricFlowOutput for aleatoric "
                f"uncertainty sampling. Got {type(prediction).__name__}."
            )

    def _extract_mean(self, prediction: object) -> Tensor:
        if hasattr(prediction, "mean"):
            return prediction.mean
        if torch.is_tensor(prediction):
            return prediction
        raise ValueError("Model output must expose a 'mean' attribute.")

    def _extract_aleatoric(self, prediction: object) -> Tensor:
        if not hasattr(prediction, "log_sigma"):
            raise ValueError(
                "Model output must expose a 'log_sigma' attribute for aleatoric flow."
            )
        decomposition = compute_aleatoric_uncertainty(prediction)
        return decomposition.aleatoric.to(dtype=decomposition.mean.dtype)

    def _extract_components(self, prediction: object) -> Tuple[Tensor, Tensor]:
        mean = self._extract_mean(prediction)
        aleatoric = self._extract_aleatoric(prediction)
        return mean.to(dtype=mean.dtype), aleatoric


def _within_window(t: Tensor, start: Tensor, stop: Tensor, direction: int) -> bool:
    if direction > 0:
        return bool((t >= start) and (t < stop))
    return bool((t <= start) and (t > stop))


def _exiting_window(t_next: Tensor, stop: Tensor, direction: int) -> bool:
    if direction > 0:
        return bool(t_next >= stop)
    return bool(t_next <= stop)


def _resolve_active_indices(
    *, num_outputs: int, start: int, stop_from_end: int
) -> Tuple[int, int]:
    if start < 0 or start >= num_outputs:
        raise ValueError("uncertainty_start_step must satisfy 0 <= start < num_steps.")
    if stop_from_end < 0 or stop_from_end >= num_outputs:
        raise ValueError(
            "uncertainty_stop_steps_from_end must satisfy 0 <= value < num_steps."
        )
    active_stop_idx = max(start, min(num_outputs - 1, num_outputs - 1 - stop_from_end))
    return start, active_stop_idx


def _validate_variance_propagation(
    *,
    variance_propagation: str,
    method: str,
    covariance_mode: str,
    velocity_variance_mode: str,
    uncertainty_update_interval: int,
) -> None:
    if variance_propagation == "euler":
        return
    if method != "heun2":
        raise ValueError(
            "variance_propagation='heun2' is only supported when method='heun2'."
        )
    if covariance_mode == "monte_carlo":
        raise ValueError(
            "variance_propagation='heun2' does not support covariance_mode="
            "'monte_carlo'. Use 'zeros' or 'random_probes'."
        )
    if velocity_variance_mode != "single":
        raise ValueError(
            "variance_propagation='heun2' currently requires "
            "velocity_variance_mode='single'."
        )


def _fixed_step_update(
    *,
    method: str,
    x_t: Tensor,
    t0: Tensor,
    t1: Tensor,
    dt: Tensor,
    mean_t: Tensor,
    model: UncertaintyODESolver,
    model_extras: Mapping[str, object],
) -> Tensor:
    if method == "euler":
        return x_t + dt * mean_t
    if method == "midpoint":
        half_dt = 0.5 * dt
        x_mid = x_t + half_dt * mean_t
        pred_mid = model._model_prediction(x_mid, t0 + half_dt, **model_extras)
        mean_mid = model._extract_mean(pred_mid)
        return x_t + dt * mean_mid
    if method == "heun2":
        # Sampling must use the stage-2 mean from the current one-step predictor,
        # not the grouped uncertainty anchor used by Heun2 variance propagation.
        x_pred = x_t + dt * mean_t
        pred_end = model._model_prediction(x_pred, t1, **model_extras)
        mean_end = model._extract_mean(pred_end)
        return x_t + 0.5 * dt * (mean_t + mean_end)
    if method == "heun3":
        one_third = dt / 3.0
        two_thirds = dt * 2.0 / 3.0
        x_stage = x_t + one_third * mean_t
        pred_stage = model._model_prediction(x_stage, t0 + one_third, **model_extras)
        mean_stage = model._extract_mean(pred_stage)
        x_stage = x_t + two_thirds * mean_stage
        pred_stage2 = model._model_prediction(x_stage, t0 + two_thirds, **model_extras)
        mean_stage2 = model._extract_mean(pred_stage2)
        return x_t + dt * (0.25 * mean_t + 0.75 * mean_stage2)
    if method == "rk4":
        half_dt = 0.5 * dt
        pred_k2 = model._model_prediction(
            x_t + half_dt * mean_t, t0 + half_dt, **model_extras
        )
        k2 = model._extract_mean(pred_k2)
        pred_k3 = model._model_prediction(
            x_t + half_dt * k2, t0 + half_dt, **model_extras
        )
        k3 = model._extract_mean(pred_k3)
        pred_k4 = model._model_prediction(x_t + dt * k3, t1, **model_extras)
        k4 = model._extract_mean(pred_k4)
        return x_t + (mean_t + 2 * (k2 + k3) + k4) * (dt / 6.0)
    raise ValueError(f"Unsupported fixed-step method '{method}'.")


def _compute_covariance_term(
    *,
    model: Callable[..., object],
    x_t: Tensor,
    t: Tensor,
    model_extras: Mapping[str, object],
    covariance_mode: str,
    covariance_probe_samples: int,
    covariance_monte_carlo_samples: int,
    state_variance: Tensor,
    autocast_dtype: Optional[str],
) -> Tensor:
    if covariance_mode == "random_probes" and covariance_probe_samples > 0:
        with torch.enable_grad():
            return estimate_covariance_term_random_probes(
                model=model,
                x_t=x_t,
                t=normalize_time(t, x_t),
                model_extras=model_extras,
                state_variance=state_variance,
                num_probes=covariance_probe_samples,
                autocast_dtype=autocast_dtype,
            )
    if covariance_mode == "monte_carlo" and covariance_monte_carlo_samples > 0:
        return estimate_covariance_term_monte_carlo(
            model=model,
            x_t=x_t,
            t=normalize_time(t, x_t),
            model_extras=model_extras,
            state_variance=state_variance,
            num_samples=covariance_monte_carlo_samples,
            autocast_dtype=autocast_dtype,
        )
    return torch.zeros_like(state_variance)


def _fill_outputs(
    *,
    output_idx: int,
    num_outputs: int,
    time_grid: Tensor,
    t0: Tensor,
    t1: Tensor,
    x_t: Tensor,
    x_next: Tensor,
    output_direct: bool,
    return_intermediates: bool,
    states: Tensor,
    state_uncertainty: Tensor,
    flow_uncertainty: Tensor,
    aleatoric_var: Tensor,
    per_sample_aleatoric: Tensor,
    direction: int,
    interp_coeff: Optional[List[Tensor]] = None,
) -> int:
    while output_idx < num_outputs and time_reached(
        time_grid[output_idx], t1, direction
    ):
        if return_intermediates:
            if output_direct:
                states[output_idx] = x_next
            elif interp_coeff is not None:
                states[output_idx] = _interp_evaluate(
                    interp_coeff, t0, t1, time_grid[output_idx]
                )
            else:
                states[output_idx] = linear_interp(
                    x_t, x_next, t0, t1, time_grid[output_idx]
                )

        state_uncertainty[output_idx] = aleatoric_var
        flow_uncertainty[output_idx] = per_sample_aleatoric

        output_idx += 1
    return output_idx


__all__ = ("UncertaintyODESolver", "UncertaintyResult", "UncertaintyTrajectory")
