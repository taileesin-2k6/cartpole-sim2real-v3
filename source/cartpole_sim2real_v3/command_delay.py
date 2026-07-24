"""Reset-safe fixed-step command delay for Cartpole Sim2Real V3."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.utils import DelayBuffer


def validate_fixed_delay_config(command_delay_s: float, physics_dt_s: float) -> int:
    """Validate and convert an exactly representable non-negative fixed delay."""
    if physics_dt_s <= 0.0:
        raise ValueError("physics_dt_s must be positive")
    if command_delay_s < 0.0:
        raise ValueError("command_delay_s cannot be negative")
    steps_float = command_delay_s / physics_dt_s
    steps = int(round(steps_float))
    if abs(steps_float - steps) > 1.0e-9:
        raise ValueError(
            "command_delay_s must be an integer number of physics ticks; "
            f"got {command_delay_s} / {physics_dt_s} = {steps_float}"
        )
    return steps


def validate_actuator_delay_contract(
    metadata: dict,
    *,
    runtime_command_delay_s: float,
    runtime_physics_dt_s: float,
    runtime_allowed_steps: Sequence[int] | None = None,
) -> None:
    """Fail fast when an actuator artifact was built against another timing contract.

    ``command_delay_s`` remains the nominal artifact delay.  Randomized runtime
    support is checked separately so an artifact trained at two ticks can be
    used with the approved one/two-tick categorical runtime, while an artifact
    that only supports a different delay is rejected.
    """
    required = {
        "schema_version",
        "command_delay_s",
        "command_delay_steps",
        "physics_dt_s",
        "command_delay_definition",
        "input_pwm_field",
    }
    missing = sorted(required - metadata.keys())
    if missing:
        raise ValueError(f"Actuator artifact delay contract missing fields: {missing}")
    runtime_steps = validate_fixed_delay_config(runtime_command_delay_s, runtime_physics_dt_s)
    expected_allowed_steps = tuple(
        sorted({runtime_steps} if runtime_allowed_steps is None else runtime_allowed_steps)
    )
    if not expected_allowed_steps or any(step < 0 for step in expected_allowed_steps):
        raise ValueError("runtime_allowed_steps must contain non-negative integer ticks")
    if runtime_steps not in expected_allowed_steps:
        raise ValueError("runtime nominal delay must be included in runtime_allowed_steps")
    expected = {
        "command_delay_s": runtime_command_delay_s,
        "command_delay_steps": runtime_steps,
        "physics_dt_s": runtime_physics_dt_s,
        "command_delay_definition": "pi_send_to_esp_first_pwm_write",
        "input_pwm_field": "pwm_applied",
    }
    for key, value in expected.items():
        actual = metadata[key]
        if isinstance(value, float):
            matches = abs(float(actual) - value) <= 1.0e-12
        else:
            matches = actual == value
        if not matches:
            raise ValueError(f"Actuator artifact {key} mismatch: artifact={actual!r}, runtime={value!r}")

    artifact_nominal_steps = int(metadata.get("command_delay_nominal_steps", metadata["command_delay_steps"]))
    if artifact_nominal_steps != runtime_steps:
        raise ValueError(
            "Actuator artifact command_delay_nominal_steps mismatch: "
            f"artifact={artifact_nominal_steps!r}, runtime={runtime_steps!r}"
        )
    artifact_allowed_steps = tuple(
        sorted({int(step) for step in metadata.get("command_delay_allowed_steps", (metadata["command_delay_steps"],))})
    )
    if artifact_allowed_steps != expected_allowed_steps:
        raise ValueError(
            "Actuator artifact command_delay_allowed_steps mismatch: "
            f"artifact={list(artifact_allowed_steps)!r}, runtime={list(expected_allowed_steps)!r}"
        )


def apply_outward_rail_safety(
    delayed_pwm: torch.Tensor, cart_position: torch.Tensor, soft_limit_m: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero only commands that would drive farther beyond a soft rail limit."""
    blocked = ((cart_position >= soft_limit_m) & (delayed_pwm > 0.0)) | (
        (cart_position <= -soft_limit_m) & (delayed_pwm < 0.0)
    )
    return torch.where(blocked, torch.zeros_like(delayed_pwm), delayed_pwm), blocked


class ResetSafeDelayBuffer:
    """Wrap IsaacLab's delay buffer with reset-safe, per-environment lag.

    IsaacLab returns the newest entry while a freshly reset buffer contains fewer
    entries than its configured lag. For an actuator command this would apply the
    first post-reset command immediately. This wrapper preserves a true fixed lag
    by returning zero until the requested history exists.
    """

    def __init__(self, delay_steps: int | torch.Tensor, batch_size: int, device: str) -> None:
        values = torch.as_tensor(delay_steps, device=device, dtype=torch.long)
        if values.ndim == 0:
            values = values.expand(batch_size).clone()
        elif values.shape != (batch_size,):
            raise ValueError(f"delay_steps must be a scalar or shape ({batch_size},)")
        if torch.any(values < 0):
            raise ValueError("delay_steps cannot be negative")
        self._delay_steps = values
        self.delay_steps = int(values[0].item()) if torch.all(values == values[0]) else values.clone()
        self._buffer = DelayBuffer(int(values.max().item()), batch_size, device=device)
        self._buffer.set_time_lag(values)
        self._fill_count = torch.zeros(batch_size, dtype=torch.long, device=device)

    @property
    def delay_steps_by_env(self) -> torch.Tensor:
        return self._delay_steps

    def set_delay_steps(
        self, delay_steps: int | torch.Tensor, batch_ids: Sequence[int] | torch.Tensor | None = None
    ) -> None:
        """Set lag for selected environments without touching other lags or history."""
        if batch_ids is None:
            target_ids = slice(None)
            target_count = self._delay_steps.shape[0]
        else:
            target_ids = batch_ids
            target_count = len(batch_ids)
        values = torch.as_tensor(delay_steps, device=self._delay_steps.device, dtype=torch.long)
        if values.ndim == 0:
            values = values.expand(target_count)
        elif values.shape != (target_count,):
            raise ValueError(f"delay_steps must be scalar or shape ({target_count},)")
        if torch.any(values < 0) or torch.any(values > self._buffer.history_length):
            raise ValueError("delay_steps must fit within the delay buffer history")
        self._delay_steps[target_ids] = values
        self._buffer.set_time_lag(self._delay_steps)
        self.delay_steps = (
            int(self._delay_steps[0].item())
            if torch.all(self._delay_steps == self._delay_steps[0])
            else self._delay_steps.clone()
        )

    def compute(self, command: torch.Tensor) -> torch.Tensor:
        delayed = self._buffer.compute(command)
        warmed = self._fill_count >= self._delay_steps
        self._fill_count.copy_(torch.minimum(self._fill_count + 1, self._delay_steps))
        while warmed.ndim < delayed.ndim:
            warmed = warmed.unsqueeze(-1)
        return torch.where(warmed, delayed, torch.zeros_like(delayed))

    def reset(self, batch_ids: Sequence[int] | None = None) -> None:
        self._buffer.reset(batch_ids)
        if batch_ids is None:
            batch_ids = slice(None)
        self._fill_count[batch_ids] = 0
