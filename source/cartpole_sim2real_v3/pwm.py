"""Pure PWM-contract and force-model helpers for Cartpole Sim2Real v3."""

from __future__ import annotations

import torch


PWM_RESOLUTION_BITS = 10
PWM_HARDWARE_MAX = (1 << PWM_RESOLUTION_BITS) - 1
PWM_SAFE_RIGHT = 910
PWM_SAFE_LEFT = 910
PWM_DEAD_RIGHT = 198
PWM_DEAD_LEFT = 170


def normalized_action_to_signed_pwm(
    action: torch.Tensor,
    *,
    pwm_right: int = PWM_SAFE_RIGHT,
    pwm_left: int = PWM_SAFE_LEFT,
) -> torch.Tensor:
    """Map policy actions to the exact asymmetric integer PWM command contract."""
    action = torch.clamp(action, -1.0, 1.0)
    magnitude = torch.where(action >= 0.0, action * float(pwm_right), -action * float(pwm_left))
    signed = torch.where(action >= 0.0, magnitude, -magnitude)
    return torch.round(signed)


def signed_pwm_to_driver_channels(pwm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert signed PWM into BTS7960 RPWM/LPWM channel values."""
    pwm = torch.clamp(torch.round(pwm), -PWM_HARDWARE_MAX, PWM_HARDWARE_MAX)
    return torch.clamp(pwm, min=0.0), torch.clamp(-pwm, min=0.0)


def signed_pwm_to_duty(pwm: torch.Tensor) -> torch.Tensor:
    """Normalize signed PWM by the physical 10-bit full scale, not the safe clamp."""
    return torch.clamp(pwm, -PWM_HARDWARE_MAX, PWM_HARDWARE_MAX) / float(PWM_HARDWARE_MAX)


def asymmetric_deadzone_transform(
    duty: torch.Tensor,
    *,
    dead_right: int = PWM_DEAD_RIGHT,
    dead_left: int = PWM_DEAD_LEFT,
    max_right: int = PWM_SAFE_RIGHT,
    max_left: int = PWM_SAFE_LEFT,
) -> torch.Tensor:
    """Map physical duty to an asymmetric effective command in [-1, 1]."""
    pos_dead = dead_right / float(PWM_HARDWARE_MAX)
    neg_dead = dead_left / float(PWM_HARDWARE_MAX)
    pos_max = max_right / float(PWM_HARDWARE_MAX)
    neg_max = max_left / float(PWM_HARDWARE_MAX)

    positive = torch.where(
        duty > pos_dead,
        (duty - pos_dead) / max(pos_max - pos_dead, 1.0e-9),
        torch.zeros_like(duty),
    )
    negative = torch.where(
        duty < -neg_dead,
        (duty + neg_dead) / max(neg_max - neg_dead, 1.0e-9),
        torch.zeros_like(duty),
    )
    return torch.clamp(positive + negative, -1.0, 1.0)


def compute_bootstrap_net_force(
    effective_command: torch.Tensor,
    velocity: torch.Tensor,
    *,
    force_right_n: float,
    force_left_n: float,
    velocity_gain_n_s_m: float = 0.0,
) -> torch.Tensor:
    """Compute the transparent base force used before adding a learned residual."""
    motor_force = torch.where(
        effective_command >= 0.0,
        force_right_n * effective_command,
        force_left_n * effective_command,
    )
    return motor_force - velocity_gain_n_s_m * velocity
