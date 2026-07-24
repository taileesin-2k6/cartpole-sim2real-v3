"""Auditable V3 reward-screen candidates for the real-PID control envelope."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RewardCandidate:
    seed: int
    pwm_magnitude_l2: float
    pwm_delta_l2: float
    high_magnitude_reversal: float
    calm_pwm_excess_l2: float
    pole_velocity_l2: float
    cart_velocity_l2: float
    tare_deadband_l2: float = 0.0
    real_rail_barrier_l2: float = 0.0
    outward_cart_velocity_l2: float = 0.0
    tare_return_velocity_l2: float = 0.0

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


REWARD_CANDIDATES: dict[str, RewardCandidate] = {
    "A": RewardCandidate(41, -0.03, -0.03, -0.05, -0.10, -0.005, -0.05),
    "B": RewardCandidate(42, -0.05, -0.08, -0.10, -0.25, -0.01, -0.10),
    "C": RewardCandidate(43, -0.08, -0.15, -0.20, -0.50, -0.02, -0.20),
    # Real-recovery screen: D prioritizes returning to tare, E suppresses
    # chatter, and F applies the strongest real-rail recovery preference.
    "D": RewardCandidate(45, -0.05, -0.08, -0.10, -0.25, -0.01, -0.10, -0.80, -2.0, -1.0),
    "E": RewardCandidate(46, -0.06, -0.14, -0.20, -0.40, -0.012, -0.18, -0.50, -2.0, -1.0),
    "F": RewardCandidate(47, -0.055, -0.10, -0.14, -0.30, -0.01, -0.12, -0.60, -4.0, -2.0),
    # Fresh-from-scratch tare screen based on the real F330 trace. G raises
    # centering stiffness, H emphasizes damping, and I requests fastest return.
    "G": RewardCandidate(48, -0.055, -0.12, -0.16, -0.30, -0.01, -0.14, -0.90, -4.0, -2.0, -0.30),
    "H": RewardCandidate(49, -0.06, -0.16, -0.22, -0.40, -0.012, -0.18, -0.80, -4.0, -2.0, -0.60),
    "I": RewardCandidate(50, -0.05, -0.10, -0.14, -0.30, -0.01, -0.12, -1.20, -5.0, -2.5, -1.00),
    # Controlled fresh-start clone of F. L differs operationally only by
    # starting at iteration zero instead of resuming B_model180.
    "L": RewardCandidate(47, -0.055, -0.10, -0.14, -0.30, -0.01, -0.12, -0.60, -4.0, -2.0),
}


def apply_reward_candidate(rewards: Any, name: str) -> RewardCandidate:
    """Apply one candidate as RewardManager pre-dt weights."""
    key = name.strip().upper()
    if key not in REWARD_CANDIDATES:
        raise ValueError(
            f"Unknown V3 reward candidate {name!r}; expected one of {', '.join(REWARD_CANDIDATES)}"
        )
    candidate = REWARD_CANDIDATES[key]
    rewards.pwm_magnitude_l2.weight = candidate.pwm_magnitude_l2
    rewards.pwm_delta_l2.weight = candidate.pwm_delta_l2
    rewards.high_magnitude_reversal.weight = candidate.high_magnitude_reversal
    rewards.calm_pwm_excess_l2.weight = candidate.calm_pwm_excess_l2
    rewards.eureka_190019_pole_vel.weight = candidate.pole_velocity_l2
    rewards.eureka_190019_pole_vel.params["scale"] = 1.0
    rewards.eureka_190019_cart_vel.weight = candidate.cart_velocity_l2
    rewards.eureka_190019_cart_vel.params["scale"] = 1.0
    rewards.eureka_190019_action_smoothness.weight = 0.0
    rewards.cart_tare_deadband_l2.weight = candidate.tare_deadband_l2
    rewards.cart_real_rail_barrier_l2.weight = candidate.real_rail_barrier_l2
    rewards.outward_cart_velocity_l2.weight = candidate.outward_cart_velocity_l2
    rewards.cart_tare_return_velocity_l2.weight = candidate.tare_return_velocity_l2
    return candidate
