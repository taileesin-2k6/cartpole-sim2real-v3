"""Pure sample-weight helpers for V3 actuator-network training."""

from __future__ import annotations

import numpy as np


def reversal_transition_multipliers(
    regime: np.ndarray,
    run_id: np.ndarray,
    sample_index: np.ndarray,
    duty: np.ndarray,
    *,
    transition_weight: float,
    before_steps: int = 10,
    after_steps: int = 40,
    reversal_regime_code: int = 4,
) -> np.ndarray:
    """Upweight samples near a signed-PWM reversal without crossing run boundaries."""
    regime = np.asarray(regime).reshape(-1)
    run_id = np.asarray(run_id).reshape(-1)
    sample_index = np.asarray(sample_index).reshape(-1)
    duty = np.asarray(duty).reshape(-1)
    if not (len(regime) == len(run_id) == len(sample_index) == len(duty)):
        raise ValueError("training-weight arrays must have equal lengths")
    if transition_weight < 1.0 or before_steps < 0 or after_steps < 0:
        raise ValueError("transition weight must be >= 1 and window sizes non-negative")

    result = np.ones(len(regime), dtype=np.float32)
    for current_run in np.unique(run_id[regime == reversal_regime_code]):
        positions = np.flatnonzero(
            (run_id == current_run) & (regime == reversal_regime_code)
        )
        positions = positions[np.argsort(sample_index[positions])]
        signed = np.sign(duty[positions])
        change_positions = positions[1:][signed[1:] * signed[:-1] < 0]
        for change in change_positions:
            delta = sample_index[positions] - sample_index[change]
            local = (delta >= -before_steps) & (delta <= after_steps)
            result[positions[local]] = np.float32(transition_weight)
    return result


def high_to_low_reversal_multipliers(
    regime: np.ndarray,
    run_id: np.ndarray,
    sample_index: np.ndarray,
    duty: np.ndarray,
    velocity_m_s: np.ndarray,
    *,
    transition_weight: float,
    before_steps: int = 60,
    after_steps: int = 60,
    minimum_incoming_velocity_m_s: float = 0.025,
    reversal_regime_code: int = 4,
) -> np.ndarray:
    """Target moving high-authority to opposite low-authority reversals only.

    Direction-specific low-band edges preserve the measured asymmetric static
    breakaway contract.  The incoming velocity must agree with the old command,
    preventing stationary sign changes from receiving this dynamic correction.
    The default pre-window covers the complete high-authority preparation pulse
    that determines velocity at the reversal, not only the post-change braking.
    """
    regime = np.asarray(regime).reshape(-1)
    run_id = np.asarray(run_id).reshape(-1)
    sample_index = np.asarray(sample_index).reshape(-1)
    duty = np.asarray(duty).reshape(-1)
    velocity_m_s = np.asarray(velocity_m_s).reshape(-1)
    if not (
        len(regime) == len(run_id) == len(sample_index) == len(duty) == len(velocity_m_s)
    ):
        raise ValueError("training-weight arrays must have equal lengths")
    if (
        transition_weight < 1.0
        or before_steps < 0
        or after_steps < 0
        or minimum_incoming_velocity_m_s < 0.0
    ):
        raise ValueError("invalid high-to-low reversal weighting contract")

    pwm = np.rint(duty * 1023.0).astype(np.int32)
    result = np.ones(len(regime), dtype=np.float32)
    for current_run in np.unique(run_id[regime == reversal_regime_code]):
        positions = np.flatnonzero(
            (run_id == current_run) & (regime == reversal_regime_code)
        )
        positions = positions[np.argsort(sample_index[positions])]
        for local_index in range(1, len(positions)):
            previous = positions[local_index - 1]
            change = positions[local_index]
            old_pwm = int(pwm[previous])
            new_pwm = int(pwm[change])
            if old_pwm * new_pwm >= 0 or abs(old_pwm) < 610:
                continue
            target_is_low = (
                198 <= new_pwm <= 360
                if new_pwm > 0
                else -340 <= new_pwm <= -170
            )
            incoming_sign = 1.0 if old_pwm > 0 else -1.0
            if (
                not target_is_low
                or incoming_sign * float(velocity_m_s[previous])
                < minimum_incoming_velocity_m_s
            ):
                continue
            delta = sample_index[positions] - sample_index[change]
            window = (delta >= -before_steps) & (delta <= after_steps)
            result[positions[window]] = np.float32(transition_weight)
    return result
