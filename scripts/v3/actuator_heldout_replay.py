"""Pure scheduling and metric helpers for the V3 Isaac held-out replay."""

from __future__ import annotations

import math

import numpy as np


def force_filter_contract(manifest: dict[str, object]) -> tuple[int, int]:
    """Return the force-label filter contract recorded by an actuator artifact."""
    if "filter_window" not in manifest or "filter_order" not in manifest:
        raise ValueError("actuator manifest is missing filter_window/filter_order")
    window = int(manifest["filter_window"])
    order = int(manifest["filter_order"])
    if window < 3 or window % 2 != 1:
        raise ValueError(f"filter_window must be an odd integer >= 3, got {window}")
    if order < 1 or order >= window:
        raise ValueError(f"filter_order must satisfy 1 <= order < filter_window, got {order}")
    return window, order


def policy_commands_from_applied(
    pwm_applied: np.ndarray, *, decimation: int, delay_steps: int
) -> np.ndarray:
    """Recover policy-rate commands that reproduce a recorded applied-PWM trace.

    The runtime will delay each command again, so sample the recorded applied
    trace ``delay_steps`` ahead at each policy boundary. This avoids applying the
    measured four-millisecond delay twice during Isaac replay.
    """
    values = np.asarray(pwm_applied).reshape(-1)
    if decimation <= 0 or delay_steps < 0:
        raise ValueError("decimation must be positive and delay_steps non-negative")
    starts = np.arange(0, len(values), decimation, dtype=np.int64)
    lookup = np.minimum(starts + delay_steps, len(values) - 1)
    return values[lookup].astype(np.int16, copy=False)


def circular_error(actual: float, expected: float) -> float:
    return math.atan2(math.sin(actual - expected), math.cos(actual - expected))


def error_metrics(values: np.ndarray) -> dict[str, float]:
    errors = np.asarray(values, dtype=np.float64).reshape(-1)
    if not len(errors):
        return {}
    absolute = np.abs(errors)
    return {
        "mae": float(np.mean(absolute)),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "p90_abs": float(np.quantile(absolute, 0.90, method="higher")),
        "max_abs": float(np.max(absolute)),
    }
