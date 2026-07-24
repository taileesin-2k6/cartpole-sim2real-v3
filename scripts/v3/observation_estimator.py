"""Pure reference estimator for the v3 encoder observation contract."""

from __future__ import annotations

from dataclasses import dataclass
import math


CART_COUNTS_PER_METER = 60_000.0
POLE_COUNTS_PER_REVOLUTION = 1_600.0


def wrap_pi(angle: float) -> float:
    """Match the firmware interval (-pi, pi]."""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle <= -math.pi:
        angle += 2.0 * math.pi
    return angle


@dataclass(frozen=True)
class EncoderObservation:
    cart_pos_m: float
    pole_angle_rad: float
    cart_vel_m_s: float
    pole_vel_rad_s: float


class EncoderObservationEstimator:
    """Stateful causal estimator driven only by timestamped encoder counts."""

    def __init__(self, *, dt_mode: str = "sample") -> None:
        if dt_mode not in {"sample", "fixed"}:
            raise ValueError("dt_mode must be 'sample' or 'fixed'")
        self.dt_mode = dt_mode
        self._initialized = False

    def update(self, *, sample_us: int, cart_count: int, pole_count: int) -> EncoderObservation:
        cart_pos = cart_count / CART_COUNTS_PER_METER
        pole_angle = wrap_pi(pole_count * 2.0 * math.pi / POLE_COUNTS_PER_REVOLUTION)
        if not self._initialized:
            self._initialized = True
            self._previous_sample_us = sample_us
            self._previous_cart_pos = cart_pos
            self._previous_pole_angle = pole_angle
            self._cart_vel = 0.0
            self._pole_vel = 0.0
        else:
            dt = 0.002 if self.dt_mode == "fixed" else (sample_us - self._previous_sample_us) / 1_000_000.0
            if dt <= 0.0:
                raise ValueError("sample timestamp must increase")
            raw_cart_vel = (cart_pos - self._previous_cart_pos) / dt
            raw_pole_vel = wrap_pi(pole_angle - self._previous_pole_angle) / dt
            cart_alpha = dt / (0.001 + dt)
            pole_alpha = dt / (0.004 + dt)
            self._cart_vel += cart_alpha * (raw_cart_vel - self._cart_vel)
            self._pole_vel += pole_alpha * (raw_pole_vel - self._pole_vel)
            self._previous_sample_us = sample_us
            self._previous_cart_pos = cart_pos
            self._previous_pole_angle = pole_angle
        return EncoderObservation(cart_pos, pole_angle, self._cart_vel, self._pole_vel)
