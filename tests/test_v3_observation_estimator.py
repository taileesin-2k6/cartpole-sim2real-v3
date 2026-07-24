import math

import pytest

from scripts.v3.observation_estimator import EncoderObservationEstimator


def test_static_counts_initialize_hanging_pole_with_zero_velocity() -> None:
    estimator = EncoderObservationEstimator(dt_mode="sample")

    observation = estimator.update(sample_us=1_000_000, cart_count=0, pole_count=800)

    assert observation.cart_pos_m == 0.0
    assert observation.pole_angle_rad == pytest.approx(math.pi)
    assert observation.cart_vel_m_s == 0.0
    assert observation.pole_vel_rad_s == 0.0


def test_fixed_2ms_cart_ramp_matches_simulator_recurrence() -> None:
    estimator = EncoderObservationEstimator(dt_mode="fixed")
    estimator.update(sample_us=1_000_000, cart_count=0, pole_count=800)

    observation = estimator.update(sample_us=1_002_400, cart_count=6, pole_count=800)

    raw_velocity = (6 / 60_000) / 0.002
    expected = (0.002 / (0.001 + 0.002)) * raw_velocity
    assert observation.cart_vel_m_s == pytest.approx(expected)


def test_sample_dt_mode_uses_real_timestamp_jitter() -> None:
    estimator = EncoderObservationEstimator(dt_mode="sample")
    estimator.update(sample_us=1_000_000, cart_count=0, pole_count=800)

    observation = estimator.update(sample_us=1_002_400, cart_count=6, pole_count=800)

    dt = 0.0024
    raw_velocity = (6 / 60_000) / dt
    expected = (dt / (0.001 + dt)) * raw_velocity
    assert observation.cart_vel_m_s == pytest.approx(expected)


def test_pole_wrap_crossing_uses_short_angular_delta() -> None:
    estimator = EncoderObservationEstimator(dt_mode="fixed")
    estimator.update(sample_us=1_000_000, cart_count=0, pole_count=799)

    observation = estimator.update(sample_us=1_002_000, cart_count=0, pole_count=-799)

    raw_velocity = (2 * math.pi / 1_600 * 2) / 0.002
    expected = (0.002 / (0.004 + 0.002)) * raw_velocity
    assert observation.pole_vel_rad_s == pytest.approx(expected)
