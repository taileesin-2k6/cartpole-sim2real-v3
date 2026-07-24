from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "v3"))

from prepare_actuator_dataset import effective_force_label, locked_base_force  # noqa: E402


def test_effective_force_label_includes_free_pole_momentum() -> None:
    cart_acceleration = np.asarray([1.0, 1.0])
    pole_angle = np.asarray([0.0, np.pi / 2.0])
    pole_velocity = np.asarray([2.0, 2.0])
    pole_acceleration = np.asarray([3.0, 3.0])

    force = effective_force_label(
        cart_acceleration,
        pole_angle,
        pole_velocity,
        pole_acceleration,
        moving_mass_kg=0.348,
        pole_mass_kg=0.153,
        pole_com_length_m=0.170,
    )

    expected = 0.348 * cart_acceleration + 0.153 * 0.170 * (
        pole_acceleration * np.cos(pole_angle)
        - np.square(pole_velocity) * np.sin(pole_angle)
    )
    np.testing.assert_allclose(force, expected)


def test_base_force_is_locked_instead_of_refit_from_dataset() -> None:
    effective_command = np.asarray([1.0, 0.5, 0.0, -0.5, -1.0])
    velocity = np.asarray([9.0, -4.0, 2.0, 7.0, -8.0])

    force = locked_base_force(
        effective_command,
        velocity,
        force_right_n=3.15,
        force_left_n=3.09,
        velocity_gain_n_s_m=0.0,
    )

    np.testing.assert_allclose(force, [3.15, 1.575, 0.0, -1.545, -3.09])
