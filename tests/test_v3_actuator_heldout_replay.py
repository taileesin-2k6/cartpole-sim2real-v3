from __future__ import annotations

import math

import numpy as np
import pytest

from scripts.v3.actuator_heldout_replay import (
    circular_error,
    error_metrics,
    force_filter_contract,
    policy_commands_from_applied,
)


def test_policy_replay_compensates_runtime_delay_without_double_delaying_applied_pwm() -> None:
    applied = np.asarray([0] * 10 + [310] * 10 + [-490] * 10, dtype=np.int16)

    commands = policy_commands_from_applied(applied, decimation=10, delay_steps=2)

    assert commands.tolist() == [0, 310, -490]


def test_replay_force_filter_is_loaded_from_artifact_manifest() -> None:
    window, order = force_filter_contract({"filter_window": 21, "filter_order": 3})

    assert (window, order) == (21, 3)


@pytest.mark.parametrize(
    "manifest",
    [
        {},
        {"filter_window": 20, "filter_order": 3},
        {"filter_window": 21, "filter_order": 21},
    ],
)
def test_replay_rejects_missing_or_invalid_force_filter_contract(manifest: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="filter"):
        force_filter_contract(manifest)


def test_pole_error_treats_wrapped_pi_as_the_same_pose() -> None:
    assert circular_error(math.pi, -math.pi) == pytest.approx(0.0)


def test_replay_error_metrics_expose_the_acceptance_signals() -> None:
    metrics = error_metrics(np.asarray([0.01, -0.02, 0.03]))

    assert metrics == pytest.approx({
        "mae": 0.02,
        "rmse": math.sqrt((0.01**2 + 0.02**2 + 0.03**2) / 3.0),
        "p90_abs": 0.03,
        "max_abs": 0.03,
    })
