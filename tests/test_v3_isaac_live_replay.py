import math

import pytest

from scripts.v3.isaac_live_observation_replay import error_metrics, observation_errors


def test_observation_error_treats_plus_and_minus_pi_as_same_angle() -> None:
    errors = observation_errors(
        isaac=[0.0, math.pi, 0.0, 0.0],
        esp32=[0.0, -math.pi, 0.0, 0.0],
    )

    assert errors == pytest.approx([0.0, 0.0, 0.0, 0.0])


def test_harness_locks_one_env_and_initial_hanging_down_pose() -> None:
    source = (
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "scripts/v3/isaac_live_observation_replay.py"
    ).read_text(encoding="utf-8")

    assert "env_cfg.scene.num_envs = 1" in source
    assert "joint_pos[:, pole_id] = math.pi" in source
    assert "joint_pos[:, cart_id] = 0.0" in source
    assert "StreamContinuityGuard()" in source
    assert "continuity.accept(sample)" in source
    assert "signal.signal(signal.SIGINT, request_shutdown)" in source


def test_error_metrics_report_mae_rmse_p95_and_max() -> None:
    metrics = error_metrics([1.0, -2.0, 3.0, -4.0])

    assert metrics["mae"] == pytest.approx(2.5)
    assert metrics["rmse"] == pytest.approx(math.sqrt(7.5))
    assert metrics["p95_abs"] == pytest.approx(4.0)
    assert metrics["max_abs"] == pytest.approx(4.0)


def test_live_policy_sync_is_downsampled_after_all_500hz_estimator_ticks() -> None:
    source = (
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "scripts/v3/isaac_live_observation_replay.py"
    ).read_text(encoding="utf-8")
    replay_index = source.index("term.replay_encoder_counts(cart_counts, pole_counts)")
    cadence_index = source.index("if summary[\"samples_500hz\"] % 10 != 0:")
    observation_index = source.index('observation_manager.compute_group("policy"', cadence_index)
    assert replay_index < cadence_index < observation_index
