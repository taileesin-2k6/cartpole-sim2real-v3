from __future__ import annotations

import pytest

from scripts.v3.replay_pid_observations import action_to_pwm, build_replay_samples, summarize_pwm


def test_pid_replay_downsamples_contiguous_500hz_rows_and_inverts_electrical_pwm() -> None:
    rows = [
        {
            "seq": seq,
            "enable": 1,
            "cart_pos_m": 0.001 * seq,
            "pole_angle_rad": 0.01,
            "cart_vel_m_s": 0.02,
            "pole_vel_rad_s": 0.03,
            "pid_pwm_applied": 100 + seq,
        }
        for seq in range(21)
    ]

    samples = build_replay_samples(rows, stride=10)

    assert [sample.seq for sample in samples] == [0, 10, 20]
    assert [sample.logical_pid_pwm for sample in samples] == [-100, -110, -120]
    assert samples[0].observation == pytest.approx((0.0, 0.01, 0.02, 0.03, 0.0))
    assert samples[1].observation == pytest.approx((0.01, 0.01, 0.02, 0.03, -100 / 1023.0))


def test_pid_replay_does_not_bridge_disabled_or_out_of_gate_rows() -> None:
    rows = []
    for seq in range(25):
        rows.append(
            {
                "seq": seq,
                "enable": 0 if seq == 10 else 1,
                "cart_pos_m": 0.0,
                "pole_angle_rad": 0.2 if seq == 20 else 0.0,
                "cart_vel_m_s": 0.0,
                "pole_vel_rad_s": 0.0,
                "pid_pwm_applied": 50,
            }
        )

    samples = build_replay_samples(rows, stride=10)

    assert [sample.seq for sample in samples] == [0, 11, 21]
    assert all(sample.observation[4] == 0.0 for sample in samples)


def test_policy_action_conversion_clamps_rounds_and_reports_envelope_metrics() -> None:
    pwm = [action_to_pwm(value) for value in (-2.0, -0.5, 0.0, 0.5, 2.0)]

    assert pwm == [-910, -455, 0, 455, 910]
    summary = summarize_pwm(pwm, policy_hz=50.0)
    assert summary["abs_p50"] == 455.0
    assert summary["abs_p95"] == 910.0
    assert summary["saturation_abs_ge_900_fraction"] == pytest.approx(0.4)
    assert summary["sign_flips_per_s"] == pytest.approx(1 * 50 / 5)
