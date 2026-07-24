from __future__ import annotations

import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "scripts" / "v3"))

from cartpole_sim2real_v3.pwm import (  # noqa: E402
    asymmetric_deadzone_transform,
    compute_bootstrap_net_force,
    normalized_action_to_signed_pwm,
    signed_pwm_to_driver_channels,
    signed_pwm_to_duty,
)
from pwm_test_sequences import build_sequence  # noqa: E402


def test_normalized_actions_map_to_asymmetric_integer_pwm() -> None:
    action = torch.tensor([[-1.0], [-0.5], [0.0], [0.5], [1.0]])
    pwm = normalized_action_to_signed_pwm(action)
    assert pwm.flatten().tolist() == [-910.0, -455.0, 0.0, 455.0, 910.0]


def test_signed_pwm_maps_to_mutually_exclusive_driver_channels() -> None:
    pwm = torch.tensor([[-910.0], [0.0], [910.0]])
    rpwm, lpwm = signed_pwm_to_driver_channels(pwm)
    assert rpwm.flatten().tolist() == [0.0, 0.0, 910.0]
    assert lpwm.flatten().tolist() == [910.0, 0.0, 0.0]
    assert torch.all((rpwm == 0.0) | (lpwm == 0.0))


def test_duty_uses_hardware_full_scale() -> None:
    duty = signed_pwm_to_duty(torch.tensor([[-910.0], [910.0]]))
    assert torch.allclose(duty, torch.tensor([[-910.0 / 1023.0], [910.0 / 1023.0]]))


def test_asymmetric_deadzone_has_no_firmware_compensation() -> None:
    pwm = torch.tensor([[197.0], [198.0], [199.0], [-169.0], [-170.0], [-171.0]])
    effective = asymmetric_deadzone_transform(signed_pwm_to_duty(pwm))
    assert effective[0].item() == 0.0
    assert effective[1].item() == 0.0
    assert effective[2].item() > 0.0
    assert effective[3].item() == 0.0
    assert effective[4].item() == 0.0
    assert effective[5].item() < 0.0


def test_bootstrap_force_direction_and_saturation_inputs() -> None:
    command = torch.tensor([[-1.0], [0.0], [1.0]])
    force = compute_bootstrap_net_force(command, torch.zeros_like(command), force_right_n=2.75, force_left_n=3.49)
    assert torch.allclose(force, torch.tensor([[-3.49], [0.0], [2.75]]))


def test_generated_sequences_stay_inside_measured_safe_pwm() -> None:
    for kind in ("motion-smoke", "deadzone", "random", "reversal", "coast", "policy50"):
        sequence = build_sequence(kind, seed=7, duration_s=2.0)
        assert sequence[-1].pwm == 0
        assert all(-910 <= segment.pwm <= 910 for segment in sequence)
        assert all(segment.duration_ms >= 20 for segment in sequence)


def test_policy50_matches_deployed_policy_cadence_and_pwm_coverage() -> None:
    sequence = build_sequence("policy50", seed=17, duration_s=4.0)

    assert all(segment.duration_ms % 20 == 0 for segment in sequence)
    pwm_values = {segment.pwm for segment in sequence}
    assert {0, 910, -910}.issubset(pwm_values)
    assert any(0 < pwm < 198 for pwm in pwm_values)
    assert any(-170 < pwm < 0 for pwm in pwm_values)
    assert any(310 <= pwm <= 710 for pwm in pwm_values)
    assert any(-710 <= pwm <= -310 for pwm in pwm_values)


def test_motion_smoke_uses_only_two_short_low_risk_pulses() -> None:
    sequence = build_sequence("motion-smoke")

    assert [(segment.pwm, segment.duration_ms) for segment in sequence] == [
        (0, 500),
        (220, 20),
        (0, 700),
        (-200, 20),
        (0, 700),
    ]


def test_motion_smoke_can_step_up_to_40ms_without_changing_pwm() -> None:
    sequence = build_sequence("motion-smoke", motion_smoke_pulse_ms=40)

    assert [(segment.pwm, segment.duration_ms) for segment in sequence] == [
        (0, 500),
        (220, 40),
        (0, 700),
        (-200, 40),
        (0, 700),
    ]


def test_pilot_cap_limits_every_identification_sequence_to_310_pwm() -> None:
    for kind in ("deadzone", "random", "reversal", "coast", "policy50"):
        sequence = build_sequence(kind, seed=19, duration_s=2.0, max_abs_pwm=310)
        assert max(abs(segment.pwm) for segment in sequence) <= 310
