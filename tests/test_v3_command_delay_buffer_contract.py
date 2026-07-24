from __future__ import annotations

from pathlib import Path
import sys

import torch
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from cartpole_sim2real_v3.command_delay import (
    ResetSafeDelayBuffer,
    apply_outward_rail_safety,
    validate_actuator_delay_contract,
    validate_fixed_delay_config,
)


def test_zero_step_delay_applies_current_pwm_immediately() -> None:
    delay = ResetSafeDelayBuffer(0, 1, device="cpu")

    assert delay.compute(torch.tensor([[100.0]])).item() == 100.0


def test_one_step_delay_applies_transition_on_next_physics_step() -> None:
    delay = ResetSafeDelayBuffer(1, 1, device="cpu")

    assert delay.compute(torch.tensor([[100.0]])).item() == 0.0
    assert delay.compute(torch.tensor([[-80.0]])).item() == 100.0


def test_reset_discards_queued_pwm_and_restores_zero_warmup() -> None:
    delay = ResetSafeDelayBuffer(1, 1, device="cpu")
    delay.compute(torch.tensor([[100.0]]))
    delay.reset()

    assert delay.compute(torch.tensor([[-80.0]])).item() == 0.0
    assert delay.compute(torch.tensor([[0.0]])).item() == -80.0


def test_rail_safety_can_override_delayed_outward_pwm_to_zero() -> None:
    delayed_pwm = torch.tensor([[100.0], [-80.0], [-80.0]])
    cart_position = torch.tensor([[0.20], [-0.20], [0.20]])

    applied, blocked = apply_outward_rail_safety(delayed_pwm, cart_position, 0.20)

    assert applied.flatten().tolist() == [0.0, 0.0, -80.0]
    assert blocked.flatten().tolist() == [True, True, False]


def test_non_integral_physics_tick_delay_is_rejected_instead_of_silently_rounded() -> None:
    with pytest.raises(ValueError, match="integer number of physics ticks"):
        validate_fixed_delay_config(command_delay_s=0.003, physics_dt_s=0.002)


@pytest.mark.parametrize(
    ("delay_s", "dt_s", "message"),
    [(-0.002, 0.002, "cannot be negative"), (0.002, 0.0, "must be positive")],
)
def test_invalid_delay_domain_is_rejected(delay_s: float, dt_s: float, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_fixed_delay_config(command_delay_s=delay_s, physics_dt_s=dt_s)


def test_partial_reset_clears_only_selected_environment_delay_history() -> None:
    delay = ResetSafeDelayBuffer(1, 2, device="cpu")
    delay.compute(torch.tensor([[100.0], [200.0]]))
    assert delay.compute(torch.tensor([[110.0], [210.0]])).flatten().tolist() == [100.0, 200.0]

    delay.reset(torch.tensor([0]))

    assert delay.compute(torch.tensor([[120.0], [220.0]])).flatten().tolist() == [0.0, 210.0]
    assert delay.compute(torch.tensor([[130.0], [230.0]])).flatten().tolist() == [120.0, 220.0]


def test_per_environment_delay_warms_and_reads_its_own_lag() -> None:
    delay = ResetSafeDelayBuffer(torch.tensor([1, 2]), 2, device="cpu")

    assert delay.compute(torch.tensor([[100.0], [200.0]])).flatten().tolist() == [0.0, 0.0]
    assert delay.compute(torch.tensor([[110.0], [210.0]])).flatten().tolist() == [100.0, 0.0]
    assert delay.compute(torch.tensor([[120.0], [220.0]])).flatten().tolist() == [110.0, 200.0]


def test_per_environment_delay_change_after_partial_reset_preserves_other_history() -> None:
    delay = ResetSafeDelayBuffer(torch.tensor([1, 2]), 2, device="cpu")
    delay.compute(torch.tensor([[100.0], [200.0]]))
    delay.compute(torch.tensor([[110.0], [210.0]]))

    delay.reset(torch.tensor([0]))
    delay.set_delay_steps(torch.tensor([2]), torch.tensor([0]))

    assert delay.compute(torch.tensor([[120.0], [220.0]])).flatten().tolist() == [0.0, 200.0]
    assert delay.compute(torch.tensor([[130.0], [230.0]])).flatten().tolist() == [0.0, 210.0]


def test_actuator_artifact_delay_contract_rejects_runtime_mismatch() -> None:
    metadata = {
        "schema_version": 1,
        "command_delay_s": 0.004,
        "command_delay_steps": 2,
        "physics_dt_s": 0.002,
        "command_delay_definition": "pi_send_to_esp_first_pwm_write",
        "input_pwm_field": "pwm_applied",
    }

    with pytest.raises(ValueError, match="command_delay_s"):
        validate_actuator_delay_contract(
            metadata, runtime_command_delay_s=0.002, runtime_physics_dt_s=0.002
        )


def test_actuator_artifact_delay_contract_accepts_approved_support_and_rejects_other_support() -> None:
    metadata = {
        "schema_version": 3,
        "command_delay_s": 0.004,
        "command_delay_steps": 2,
        "command_delay_nominal_steps": 2,
        "command_delay_allowed_steps": [1, 2],
        "physics_dt_s": 0.002,
        "command_delay_definition": "pi_send_to_esp_first_pwm_write",
        "input_pwm_field": "pwm_applied",
    }

    validate_actuator_delay_contract(
        metadata,
        runtime_command_delay_s=0.004,
        runtime_physics_dt_s=0.002,
        runtime_allowed_steps=(1, 2),
    )
    with pytest.raises(ValueError, match="command_delay_allowed_steps"):
        validate_actuator_delay_contract(
            metadata,
            runtime_command_delay_s=0.004,
            runtime_physics_dt_s=0.002,
            runtime_allowed_steps=(2,),
        )
