from __future__ import annotations

import pytest

from scripts.v3.actuator_replay_contract import (
    evaluation_provenance,
    physics_tick_indices,
    validate_mass_contract,
)


def test_nominal_replay_accepts_matching_artifact_mass() -> None:
    assert validate_mass_contract(0.348, 0.348, sensitivity_only=False) == "nominal"


def test_nominal_replay_rejects_artifact_mass_mismatch() -> None:
    with pytest.raises(ValueError, match="does not match"):
        validate_mass_contract(0.348, 0.325, sensitivity_only=False)


@pytest.mark.parametrize("evaluation_mass", [0.325, 0.332, 0.339, 0.346, 0.353, 0.360])
def test_explicit_sensitivity_mode_accepts_approved_endpoint(evaluation_mass: float) -> None:
    assert validate_mass_contract(0.348, evaluation_mass, sensitivity_only=True) == "mass_sensitivity_only"


@pytest.mark.parametrize("retired_endpoint", [0.328, 0.336, 0.342, 0.354, 0.365, 0.370, 0.375, 0.378])
def test_retired_mass_endpoints_are_rejected(retired_endpoint: float) -> None:
    with pytest.raises(ValueError, match="approved endpoint"):
        validate_mass_contract(0.348, retired_endpoint, sensitivity_only=True)


def test_sensitivity_mode_is_not_accepted_for_the_nominal_mass() -> None:
    with pytest.raises(ValueError, match="must differ"):
        validate_mass_contract(0.348, 0.348, sensitivity_only=True)


def test_replay_trace_covers_every_2ms_physics_tick() -> None:
    assert physics_tick_indices(num_policy_steps=3, decimation=10) == list(range(30))


def test_reused_heldout_is_explicitly_diagnostic_and_never_promotable() -> None:
    assert evaluation_provenance(reused_heldout=True) == {
        "evaluation_scope": "expanded_reused_heldout_diagnostic",
        "heldout_used_for_training_or_filter_selection": True,
        "promotion_eligible": False,
    }
