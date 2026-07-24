from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "v3"))

from prepare_actuator_force_dataset import (  # noqa: E402
    build_force_dataset,
    effective_force_label,
    unwrap_pole_counts,
)


KINEMATIC = ROOT / "artifacts" / "v3_actuator_kinematics_20260713"


def test_pole_encoder_is_unwrapped_before_differentiation() -> None:
    angle = unwrap_pole_counts(np.asarray([1598, 1599, 0, 1, 2]))

    expected_step = 2.0 * np.pi / 1600.0
    np.testing.assert_allclose(np.diff(angle), expected_step, atol=1.0e-12)


def test_force_label_changes_linearly_with_approved_moving_mass() -> None:
    acceleration = np.asarray([1.0, -2.0])
    zeros = np.zeros(2)
    low = effective_force_label(
        acceleration, zeros, zeros, zeros,
        moving_mass_kg=0.325, pole_mass_kg=0.153, pole_com_length_m=0.170,
    )
    high = effective_force_label(
        acceleration, zeros, zeros, zeros,
        moving_mass_kg=0.375, pole_mass_kg=0.153, pole_com_length_m=0.170,
    )

    np.testing.assert_allclose(high - low, 0.05 * acceleration)


def test_nominal_builder_uses_canonical_split_and_excludes_heldout(tmp_path: Path) -> None:
    output = tmp_path / "force"
    report = build_force_dataset(
        kinematic_dataset=KINEMATIC / "kinematic_dataset.npz",
        kinematic_manifest=KINEMATIC / "canonical_source_manifest.json",
        mass_contract=KINEMATIC / "moving_mass_contract.json",
        output_dir=output,
        moving_mass_kg=0.348,
        window=21,
    )

    data = np.load(output / "actuator_dataset.npz")
    assert not any(key.startswith("heldout_") for key in data.files)
    assert set(np.unique(data["train_regime"])) == {0, 1, 2, 3, 4}
    assert set(np.unique(data["validation_regime"])) == {0, 1, 2, 3, 4}
    assert set(np.unique(data["test_regime"])) == {0, 1, 2, 3, 4}
    assert data["train_features"].shape[1] == 17
    assert np.isclose(np.mean(data["train_weight"]), 1.0)
    assert report["moving_mass_kg"] == 0.348

    source = np.load(KINEMATIC / "kinematic_dataset.npz")
    run_id = int(data["train_run_id"][0])
    sample_index = int(data["train_sample_index"][0])
    source_row = np.flatnonzero(
        (source["selection_run_id"] == run_id)
        & (source["selection_sample_index"] == sample_index)
    )
    assert len(source_row) == 1
    source_index = int(source_row[0])
    assert data["train_features"][0, 8] == source["selection_cart_vel_logged_m_s"][source_index]
    assert data["train_features"][0, 16] == pytest.approx(
        source["selection_cart_count"][source_index] / 60_000.0
    )

    manifest = json.loads((output / "artifact_manifest.json").read_text())
    assert manifest["heldout_included"] is False
    assert manifest["pole_angle_preprocessing"] == "unwrap_encoder_counts_then_savgol"
    assert manifest["network_feature_position_source"] == "encoder_cart_count_div_60000"
    assert manifest["network_feature_velocity_source"] == "logged_firmware_causal_cart_velocity_tau_0p001s"
    base_model = json.loads((output / "base_model.json").read_text())
    assert base_model["velocity_gain_n_s_m"] == 0.0
    assert base_model["base_model_status"] == "user_approved_locked_not_refit"


def test_builder_rejects_mass_outside_approved_discrete_label_support(tmp_path: Path) -> None:
    try:
        build_force_dataset(
            kinematic_dataset=KINEMATIC / "kinematic_dataset.npz",
            kinematic_manifest=KINEMATIC / "canonical_source_manifest.json",
            mass_contract=KINEMATIC / "moving_mass_contract.json",
            output_dir=tmp_path / "bad",
            moving_mass_kg=0.350,
            window=21,
        )
    except ValueError as exc:
        assert "approved discrete label support" in str(exc)
    else:
        raise AssertionError("unapproved mass must be rejected")
