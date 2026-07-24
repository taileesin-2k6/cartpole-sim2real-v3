from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "v3"))

from validate_actuator_artifact import candidate_force_metrics  # noqa: E402
from train_actuator_residual import compose_network_force  # noqa: E402


def test_candidate_metrics_compare_base_and_report_residual_saturation() -> None:
    force_real = np.asarray([0.0, 1.0, -1.0, 2.0])
    base_force = np.asarray([0.0, 0.0, 0.0, 0.0])
    predicted_force = np.asarray([0.0, 0.8, -0.9, 1.8])
    correction = np.asarray([0.0, 0.8, -0.94, 0.95])

    metrics = candidate_force_metrics(
        force_real,
        base_force,
        predicted_force,
        correction,
        correction_limit_n=0.95,
        saturation_fraction=0.98,
    )

    assert metrics["base_force_mae_n"] == 1.0
    assert np.isclose(metrics["candidate_force_mae_n"], 0.125)
    assert np.isclose(metrics["force_mae_improvement_n"], 0.875)
    assert metrics["correction_saturation_count"] == 2
    assert metrics["correction_saturation_fraction"] == 0.5


def test_residual_and_total_force_candidates_have_distinct_bounded_contracts() -> None:
    raw = torch.tensor([[100.0], [0.0], [-100.0]])
    base = torch.tensor([[3.0], [1.5], [-3.0]])

    residual_force, correction = compose_network_force(
        raw,
        base,
        network_output_mode="residual_correction",
        residual_limit_n=0.95,
        force_limit_right_n=3.25,
        force_limit_left_n=3.25,
    )
    total_force, total_component = compose_network_force(
        raw,
        base,
        network_output_mode="total_force",
        residual_limit_n=0.95,
        force_limit_right_n=3.25,
        force_limit_left_n=3.25,
    )

    torch.testing.assert_close(correction, torch.tensor([[0.95], [0.0], [-0.95]]))
    torch.testing.assert_close(residual_force, torch.tensor([[3.25], [1.5], [-3.25]]))
    torch.testing.assert_close(total_component, total_force)
    torch.testing.assert_close(total_force, torch.tensor([[3.25], [0.0], [-3.25]]))
