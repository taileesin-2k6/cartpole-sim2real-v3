#!/usr/bin/env python3
"""Apply pre-PPO held-out force and short-trajectory gates to an actuator artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_actuator_residual import compose_network_force


def candidate_force_metrics(
    force_real: np.ndarray,
    base_force: np.ndarray,
    predicted_force: np.ndarray,
    correction: np.ndarray,
    *,
    correction_limit_n: float,
    saturation_fraction: float = 0.98,
) -> dict[str, float | int]:
    force_real = np.asarray(force_real, dtype=np.float64).reshape(-1)
    base_force = np.asarray(base_force, dtype=np.float64).reshape(-1)
    predicted_force = np.asarray(predicted_force, dtype=np.float64).reshape(-1)
    correction = np.asarray(correction, dtype=np.float64).reshape(-1)
    if not (len(force_real) == len(base_force) == len(predicted_force) == len(correction)):
        raise ValueError("force metric arrays must have equal lengths")
    if correction_limit_n <= 0.0 or not 0.0 < saturation_fraction <= 1.0:
        raise ValueError("correction limit and saturation fraction must be positive")

    base_error = np.abs(base_force - force_real)
    candidate_error = np.abs(predicted_force - force_real)
    saturation = np.abs(correction) >= saturation_fraction * correction_limit_n
    base_mae = float(np.mean(base_error))
    candidate_mae = float(np.mean(candidate_error))
    return {
        "base_force_mae_n": base_mae,
        "base_force_rmse_n": float(np.sqrt(np.mean(np.square(base_error)))),
        "base_force_p90_n": float(np.quantile(base_error, 0.90)),
        "candidate_force_mae_n": candidate_mae,
        "candidate_force_rmse_n": float(np.sqrt(np.mean(np.square(candidate_error)))),
        "candidate_force_p90_n": float(np.quantile(candidate_error, 0.90)),
        "force_mae_improvement_n": base_mae - candidate_mae,
        "correction_saturation_threshold_fraction": saturation_fraction,
        "correction_saturation_count": int(np.count_nonzero(saturation)),
        "correction_saturation_fraction": float(np.mean(saturation)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--scaler", type=Path, required=True)
    parser.add_argument("--training-metrics", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-ms", type=int, default=500)
    parser.add_argument("--moving-mass-kg", type=float)
    return parser.parse_args()


def effective_command(duty: torch.Tensor) -> torch.Tensor:
    pos_dead, neg_dead = 198.0 / 1023.0, 170.0 / 1023.0
    pos_max, neg_max = 910.0 / 1023.0, 910.0 / 1023.0
    positive = torch.where(duty > pos_dead, (duty - pos_dead) / (pos_max - pos_dead), torch.zeros_like(duty))
    negative = torch.where(duty < -neg_dead, (duty + neg_dead) / (neg_max - neg_dead), torch.zeros_like(duty))
    return torch.clamp(positive + negative, -1.0, 1.0)


def contiguous_windows(run_ids: np.ndarray, sample_indices: np.ndarray, length: int) -> list[np.ndarray]:
    windows: list[np.ndarray] = []
    for run_id in np.unique(run_ids):
        positions = np.flatnonzero(run_ids == run_id)
        breaks = np.flatnonzero(np.diff(sample_indices[positions]) != 1) + 1
        for segment in np.split(positions, breaks):
            for start in range(0, len(segment) - length + 1, length):
                windows.append(segment[start : start + length])
    return windows


def main() -> int:
    args = parse_args()
    data = np.load(args.dataset)
    cfg = json.loads(args.base_model.read_text(encoding="utf-8"))
    training = json.loads(args.training_metrics.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    expected_timing = {
        "command_delay_s": 0.004,
        "command_delay_steps": 2,
        "command_delay_nominal_steps": 2,
        "command_delay_allowed_steps": [1, 2],
        "physics_dt_s": 0.002,
        "command_delay_definition": "pi_send_to_esp_first_pwm_write",
        "input_pwm_field": "pwm_applied",
    }
    for key, expected in expected_timing.items():
        if manifest.get(key) != expected:
            raise ValueError(f"Artifact manifest {key} mismatch: {manifest.get(key)!r} != {expected!r}")
    features = torch.as_tensor(data["test_features"], dtype=torch.float32)
    force_real = torch.as_tensor(data["test_force"], dtype=torch.float32)
    base_real = torch.as_tensor(data["test_base_force"], dtype=torch.float32)
    scaler = torch.load(args.scaler, map_location="cpu", weights_only=True)
    mean = scaler["feature_mean"].reshape(1, -1)
    std = scaler["feature_std"].reshape(1, -1).clamp_min(1.0e-6)
    network = torch.jit.load(str(args.network), map_location="cpu").eval()
    residual_limit = float(training["residual_limit_n"])
    network_output_mode = str(training.get("network_output_mode", "residual_correction"))
    force_limit_right = float(cfg.get("force_limit_right_n", 3.25))
    force_limit_left = float(cfg.get("force_limit_left_n", 3.25))
    model_features = features
    evaluation_mass_kg = float(cfg["moving_mass_kg"])
    if manifest.get("mass_conditioned", False):
        mass_feature = manifest["moving_mass_feature"]
        nominal_mass_kg = float(mass_feature["nominal_kg"])
        evaluation_mass_kg = nominal_mass_kg if args.moving_mass_kg is None else args.moving_mass_kg
        minimum_mass_kg = float(mass_feature["min_kg"])
        maximum_mass_kg = float(mass_feature["max_kg"])
        if not minimum_mass_kg <= evaluation_mass_kg <= maximum_mass_kg:
            raise ValueError("evaluation mass is outside conditioned actuator support")
        normalization_center_kg = float(
            mass_feature.get("normalization_center_kg", 0.5 * (minimum_mass_kg + maximum_mass_kg))
        )
        normalization_scale_kg = float(
            mass_feature.get("normalization_scale_kg", 0.5 * (maximum_mass_kg - minimum_mass_kg))
        )
        mass_z = max(
            -1.0,
            min(1.0, (evaluation_mass_kg - normalization_center_kg) / normalization_scale_kg),
        )
        model_features = torch.cat(
            (features, torch.full((len(features), 1), mass_z, dtype=features.dtype)), dim=1
        )
        force_real = force_real + (
            evaluation_mass_kg - nominal_mass_kg
        ) * torch.as_tensor(data["test_acceleration"], dtype=torch.float32).reshape(-1, 1)
    if model_features.shape[1] != mean.shape[1]:
        raise ValueError(
            f"artifact expects {mean.shape[1]} features but validator built {model_features.shape[1]}"
        )

    with torch.no_grad():
        raw_output = network((model_features - mean) / std)
        force_pred, component = compose_network_force(
            raw_output,
            base_real,
            network_output_mode=network_output_mode,
            residual_limit_n=residual_limit,
            force_limit_right_n=force_limit_right,
            force_limit_left_n=force_limit_left,
        )
        if network_output_mode == "residual_correction":
            force_unclamped = base_real + component
            component_limit = residual_limit
        else:
            force_unclamped = force_pred
            component_limit = max(force_limit_right, force_limit_left)
    force_metrics = candidate_force_metrics(
        force_real.numpy(),
        base_real.numpy(),
        force_pred.numpy(),
        component.numpy(),
        correction_limit_n=component_limit,
    )

    length = max(2, round(args.window_ms / 2.0))
    windows = contiguous_windows(data["test_run_id"], data["test_sample_index"], length)
    if not windows:
        raise ValueError("No contiguous held-out replay windows")
    position_errors: list[float] = []
    velocity_errors: list[float] = []
    mass = evaluation_mass_kg
    k_right = float(cfg["force_right_n"])
    k_left = float(cfg["force_left_n"])
    k_velocity = float(cfg["velocity_gain_n_s_m"])
    dt = 0.002
    with torch.no_grad():
        for indices in windows:
            first = int(indices[0])
            predicted_x = features[first : first + 1, 16:17].clone()
            predicted_v = features[first : first + 1, 8:9].clone()
            for index in indices[:-1]:
                row = features[index : index + 1].clone()
                row[:, 8:9] = predicted_v
                row[:, 16:17] = predicted_x
                model_row = row
                if manifest.get("mass_conditioned", False):
                    model_row = torch.cat(
                        (row, torch.full((1, 1), mass_z, dtype=row.dtype)), dim=1
                    )
                u = effective_command(row[:, 0:1])
                base = k_right * torch.clamp(u, min=0.0) + k_left * torch.clamp(u, max=0.0) - k_velocity * predicted_v
                force, _ = compose_network_force(
                    network((model_row - mean) / std),
                    base,
                    network_output_mode=network_output_mode,
                    residual_limit_n=residual_limit,
                    force_limit_right_n=force_limit_right,
                    force_limit_left_n=force_limit_left,
                )
                predicted_v = predicted_v + force * (dt / mass)
                predicted_x = predicted_x + predicted_v * dt
            target = features[int(indices[-1]) : int(indices[-1]) + 1]
            position_errors.append(abs(float(predicted_x.item() - target[0, 16].item())))
            velocity_errors.append(abs(float(predicted_v.item() - target[0, 8].item())))

    position_rmse = float(np.sqrt(np.mean(np.square(position_errors))))
    velocity_mae = float(np.mean(velocity_errors))
    velocity_span = float(features[:, 8].max() - features[:, 8].min())
    report = {
        **force_metrics,
        "dataset_test_force_mae_n": force_metrics["candidate_force_mae_n"],
        "dataset_test_position_rmse_m": position_rmse,
        "dataset_test_velocity_mae_m_s": velocity_mae,
        "dataset_test_velocity_span_m_s": velocity_span,
        "final_force_clamp_saturation_fraction": float(torch.mean(
            ((force_unclamped >= force_limit_right) | (force_unclamped <= -force_limit_left)).float()
        ).item()),
        "position_gate_m": 0.02,
        "velocity_gate_fraction": 0.15,
        "position_gate_pass": position_rmse <= 0.02,
        "velocity_gate_pass": velocity_span > 0.0 and velocity_mae <= 0.15 * velocity_span,
        "requires_isaac_replay": True,
        "accepted_for_ppo": False,
        "evaluation_scope": "selection_dataset_test_split_not_untouched_real_heldout",
        "network_output_mode": network_output_mode,
        "evaluation_moving_mass_kg": evaluation_mass_kg,
        "mass_conditioned": bool(manifest.get("mass_conditioned", False)),
        "artifact_timing_contract": expected_timing,
    }
    report["pre_gate_pass"] = bool(report["position_gate_pass"] and report["velocity_gate_pass"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pre_gate_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
