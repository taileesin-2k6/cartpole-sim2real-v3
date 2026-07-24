#!/usr/bin/env python3
"""Create a mass-specific actuator force dataset from canonical V3 kinematics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter


PWM_HW_MAX = 1023.0
COUNTS_PER_METER = 60000.0
POLE_COUNTS_PER_REV = 1600.0
HISTORY_LAGS = np.asarray([0, 1, 2, 4, 8, 16, 24, 32], dtype=np.int64)
SPLIT_NAMES = {0: "train", 1: "validation", 2: "test"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unwrap_u32_seconds(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.uint64)
    result = np.empty(len(values), dtype=np.float64)
    wraps = 0
    previous = int(values[0])
    for index, raw in enumerate(values):
        value = int(raw)
        if value < previous and previous - value > 2**31:
            wraps += 1
        result[index] = (value + wraps * 2**32) * 1.0e-6
        previous = value
    return result


def unwrap_pole_counts(counts: np.ndarray) -> np.ndarray:
    wrapped = np.asarray(counts, dtype=np.float64) * (2.0 * np.pi / POLE_COUNTS_PER_REV)
    return np.unwrap(wrapped)


def effective_force_label(
    cart_acceleration: np.ndarray,
    pole_angle: np.ndarray,
    pole_velocity: np.ndarray,
    pole_acceleration: np.ndarray,
    *,
    moving_mass_kg: float,
    pole_mass_kg: float,
    pole_com_length_m: float,
) -> np.ndarray:
    pole_momentum_rate = pole_mass_kg * pole_com_length_m * (
        pole_acceleration * np.cos(pole_angle)
        - np.square(pole_velocity) * np.sin(pole_angle)
    )
    return moving_mass_kg * cart_acceleration + pole_momentum_rate


def deadzone_effective(duty: np.ndarray) -> np.ndarray:
    pos_dead, neg_dead = 198.0 / PWM_HW_MAX, 170.0 / PWM_HW_MAX
    pos_max, neg_max = 910.0 / PWM_HW_MAX, 910.0 / PWM_HW_MAX
    result = np.zeros_like(duty)
    positive = duty > pos_dead
    negative = duty < -neg_dead
    result[positive] = (duty[positive] - pos_dead) / (pos_max - pos_dead)
    result[negative] = (duty[negative] + neg_dead) / (neg_max - neg_dead)
    return np.clip(result, -1.0, 1.0)


def locked_base_force(
    effective: np.ndarray,
    velocity: np.ndarray,
    *,
    force_right_n: float,
    force_left_n: float,
    velocity_gain_n_s_m: float,
) -> np.ndarray:
    return (
        force_right_n * np.clip(effective, 0.0, None)
        + force_left_n * np.clip(effective, None, 0.0)
        - velocity_gain_n_s_m * velocity
    )


def _features(duty: np.ndarray, velocity: np.ndarray, position: np.ndarray) -> np.ndarray:
    indices = np.arange(len(duty))[:, None] - HISTORY_LAGS[None, :]
    indices = np.clip(indices, 0, len(duty) - 1)
    return np.concatenate((duty[indices], velocity[indices], position[:, None]), axis=1)


def _process_run(
    data: np.lib.npyio.NpzFile,
    indices: np.ndarray,
    *,
    window: int,
    order: int,
    moving_mass_kg: float,
    pole_mass_kg: float,
    pole_com_length_m: float,
    force_right_n: float,
    force_left_n: float,
    velocity_gain_n_s_m: float,
) -> dict[str, np.ndarray]:
    sample_order = np.argsort(data["selection_sample_index"][indices])
    indices = indices[sample_order]
    time_s = unwrap_u32_seconds(data["selection_sample_us"][indices])
    dt_values = np.diff(time_s)
    if np.any(dt_values <= 0.0):
        raise ValueError("run timestamps are not strictly increasing")
    median_dt = float(np.median(dt_values))
    if not 0.0015 <= median_dt <= 0.0025:
        raise ValueError(f"run median dt {median_dt} is not near 500 Hz")
    if len(indices) <= max(window, int(HISTORY_LAGS.max()) + 2):
        raise ValueError("run is too short for filter/history")

    cart_raw = data["selection_cart_count"][indices].astype(np.float64) / COUNTS_PER_METER
    pole_raw = unwrap_pole_counts(data["selection_pole_count"][indices])
    # Network inputs must match the deployable 500 Hz encoder contract.  Keep
    # Savitzky-Golay derivatives only for force-label construction; the policy
    # and actuator runtime never observe those non-causal smoothed features.
    feature_position = cart_raw
    feature_velocity = data["selection_cart_vel_logged_m_s"][indices].astype(np.float64)
    acceleration = savgol_filter(cart_raw, window, order, deriv=2, delta=median_dt, mode="interp")
    pole_angle = savgol_filter(pole_raw, window, order, mode="interp")
    pole_velocity = savgol_filter(pole_raw, window, order, deriv=1, delta=median_dt, mode="interp")
    pole_acceleration = savgol_filter(pole_raw, window, order, deriv=2, delta=median_dt, mode="interp")
    duty = data["selection_pwm_applied"][indices].astype(np.float64) / PWM_HW_MAX
    force = effective_force_label(
        acceleration,
        pole_angle,
        pole_velocity,
        pole_acceleration,
        moving_mass_kg=moving_mass_kg,
        pole_mass_kg=pole_mass_kg,
        pole_com_length_m=pole_com_length_m,
    )
    base_force = locked_base_force(
        deadzone_effective(duty),
        feature_velocity,
        force_right_n=force_right_n,
        force_left_n=force_left_n,
        velocity_gain_n_s_m=velocity_gain_n_s_m,
    )
    valid = data["selection_enabled"][indices].astype(bool)
    edge = max(window // 2, int(HISTORY_LAGS.max()))
    valid[:edge] = False
    valid[-edge:] = False
    return {
        "features": _features(duty, feature_velocity, feature_position)[valid].astype(np.float32),
        "force": force[valid, None].astype(np.float32),
        "base_force": base_force[valid, None].astype(np.float32),
        "residual_target": (force - base_force)[valid, None].astype(np.float32),
        "run_id": data["selection_run_id"][indices][valid].astype(np.int64),
        "sample_index": data["selection_sample_index"][indices][valid].astype(np.int32),
        "regime": data["selection_regime"][indices][valid].astype(np.uint8),
        "duty": duty[valid].astype(np.float32),
        "position": feature_position[valid].astype(np.float32),
        "velocity": feature_velocity[valid].astype(np.float32),
        "acceleration": acceleration[valid].astype(np.float32),
        "pole_angle": pole_angle[valid].astype(np.float32),
        "pole_velocity": pole_velocity[valid].astype(np.float32),
        "pole_acceleration": pole_acceleration[valid].astype(np.float32),
    }


def _regime_weights(regime: np.ndarray) -> np.ndarray:
    values, counts = np.unique(regime, return_counts=True)
    count_by_value = dict(zip(values.tolist(), counts.tolist(), strict=True))
    weights = np.asarray(
        [len(regime) / (len(values) * count_by_value[int(value)]) for value in regime],
        dtype=np.float32,
    )
    return weights / np.mean(weights)


def _metric_summary(force: np.ndarray, base: np.ndarray, residual: np.ndarray) -> dict[str, float | int]:
    force = force.reshape(-1).astype(np.float64)
    base = base.reshape(-1).astype(np.float64)
    residual = residual.reshape(-1).astype(np.float64)
    error = np.abs(base - force)
    return {
        "samples": len(force),
        "base_force_mae_n": float(np.mean(error)),
        "base_force_rmse_n": float(np.sqrt(np.mean(np.square(error)))),
        "abs_residual_p50_n": float(np.quantile(np.abs(residual), 0.50)),
        "abs_residual_p90_n": float(np.quantile(np.abs(residual), 0.90)),
        "abs_residual_p99_n": float(np.quantile(np.abs(residual), 0.99)),
        "residual_over_0p95_fraction": float(np.mean(np.abs(residual) > 0.95)),
        "force_over_3p25_fraction": float(np.mean(np.abs(force) > 3.25)),
        "max_abs_force_n": float(np.max(np.abs(force))),
    }


def build_force_dataset(
    *,
    kinematic_dataset: Path,
    kinematic_manifest: Path,
    mass_contract: Path,
    output_dir: Path,
    moving_mass_kg: float,
    window: int,
    order: int = 3,
    pole_mass_kg: float = 0.153,
    pole_com_length_m: float = 0.170,
    force_right_n: float = 3.15,
    force_left_n: float = 3.09,
    velocity_gain_n_s_m: float = 0.0,
    force_limit_right_n: float = 3.25,
    force_limit_left_n: float = 3.25,
) -> dict[str, object]:
    if window % 2 != 1 or window <= order:
        raise ValueError("filter window must be odd and larger than filter order")
    source_manifest = json.loads(kinematic_manifest.read_text(encoding="utf-8"))
    kinematic_artifact_manifest_path = kinematic_dataset.parent / "artifact_manifest.json"
    kinematic_artifact_manifest = json.loads(
        kinematic_artifact_manifest_path.read_text(encoding="utf-8")
    )
    mass_cfg = json.loads(mass_contract.read_text(encoding="utf-8"))
    allowed = {
        float(mass_cfg["moving_mass_min_kg"]),
        float(mass_cfg["moving_mass_nominal_kg"]),
        float(mass_cfg["moving_mass_max_kg"]),
    }
    if moving_mass_kg not in allowed:
        raise ValueError(f"moving mass {moving_mass_kg} is outside approved discrete label support {sorted(allowed)}")
    data = np.load(kinematic_dataset)
    if any(key.startswith("heldout_") and "force" in key for key in data.files):
        raise ValueError("kinematic input unexpectedly contains heldout force labels")

    runs: list[dict[str, np.ndarray]] = []
    for run_id in np.unique(data["selection_run_id"]):
        indices = np.flatnonzero(data["selection_run_id"] == run_id)
        runs.append(_process_run(
            data,
            indices,
            window=window,
            order=order,
            moving_mass_kg=moving_mass_kg,
            pole_mass_kg=pole_mass_kg,
            pole_com_length_m=pole_com_length_m,
            force_right_n=force_right_n,
            force_left_n=force_left_n,
            velocity_gain_n_s_m=velocity_gain_n_s_m,
        ))

    arrays: dict[str, np.ndarray] = {}
    report: dict[str, object] = {"schema_version": 1, "moving_mass_kg": moving_mass_kg, "splits": {}}
    for split_code, split_name in SPLIT_NAMES.items():
        selected: list[dict[str, np.ndarray]] = []
        for run in runs:
            run_id = int(run["run_id"][0])
            source_indices = np.flatnonzero(data["selection_run_id"] == run_id)
            observed_codes = np.unique(data["selection_split"][source_indices])
            if len(observed_codes) != 1:
                raise ValueError(f"run {run_id} crosses selection splits")
            if int(observed_codes[0]) == split_code:
                selected.append(run)
        for key in selected[0]:
            arrays[f"{split_name}_{key}"] = np.concatenate([run[key] for run in selected])
        arrays[f"{split_name}_weight"] = _regime_weights(arrays[f"{split_name}_regime"])
        split_report: dict[str, object] = _metric_summary(
            arrays[f"{split_name}_force"],
            arrays[f"{split_name}_base_force"],
            arrays[f"{split_name}_residual_target"],
        )
        split_report["run_ids"] = sorted(np.unique(arrays[f"{split_name}_run_id"]).astype(int).tolist())
        split_report["by_regime"] = {}
        for regime in np.unique(arrays[f"{split_name}_regime"]):
            mask = arrays[f"{split_name}_regime"] == regime
            split_report["by_regime"][str(int(regime))] = _metric_summary(
                arrays[f"{split_name}_force"][mask],
                arrays[f"{split_name}_base_force"][mask],
                arrays[f"{split_name}_residual_target"][mask],
            )
        report["splits"][split_name] = split_report

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "actuator_dataset.npz", **arrays)
    base_model = {
        "schema_version": 3,
        "moving_mass_kg": moving_mass_kg,
        "moving_mass_status": "user_approved_nominal",
        "approved_mass_support_kg": sorted(allowed),
        "pole_mass_kg": pole_mass_kg,
        "pole_com_length_m": pole_com_length_m,
        "history_lags": HISTORY_LAGS.tolist(),
        "feature_order": ["duty_lags_8", "velocity_lags_8", "cart_position_m"],
        "feature_position_source": "encoder_cart_count_div_60000",
        "feature_velocity_source": "firmware_causal_cart_velocity_tau_0p001s",
        "force_right_n": force_right_n,
        "force_left_n": force_left_n,
        "velocity_gain_n_s_m": velocity_gain_n_s_m,
        "force_limit_right_n": force_limit_right_n,
        "force_limit_left_n": force_limit_left_n,
        "base_model_status": (
            "selection_fitted_velocity_damping_candidate"
            if velocity_gain_n_s_m != 0.0
            else "user_approved_locked_not_refit"
        ),
    }
    artifact_manifest = {
        "schema_version": 3,
        "artifact_type": "v3_actuator_force_dataset",
        "kinematic_dataset_sha256": sha256_file(kinematic_dataset),
        "kinematic_manifest_sha256": sha256_file(kinematic_manifest),
        "kinematic_artifact_manifest_sha256": sha256_file(kinematic_artifact_manifest_path),
        "moving_mass_contract_sha256": sha256_file(mass_contract),
        "moving_mass_kg": moving_mass_kg,
        "moving_mass_support_kg": sorted(allowed),
        "heldout_included": False,
        "heldout_policy": "untouched_policy50_heldout_not_present_in_trainer_dataset",
        "regime_codes": kinematic_artifact_manifest["regime_codes"],
        "input_pwm_field": "pwm_applied",
        "force_label_equation": "d_dx_horizontal_generalized_momentum_free_pole",
        "pole_angle_preprocessing": "unwrap_encoder_counts_then_savgol",
        "network_feature_position_source": "encoder_cart_count_div_60000",
        "network_feature_velocity_source": "logged_firmware_causal_cart_velocity_tau_0p001s",
        "force_label_filter": "savgol",
        "filter_window": window,
        "filter_order": order,
        "physics_dt_s": 0.002,
        "command_delay_s": 0.004,
        "command_delay_steps": 2,
        "command_delay_nominal_steps": 2,
        "command_delay_allowed_steps": [1, 2],
        "command_delay_definition": "pi_send_to_esp_first_pwm_write",
    }
    (output_dir / "base_model.json").write_text(json.dumps(base_model, indent=2) + "\n", encoding="utf-8")
    (output_dir / "artifact_manifest.json").write_text(
        json.dumps(artifact_manifest, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "label_qc.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kinematic-dataset", type=Path, required=True)
    parser.add_argument("--kinematic-manifest", type=Path, required=True)
    parser.add_argument("--mass-contract", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--moving-mass-kg", type=float, required=True)
    parser.add_argument("--filter-window", type=int, default=21)
    parser.add_argument("--filter-order", type=int, default=3)
    parser.add_argument(
        "--velocity-gain-n-s-m",
        type=float,
        default=0.0,
        help="Candidate viscous velocity feedback in the bootstrap-force model.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_force_dataset(
        kinematic_dataset=args.kinematic_dataset,
        kinematic_manifest=args.kinematic_manifest,
        mass_contract=args.mass_contract,
        output_dir=args.output_dir,
        moving_mass_kg=args.moving_mass_kg,
        window=args.filter_window,
        order=args.filter_order,
        velocity_gain_n_s_m=args.velocity_gain_n_s_m,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
