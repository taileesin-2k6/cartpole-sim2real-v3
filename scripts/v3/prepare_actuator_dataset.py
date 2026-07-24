#!/usr/bin/env python3
"""Convert v3 raw ESP32 logs into run-split actuator identification data."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter


PWM_HW_MAX = 1023.0
MOVING_MASS_KG = 0.348
HISTORY_LAGS = np.asarray([0, 1, 2, 4, 8, 16, 24, 32], dtype=np.int64)
RAW_COLUMNS = (
    "run_id", "sample_us", "sequence_id", "rx_us", "write_us", "pwm_command",
    "pwm_applied", "driver_pwm", "cart_count", "cart_pos_m", "cart_vel_m_s",
    "pole_count", "pole_angle_rad", "pole_vel_rad_s", "enabled", "soft_override",
    "hard_fault", "loop_count", "dropped_samples",
)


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
    """Return horizontal generalized-force label for a freely moving pole."""
    pole_momentum_rate = pole_mass_kg * pole_com_length_m * (
        pole_acceleration * np.cos(pole_angle)
        - np.square(pole_velocity) * np.sin(pole_angle)
    )
    return moving_mass_kg * cart_acceleration + pole_momentum_rate


def locked_base_force(
    effective_command: np.ndarray,
    velocity: np.ndarray,
    *,
    force_right_n: float,
    force_left_n: float,
    velocity_gain_n_s_m: float,
) -> np.ndarray:
    """Apply the approved transparent base model without fitting it to the dataset."""
    return (
        force_right_n * np.clip(effective_command, 0.0, None)
        + force_left_n * np.clip(effective_command, None, 0.0)
        - velocity_gain_n_s_m * velocity
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--filter-window", type=int, default=21, help="Odd Savitzky-Golay window at 500 Hz")
    parser.add_argument("--filter-order", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260711)
    parser.add_argument("--command-delay-s", type=float, default=0.004)
    parser.add_argument("--physics-dt-s", type=float, default=0.002)
    parser.add_argument("--moving-mass-kg", type=float, default=0.348, help="Rough provisional total moving mass")
    parser.add_argument("--pole-mass-kg", type=float, default=0.153)
    parser.add_argument("--pole-com-length-m", type=float, default=0.170)
    parser.add_argument("--base-force-right-n", type=float, default=3.15)
    parser.add_argument("--base-force-left-n", type=float, default=3.09)
    parser.add_argument("--base-velocity-gain-n-s-m", type=float, default=0.0)
    parser.add_argument("--force-limit-right-n", type=float, default=3.25)
    parser.add_argument("--force-limit-left-n", type=float, default=3.25)
    return parser.parse_args()


def read_raw_rows(paths: list[Path]) -> dict[int, list[dict[str, float]]]:
    runs: dict[int, list[dict[str, float]]] = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            for line in handle:
                if not line.startswith("RAW,"):
                    continue
                values = next(csv.reader([line.rstrip()]))[1:]
                if len(values) != len(RAW_COLUMNS):
                    raise ValueError(f"{path}: expected {len(RAW_COLUMNS)} RAW fields, got {len(values)}")
                row = {name: float(value) for name, value in zip(RAW_COLUMNS, values, strict=True)}
                runs.setdefault(int(row["run_id"]), []).append(row)
    if not runs:
        raise ValueError("No RAW rows found")
    return runs


def unwrap_u32_microseconds(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.uint64)
    result = np.empty(values.shape, dtype=np.float64)
    wraps = 0
    previous = int(values[0])
    for index, value_u64 in enumerate(values):
        value = int(value_u64)
        if value < previous and previous - value > 2**31:
            wraps += 1
        result[index] = (value + wraps * 2**32) * 1.0e-6
        previous = value
    return result


def deadzone_effective(duty: np.ndarray) -> np.ndarray:
    pos_dead, neg_dead = 198.0 / PWM_HW_MAX, 170.0 / PWM_HW_MAX
    pos_max, neg_max = 910.0 / PWM_HW_MAX, 910.0 / PWM_HW_MAX
    result = np.zeros_like(duty)
    positive = duty > pos_dead
    negative = duty < -neg_dead
    result[positive] = (duty[positive] - pos_dead) / (pos_max - pos_dead)
    result[negative] = (duty[negative] + neg_dead) / (neg_max - neg_dead)
    return np.clip(result, -1.0, 1.0)


def process_run(
    run_id: int,
    rows: list[dict[str, float]],
    window: int,
    order: int,
    *,
    moving_mass_kg: float = MOVING_MASS_KG,
    pole_mass_kg: float = 0.153,
    pole_com_length_m: float = 0.170,
) -> dict[str, np.ndarray]:
    rows.sort(key=lambda row: row["loop_count"])
    sample_us = np.asarray([row["sample_us"] for row in rows])
    time_s = unwrap_u32_microseconds(sample_us)
    dt = np.diff(time_s)
    if np.any(dt <= 0.0):
        raise ValueError(f"run {run_id}: timestamps are not strictly increasing")
    median_dt = float(np.median(dt))
    if not 0.0015 <= median_dt <= 0.0025:
        raise ValueError(f"run {run_id}: median dt {median_dt:.6f}s is not near 500 Hz")
    dropped = np.asarray([row["dropped_samples"] for row in rows], dtype=np.int64)
    if dropped[-1] != dropped[0]:
        raise ValueError(f"run {run_id}: logger dropped samples ({dropped[0]} -> {dropped[-1]})")

    x_raw = np.asarray([row["cart_count"] for row in rows], dtype=np.float64) / 60000.0
    if len(x_raw) <= max(window, int(HISTORY_LAGS.max()) + 2):
        raise ValueError(f"run {run_id}: too short ({len(x_raw)} samples)")
    x = savgol_filter(x_raw, window_length=window, polyorder=order, mode="interp")
    velocity = savgol_filter(x_raw, window_length=window, polyorder=order, deriv=1, delta=median_dt, mode="interp")
    acceleration = savgol_filter(x_raw, window_length=window, polyorder=order, deriv=2, delta=median_dt, mode="interp")
    pole_count = np.asarray([row["pole_count"] for row in rows], dtype=np.float64)
    pole_angle_raw = pole_count * (2.0 * np.pi / 1600.0)
    pole_angle = savgol_filter(pole_angle_raw, window_length=window, polyorder=order, mode="interp")
    pole_velocity = savgol_filter(
        pole_angle_raw, window_length=window, polyorder=order, deriv=1, delta=median_dt, mode="interp"
    )
    pole_acceleration = savgol_filter(
        pole_angle_raw, window_length=window, polyorder=order, deriv=2, delta=median_dt, mode="interp"
    )
    pwm = np.asarray([row["pwm_applied"] for row in rows], dtype=np.float64)
    duty = pwm / PWM_HW_MAX
    enabled = np.asarray([row["enabled"] for row in rows], dtype=bool)
    safe = enabled.copy()
    safe &= np.asarray([row["soft_override"] == 0.0 for row in rows])
    safe &= np.asarray([row["hard_fault"] == 0.0 for row in rows])
    safe &= np.abs(x_raw) < 0.19

    edge = max(window // 2, int(HISTORY_LAGS.max()))
    safe[:edge] = False
    safe[-edge:] = False
    return {
        "run_id": np.full(len(rows), run_id, dtype=np.int64),
        "sample_index": np.arange(len(rows), dtype=np.int64),
        "time_s": time_s - time_s[0],
        "duty": duty,
        "effective": deadzone_effective(duty),
        "position": x,
        "velocity": velocity,
        "acceleration": acceleration,
        "pole_angle": pole_angle,
        "pole_velocity": pole_velocity,
        "pole_acceleration": pole_acceleration,
        "force": effective_force_label(
            acceleration,
            pole_angle,
            pole_velocity,
            pole_acceleration,
            moving_mass_kg=moving_mass_kg,
            pole_mass_kg=pole_mass_kg,
            pole_com_length_m=pole_com_length_m,
        ),
        "valid": safe,
    }


def split_runs(run_ids: list[int], seed: int) -> dict[str, list[int]]:
    if len(run_ids) < 7:
        raise ValueError("Need at least 7 separate runs for trajectory-level train/validation/test splitting")
    shuffled = np.asarray(sorted(run_ids), dtype=np.int64)
    np.random.default_rng(seed).shuffle(shuffled)
    n_test = max(1, round(0.15 * len(shuffled)))
    n_val = max(1, round(0.15 * len(shuffled)))
    return {
        "train": shuffled[: len(shuffled) - n_val - n_test].tolist(),
        "validation": shuffled[len(shuffled) - n_val - n_test : len(shuffled) - n_test].tolist(),
        "test": shuffled[len(shuffled) - n_test :].tolist(),
    }


def make_features(run: dict[str, np.ndarray]) -> np.ndarray:
    indices = np.arange(len(run["duty"]))[:, None] - HISTORY_LAGS[None, :]
    indices = np.clip(indices, 0, len(run["duty"]) - 1)
    return np.concatenate((run["duty"][indices], run["velocity"][indices], run["position"][:, None]), axis=1)


def main() -> int:
    args = parse_args()
    if args.physics_dt_s <= 0.0 or args.command_delay_s < 0.0:
        raise ValueError("delay must be non-negative and physics dt positive")
    delay_steps_float = args.command_delay_s / args.physics_dt_s
    delay_steps = int(round(delay_steps_float))
    if abs(delay_steps_float - delay_steps) > 1.0e-9:
        raise ValueError("--command-delay-s must be an integer number of physics ticks")
    if args.filter_window % 2 != 1:
        raise ValueError("--filter-window must be odd")
    if min(
        args.moving_mass_kg,
        args.pole_mass_kg,
        args.pole_com_length_m,
        args.base_force_right_n,
        args.base_force_left_n,
        args.force_limit_right_n,
        args.force_limit_left_n,
    ) <= 0.0:
        raise ValueError("mass, pole COM length, base force, and force limits must be positive")
    raw_runs = read_raw_rows(args.logs)
    runs = {
        run_id: process_run(
            run_id,
            rows,
            args.filter_window,
            args.filter_order,
            moving_mass_kg=args.moving_mass_kg,
            pole_mass_kg=args.pole_mass_kg,
            pole_com_length_m=args.pole_com_length_m,
        )
        for run_id, rows in raw_runs.items()
    }
    split = split_runs(list(runs), args.seed)

    arrays: dict[str, np.ndarray] = {}
    for split_name, ids in split.items():
        selected = [runs[run_id] for run_id in ids]
        mask_parts = [part["valid"] for part in selected]
        arrays[f"{split_name}_features"] = np.concatenate([make_features(part)[mask] for part, mask in zip(selected, mask_parts, strict=True)])
        arrays[f"{split_name}_force"] = np.concatenate([part["force"][mask, None] for part, mask in zip(selected, mask_parts, strict=True)])
        arrays[f"{split_name}_run_id"] = np.concatenate([part["run_id"][mask] for part, mask in zip(selected, mask_parts, strict=True)])
        arrays[f"{split_name}_sample_index"] = np.concatenate(
            [part["sample_index"][mask] for part, mask in zip(selected, mask_parts, strict=True)]
        )
        effective = np.concatenate([part["effective"][mask] for part, mask in zip(selected, mask_parts, strict=True)])
        velocity = np.concatenate([part["velocity"][mask] for part, mask in zip(selected, mask_parts, strict=True)])
        arrays[f"{split_name}_base_force"] = locked_base_force(
            effective,
            velocity,
            force_right_n=args.base_force_right_n,
            force_left_n=args.base_force_left_n,
            velocity_gain_n_s_m=args.base_velocity_gain_n_s_m,
        )[:, None]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "actuator_dataset.npz", **arrays)
    base = {
        "schema_version": 2,
        "moving_mass_kg": args.moving_mass_kg,
        "moving_mass_status": "rough_provisional_nominal_not_trusted_measurement",
        "pole_mass_kg": args.pole_mass_kg,
        "pole_com_length_m": args.pole_com_length_m,
        "history_lags": HISTORY_LAGS.tolist(),
        "feature_order": ["duty_lags_8", "velocity_lags_8", "cart_position_m"],
        "force_right_n": args.base_force_right_n,
        "force_left_n": args.base_force_left_n,
        "velocity_gain_n_s_m": args.base_velocity_gain_n_s_m,
        "base_model_status": "user_approved_locked_not_refit",
        "force_limit_right_n": args.force_limit_right_n,
        "force_limit_left_n": args.force_limit_left_n,
        "split_run_ids": split,
        "filter_window": args.filter_window,
        "filter_order": args.filter_order,
    }
    (args.output_dir / "base_model.json").write_text(json.dumps(base, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": 2,
        "command_delay_s": args.command_delay_s,
        "command_delay_steps": delay_steps,
        "command_delay_nominal_steps": delay_steps,
        "command_delay_allowed_steps": [delay_steps],
        "physics_dt_s": args.physics_dt_s,
        "command_delay_definition": "pi_send_to_esp_first_pwm_write",
        "input_pwm_field": "pwm_applied",
        "firmware_schema": 2,
        "delay_status": "provisional_user_approved",
        "force_label_equation": "d_dx_horizontal_generalized_momentum_free_pole",
        "moving_mass_kg": args.moving_mass_kg,
        "moving_mass_status": "rough_provisional_nominal_not_trusted_measurement",
        "pole_mass_kg": args.pole_mass_kg,
        "pole_com_length_m": args.pole_com_length_m,
        "base_force_right_n": args.base_force_right_n,
        "base_force_left_n": args.base_force_left_n,
        "base_velocity_gain_n_s_m": args.base_velocity_gain_n_s_m,
        "base_model_status": "user_approved_locked_not_refit",
        "force_limit_right_n": args.force_limit_right_n,
        "force_limit_left_n": args.force_limit_left_n,
        "history_lags_500hz": HISTORY_LAGS.tolist(),
        "feature_order": ["duty_lags_8", "velocity_lags_8", "cart_position_m"],
        "filter_window": args.filter_window,
        "filter_order": args.filter_order,
    }
    (args.output_dir / "artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(base, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
