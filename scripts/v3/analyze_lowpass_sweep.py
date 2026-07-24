#!/usr/bin/env python3
"""Replay cart encoder low-pass candidates against real 500 Hz raw counts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


TAU_GRID_MS = (0, 5, 10, 15, 20, 25, 30)
COUNTS_PER_METER = 60000.0


def causal_lowpass(raw: np.ndarray, dt_s: np.ndarray, tau_s: float) -> np.ndarray:
    raw = np.asarray(raw, dtype=float)
    dt_s = np.asarray(dt_s, dtype=float)
    if tau_s == 0:
        return raw.copy()
    result = np.empty_like(raw)
    result[0] = raw[0]
    for index in range(1, len(raw)):
        alpha = np.clip(dt_s[index] / (tau_s + dt_s[index]), 0.0, 1.0)
        result[index] = result[index - 1] + alpha * (raw[index] - result[index - 1])
    return result


def load_raw(path: Path) -> dict[int, dict[str, np.ndarray]]:
    fields = ("run", "us", "sequence", "rx", "write", "command", "applied", "driver",
              "count", "pos", "firmware_vel", "pole_count", "pole_angle", "pole_vel",
              "enabled", "soft", "fault", "loop", "dropped")
    runs: dict[int, list[list[float]]] = {}
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if not line.startswith("RAW,"):
                continue
            values = next(csv.reader([line.rstrip()]))[1:]
            if len(values) != len(fields):
                continue
            row = [float(value) for value in values]
            runs.setdefault(int(row[0]), []).append(row)
    result: dict[int, dict[str, np.ndarray]] = {}
    for run_id, rows in runs.items():
        array = np.asarray(rows)
        result[run_id] = {name: array[:, index] for index, name in enumerate(fields)}
    return result


def raw_velocity(run: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    us = run["us"].astype(np.uint64)
    dt = np.diff(us, prepend=us[0]).astype(float) * 1.0e-6
    if len(dt) > 1:
        dt[0] = np.median(dt[1:])
    dt = np.clip(dt, 0.001, 0.010)
    delta = np.diff(run["count"], prepend=run["count"][0])
    return delta / COUNTS_PER_METER / dt, dt


def local_polynomial_velocity(position: np.ndarray, dt_s: float, window: int = 21, order: int = 3) -> np.ndarray:
    half = window // 2
    offsets = np.arange(-half, half + 1, dtype=float) * dt_s
    design = np.vander(offsets, N=order + 1, increasing=True)
    derivative_weights = np.linalg.pinv(design)[1]
    padded = np.pad(position, (half, half), mode="edge")
    return np.convolve(padded, derivative_weights[::-1], mode="valid")


def best_lag_ms(signal: np.ndarray, reference: np.ndarray, dt_s: float, max_ms: int = 40) -> float:
    limit = max(1, round(max_ms / 1000.0 / dt_s))
    best_lag, best_error = 0, float("inf")
    for lag in range(-limit, limit + 1):
        if lag >= 0:
            left, right = signal[lag:], reference[: len(reference) - lag or None]
        else:
            left, right = signal[:lag], reference[-lag:]
        error = float(np.mean((left - right) ** 2))
        if error < best_error:
            best_lag, best_error = lag, error
    return best_lag * dt_s * 1000.0


def analyze(runs: dict[int, dict[str, np.ndarray]]) -> dict[str, object]:
    if 0 not in runs or not any(run_id > 0 for run_id in runs):
        raise ValueError("expected stationary run 0 and at least one motion run")
    stationary_raw, stationary_dt = raw_velocity(runs[0])
    metrics: list[dict[str, float | int]] = []
    for tau_ms in TAU_GRID_MS:
        tau_s = tau_ms / 1000.0
        stationary = causal_lowpass(stationary_raw, stationary_dt, tau_s)
        errors, errors_50hz, lag_values, peak_ratios = [], [], [], []
        for run_id in sorted(run_id for run_id in runs if run_id > 0):
            run = runs[run_id]
            raw, dt = raw_velocity(run)
            filtered = causal_lowpass(raw, dt, tau_s)
            median_dt = float(np.median(dt))
            reference = local_polynomial_velocity(run["count"] / COUNTS_PER_METER, median_dt)
            # Ignore local-polynomial edge transients.
            valid = slice(10, -10)
            error = filtered[valid] - reference[valid]
            errors.append(error)
            errors_50hz.append(error[::10])
            lag_values.append(best_lag_ms(filtered[valid], reference[valid], median_dt))
            reference_peak = float(np.percentile(np.abs(reference[valid]), 99))
            filtered_peak = float(np.percentile(np.abs(filtered[valid]), 99))
            peak_ratios.append(filtered_peak / reference_peak if reference_peak else 1.0)
        all_error = np.concatenate(errors)
        all_50hz = np.concatenate(errors_50hz)
        sign = np.sign(stationary)
        sign_changes = int(np.sum((sign[1:] * sign[:-1]) < 0))
        metrics.append({
            "tau_ms": tau_ms,
            "stationary_rms_m_s": float(np.sqrt(np.mean(stationary**2))),
            "stationary_abs_peak_m_s": float(np.max(np.abs(stationary))),
            "stationary_false_sign_changes": sign_changes,
            "motion_mae_m_s": float(np.mean(np.abs(all_error))),
            "motion_rmse_m_s": float(np.sqrt(np.mean(all_error**2))),
            "observation_50hz_mae_m_s": float(np.mean(np.abs(all_50hz))),
            "estimated_lag_ms": float(np.median(lag_values)),
            "peak_ratio": float(np.median(peak_ratios)),
        })
    min_rmse = min(float(row["motion_rmse_m_s"]) for row in metrics)
    acceptable = [row for row in metrics if float(row["estimated_lag_ms"]) <= 20.0
                  and float(row["motion_rmse_m_s"]) <= min_rmse * 1.15]
    selected = min(acceptable, key=lambda row: int(row["tau_ms"])) if acceptable else min(
        metrics, key=lambda row: float(row["motion_rmse_m_s"])
    )
    return {
        "algorithm": "esp32_first_order_variable_dt_v1",
        "reference": "offline_centered_local_polynomial_order3_window21",
        "selection_rule": "smallest tau with lag<=20ms and RMSE<=1.15*minimum",
        "stationary_encoder_note": "raw cart count was inspected independently; zero count changes make all tau noise metrics equal",
        "metrics": metrics,
        "recommended_cart_tau_ms": int(selected["tau_ms"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = analyze(load_raw(args.log))
    (args.output_dir / "filter_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "filter_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report["metrics"][0]))
        writer.writeheader()
        writer.writerows(report["metrics"])
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
