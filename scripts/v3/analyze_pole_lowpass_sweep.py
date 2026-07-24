#!/usr/bin/env python3
"""Replay pole encoder low-pass candidates on passive real-pole releases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_lowpass_sweep import causal_lowpass, load_raw, local_polynomial_velocity, best_lag_ms


TAU_GRID_MS = (0, 5, 10, 15, 20, 25, 30, 40, 50)
RAD_PER_COUNT = 2.0 * np.pi / 1600.0


def pole_raw_velocity(run: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    us = run["us"].astype(np.uint64)
    dt = np.diff(us, prepend=us[0]).astype(float) * 1.0e-6
    dt[0] = np.median(dt[1:])
    dt = np.clip(dt, 0.001, 0.010)
    delta = np.diff(run["pole_count"], prepend=run["pole_count"][0])
    return delta * RAD_PER_COUNT / dt, dt


def analyze(stationary: dict[str, np.ndarray], motions: list[dict[str, np.ndarray]]) -> dict[str, object]:
    stationary_raw, stationary_dt = pole_raw_velocity(stationary)
    metrics = []
    for tau_ms in TAU_GRID_MS:
        stationary_filtered = causal_lowpass(stationary_raw, stationary_dt, tau_ms / 1000.0)
        errors, errors_50, lags, peak_ratios = [], [], [], []
        per_run = []
        for index, run in enumerate(motions, start=1):
            raw, dt = pole_raw_velocity(run)
            filtered = causal_lowpass(raw, dt, tau_ms / 1000.0)
            median_dt = float(np.median(dt))
            reference = local_polynomial_velocity(run["pole_count"] * RAD_PER_COUNT, median_dt)
            valid = slice(10, -10)
            error = filtered[valid] - reference[valid]
            errors.append(error); errors_50.append(error[::10])
            lag = best_lag_ms(filtered[valid], reference[valid], median_dt)
            lags.append(lag)
            ref_peak = float(np.percentile(np.abs(reference[valid]), 99))
            ratio = float(np.percentile(np.abs(filtered[valid]), 99)) / ref_peak
            peak_ratios.append(ratio)
            per_run.append({"run": index, "rmse_rad_s": float(np.sqrt(np.mean(error**2))), "lag_ms": lag})
        error = np.concatenate(errors); error_50 = np.concatenate(errors_50)
        sign = np.sign(stationary_filtered)
        metrics.append({
            "tau_ms": tau_ms,
            "stationary_rms_rad_s": float(np.sqrt(np.mean(stationary_filtered**2))),
            "stationary_abs_peak_rad_s": float(np.max(np.abs(stationary_filtered))),
            "stationary_false_sign_changes": int(np.sum(sign[1:] * sign[:-1] < 0)),
            "motion_mae_rad_s": float(np.mean(np.abs(error))),
            "motion_rmse_rad_s": float(np.sqrt(np.mean(error**2))),
            "observation_50hz_mae_rad_s": float(np.mean(np.abs(error_50))),
            "estimated_lag_ms": float(np.median(lags)),
            "peak_ratio": float(np.median(peak_ratios)),
            "per_run": per_run,
        })
    min_rmse = min(row["motion_rmse_rad_s"] for row in metrics)
    acceptable = [row for row in metrics if row["estimated_lag_ms"] <= 20 and row["motion_rmse_rad_s"] <= 1.15 * min_rmse]
    selected = min(acceptable, key=lambda row: row["tau_ms"]) if acceptable else min(metrics, key=lambda row: row["motion_rmse_rad_s"])
    return {
        "algorithm": "esp32_first_order_variable_dt_v1",
        "reference": "offline_centered_local_polynomial_order3_window21",
        "pole_counts_per_rev": 1600,
        "selection_rule": "smallest tau with lag<=20ms and RMSE<=1.15*minimum",
        "recommended_pole_tau_ms": selected["tau_ms"],
        "metrics": metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stationary", type=Path, required=True)
    parser.add_argument("--motion", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stationary = load_raw(args.stationary)[0]
    motions = [next(iter(load_raw(path).values())) for path in args.motion]
    report = analyze(stationary, motions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
