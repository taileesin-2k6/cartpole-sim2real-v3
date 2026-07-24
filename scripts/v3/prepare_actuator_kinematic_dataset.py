#!/usr/bin/env python3
"""Validate canonical V3 logs and build a mass-independent kinematic dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics
import zlib

import numpy as np


RAW_COLUMNS = (
    "run_id", "sample_us", "sequence_id", "rx_us", "write_us", "pwm_command",
    "pwm_applied", "driver_pwm", "cart_count", "cart_pos_m", "cart_vel_m_s",
    "pole_count", "pole_angle_rad", "pole_vel_rad_s", "enabled", "soft_override",
    "hard_fault", "loop_count", "dropped_samples",
)
ROLE_VALUES = {"selection", "heldout"}
SPLIT_CODES = {"train": 0, "validation": 1, "test": 2}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stratified_run_split(run_regimes: dict[int, str], seed: int) -> dict[int, str]:
    """Assign whole selection trajectories within each regime."""
    by_regime: dict[str, list[int]] = {}
    for run_id, regime in run_regimes.items():
        by_regime.setdefault(regime, []).append(run_id)
    assignments: dict[int, str] = {}
    for regime, run_ids in sorted(by_regime.items()):
        stable_seed = seed ^ zlib.crc32(regime.encode("utf-8"))
        random.Random(stable_seed).shuffle(run_ids)
        if len(run_ids) >= 3:
            validation_count = max(1, round(0.15 * len(run_ids)))
            test_count = max(1, round(0.15 * len(run_ids)))
            if validation_count + test_count >= len(run_ids):
                validation_count = test_count = 1
        elif len(run_ids) == 2:
            validation_count, test_count = 1, 0
        else:
            validation_count = test_count = 0
        train_end = len(run_ids) - validation_count - test_count
        validation_end = len(run_ids) - test_count
        for run_id in run_ids[:train_end]:
            assignments[run_id] = "train"
        for run_id in run_ids[train_end:validation_end]:
            assignments[run_id] = "validation"
        for run_id in run_ids[validation_end:]:
            assignments[run_id] = "test"
    return assignments


def _read_source(
    path: Path, *, exclude_run_ids: set[int] | None = None
) -> tuple[list[dict[str, float]], dict[str, object]]:
    rows: list[dict[str, float]] = []
    bad_raw_rows = 0
    for line in path.read_bytes().decode("utf-8", errors="replace").splitlines():
        if not line.startswith("RAW,"):
            continue
        values = next(csv.reader([line]))[1:]
        if len(values) != len(RAW_COLUMNS):
            bad_raw_rows += 1
            continue
        try:
            rows.append({name: float(value) for name, value in zip(RAW_COLUMNS, values, strict=True)})
        except ValueError as exc:
            raise ValueError(f"{path}: invalid numeric RAW row") from exc
    excluded = exclude_run_ids or set()
    observed_before_exclusion = {int(row["run_id"]) for row in rows}
    missing_exclusions = excluded.difference(observed_before_exclusion)
    if missing_exclusions:
        raise ValueError(f"{path}: excluded run IDs not present: {sorted(missing_exclusions)}")
    rows = [row for row in rows if int(row["run_id"]) not in excluded]
    if not rows:
        raise ValueError(f"{path}: no RAW rows")
    if bad_raw_rows:
        raise ValueError(f"{path}: {bad_raw_rows} malformed RAW rows")

    by_run: dict[int, list[dict[str, float]]] = {}
    for row in rows:
        by_run.setdefault(int(row["run_id"]), []).append(row)
    dt_values: list[int] = []
    max_cart_count_jump = 0
    for run_id, run_rows in by_run.items():
        sample_us = [int(row["sample_us"]) for row in run_rows]
        dt = [((later - earlier) & 0xFFFFFFFF) for earlier, later in zip(sample_us, sample_us[1:])]
        if not dt or statistics.median(dt) < 1_500 or statistics.median(dt) > 2_500:
            raise ValueError(f"{path}: run {run_id} is not near 500 Hz")
        dt_values.extend(dt)
        loop_count = [int(row["loop_count"]) for row in run_rows]
        if any(later <= earlier for earlier, later in zip(loop_count, loop_count[1:])):
            raise ValueError(f"{path}: run {run_id} loop_count is not strictly increasing")
        dropped = [int(row["dropped_samples"]) for row in run_rows]
        if dropped[-1] != dropped[0]:
            raise ValueError(f"{path}: run {run_id} dropped samples increased")
        cart_count = [int(row["cart_count"]) for row in run_rows]
        max_cart_count_jump = max(
            max_cart_count_jump,
            max((abs(later - earlier) for earlier, later in zip(cart_count, cart_count[1:])), default=0),
        )
    faults = sum(int(row["hard_fault"]) for row in rows)
    overrides = sum(int(row["soft_override"]) for row in rows)
    mismatches = sum(int(row["pwm_command"]) != int(row["pwm_applied"]) for row in rows)
    if faults or overrides or mismatches:
        raise ValueError(
            f"{path}: unsafe/inconsistent rows fault={faults}, override={overrides}, pwm_mismatch={mismatches}"
        )
    report = {
        "raw_rows": len(rows),
        "excluded_run_ids": sorted(excluded),
        "run_ids": sorted(by_run),
        "median_dt_us": float(statistics.median(dt_values)),
        "pwm_min": min(int(row["pwm_applied"]) for row in rows),
        "pwm_max": max(int(row["pwm_applied"]) for row in rows),
        "max_abs_cart_pos_m": max(abs(row["cart_pos_m"]) for row in rows),
        "max_cart_count_jump_per_sample": max_cart_count_jump,
        "hard_fault_rows": faults,
        "soft_override_rows": overrides,
        "pwm_command_applied_mismatch_rows": mismatches,
    }
    return rows, report


def _role_report(rows: list[dict[str, object]]) -> dict[str, object]:
    sample_us_by_run: dict[int, list[int]] = {}
    for row in rows:
        sample_us_by_run.setdefault(int(row["run_id"]), []).append(int(row["sample_us"]))
    dts = [
        ((later - earlier) & 0xFFFFFFFF)
        for samples in sample_us_by_run.values()
        for earlier, later in zip(samples, samples[1:])
    ]
    pwm = [int(row["pwm_applied"]) for row in rows]
    velocity = [float(row["cart_vel_m_s"]) for row in rows]
    return {
        "sample_count": len(rows),
        "run_count": len(sample_us_by_run),
        "run_ids": sorted(sample_us_by_run),
        "median_dt_us": float(statistics.median(dts)),
        "pwm_min": min(pwm),
        "pwm_max": max(pwm),
        "positive_pwm_samples": sum(value > 0 for value in pwm),
        "negative_pwm_samples": sum(value < 0 for value in pwm),
        "zero_pwm_samples": sum(value == 0 for value in pwm),
        "max_abs_cart_pos_m": max(abs(float(row["cart_pos_m"])) for row in rows),
        "max_abs_logged_cart_velocity_m_s": max(abs(value) for value in velocity),
    }


def _arrays_for_role(
    rows: list[dict[str, object]],
    *,
    regime_codes: dict[str, int],
    source_codes: dict[str, int],
) -> dict[str, np.ndarray]:
    sample_index_by_run: dict[int, int] = {}
    sample_indices: list[int] = []
    for row in rows:
        run_id = int(row["run_id"])
        sample_indices.append(sample_index_by_run.get(run_id, 0))
        sample_index_by_run[run_id] = sample_indices[-1] + 1
    return {
        "run_id": np.asarray([int(row["run_id"]) for row in rows], dtype=np.int64),
        "sample_index": np.asarray(sample_indices, dtype=np.int32),
        "sample_us": np.asarray([int(row["sample_us"]) for row in rows], dtype=np.uint32),
        "sequence_id": np.asarray([int(row["sequence_id"]) for row in rows], dtype=np.uint32),
        "rx_us": np.asarray([int(row["rx_us"]) for row in rows], dtype=np.uint32),
        "write_us": np.asarray([int(row["write_us"]) for row in rows], dtype=np.uint32),
        "pwm_applied": np.asarray([int(row["pwm_applied"]) for row in rows], dtype=np.int16),
        "cart_count": np.asarray([int(row["cart_count"]) for row in rows], dtype=np.int32),
        "cart_pos_m": np.asarray([row["cart_pos_m"] for row in rows], dtype=np.float32),
        "cart_vel_logged_m_s": np.asarray([row["cart_vel_m_s"] for row in rows], dtype=np.float32),
        "pole_count": np.asarray([int(row["pole_count"]) for row in rows], dtype=np.int32),
        "pole_angle_logged_rad": np.asarray([row["pole_angle_rad"] for row in rows], dtype=np.float32),
        "pole_vel_logged_rad_s": np.asarray([row["pole_vel_rad_s"] for row in rows], dtype=np.float32),
        "enabled": np.asarray([int(row["enabled"]) for row in rows], dtype=np.uint8),
        "loop_count": np.asarray([int(row["loop_count"]) for row in rows], dtype=np.uint32),
        "regime": np.asarray([regime_codes[str(row["regime"])] for row in rows], dtype=np.uint8),
        "source": np.asarray([source_codes[str(row["source_id"])] for row in rows], dtype=np.uint8),
    }


def build_dataset(
    manifest_path: Path,
    *,
    repo_root: Path,
    output_dir: Path,
    seed: int,
) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("canonical manifest schema_version must equal 1")
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("canonical manifest must contain sources")

    all_rows: dict[str, list[dict[str, object]]] = {"selection": [], "heldout": []}
    run_regimes: dict[int, str] = {}
    source_reports: list[dict[str, object]] = []
    source_ids: list[str] = []
    regimes: set[str] = set()
    seen_run_ids: set[int] = set()
    for source in sources:
        role = source.get("role")
        if role not in ROLE_VALUES:
            raise ValueError(f"invalid source role: {role!r}")
        source_id = str(source["source_id"])
        regime = str(source["regime"])
        path = repo_root / str(source["path"])
        observed_sha = sha256_file(path)
        if observed_sha != source.get("sha256"):
            raise ValueError(f"{path}: SHA-256 mismatch")
        excluded_run_ids = {int(value) for value in source.get("exclude_run_ids", [])}
        rows, report = _read_source(path, exclude_run_ids=excluded_run_ids)
        observed_run_ids = sorted({int(row["run_id"]) for row in rows})
        expected_run_ids = [int(value) for value in source["expected_run_ids"]]
        if observed_run_ids != expected_run_ids:
            raise ValueError(
                f"{path}: run IDs {observed_run_ids} do not match manifest {expected_run_ids}"
            )
        overlap = seen_run_ids.intersection(observed_run_ids)
        if overlap:
            raise ValueError(f"duplicate run IDs across sources: {sorted(overlap)}")
        seen_run_ids.update(observed_run_ids)
        for row in rows:
            row["source_id"] = source_id
            row["regime"] = regime
        all_rows[str(role)].extend(rows)
        if role == "selection":
            run_regimes.update({run_id: regime for run_id in observed_run_ids})
        source_ids.append(source_id)
        regimes.add(regime)
        source_reports.append({
            "source_id": source_id,
            "role": role,
            "regime": regime,
            "path": str(source["path"]),
            "sha256": observed_sha,
            **report,
        })

    if not all_rows["selection"] or not all_rows["heldout"]:
        raise ValueError("both selection and heldout sources are required")
    split_assignments = stratified_run_split(run_regimes, seed)
    regime_codes = {name: index for index, name in enumerate(sorted(regimes))}
    source_codes = {name: index for index, name in enumerate(source_ids)}
    selection_arrays = _arrays_for_role(
        all_rows["selection"], regime_codes=regime_codes, source_codes=source_codes
    )
    heldout_arrays = _arrays_for_role(
        all_rows["heldout"], regime_codes=regime_codes, source_codes=source_codes
    )
    arrays = {f"selection_{name}": value for name, value in selection_arrays.items()}
    arrays.update({f"heldout_{name}": value for name, value in heldout_arrays.items()})
    arrays["selection_split"] = np.asarray(
        [SPLIT_CODES[split_assignments[int(run_id)]] for run_id in selection_arrays["run_id"]],
        dtype=np.uint8,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "kinematic_dataset.npz", **arrays)
    report = {
        "schema_version": 1,
        "selection": _role_report(all_rows["selection"]),
        "heldout": _role_report(all_rows["heldout"]),
        "source_reports": source_reports,
        "split_run_ids": {
            split: sorted(run_id for run_id, assigned in split_assignments.items() if assigned == split)
            for split in SPLIT_CODES
        },
        "split_run_ids_by_regime": {
            regime: {
                split: sorted(
                    run_id for run_id, assigned in split_assignments.items()
                    if assigned == split and run_regimes[run_id] == regime
                )
                for split in SPLIT_CODES
            }
            for regime in sorted(set(run_regimes.values()))
        },
    }
    (output_dir / "kinematic_qc.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    artifact_manifest = {
        "schema_version": 1,
        "artifact_type": "mass_independent_v3_actuator_kinematics",
        "canonical_source_manifest": str(manifest_path.relative_to(repo_root)),
        "canonical_source_manifest_sha256": sha256_file(manifest_path),
        "source_sha256": {report["source_id"]: report["sha256"] for report in source_reports},
        "regime_codes": regime_codes,
        "source_codes": source_codes,
        "split_codes": SPLIT_CODES,
        "split_seed": seed,
        "split_unit": "whole_run_stratified_by_regime",
        "heldout_excluded_from_selection_splits": True,
        "input_pwm_field": "pwm_applied",
        "control_hz": 500,
        "policy_hz": 50,
        "force_labels_generated": False,
        "moving_mass_nominal_kg": 0.348,
        "moving_mass_nominal_status": "rough_provisional_not_trusted_measurement",
        "moving_mass_bounds_status": "required_before_force_labels",
    }
    (output_dir / "artifact_manifest.json").write_text(
        json.dumps(artifact_manifest, indent=2) + "\n", encoding="utf-8"
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260713)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_dataset(
        args.manifest.resolve(),
        repo_root=args.repo_root.resolve(),
        output_dir=args.output_dir.resolve(),
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
