from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "v3"))

from prepare_actuator_kinematic_dataset import build_dataset, stratified_run_split  # noqa: E402


def write_log(path: Path, run_ids: list[int], *, hard_fault_run_ids: set[int] | None = None) -> str:
    lines: list[str] = []
    loop_count = 0
    for run_id in run_ids:
        for sample in range(40):
            fields = [
                run_id, sample * 2000, sample // 10, 0, 0,
                220 if sample >= 10 else 0,
                220 if sample >= 10 else 0,
                220 if sample >= 10 else 0,
                sample, sample / 60000.0, 0.01,
                800, 3.1415926, 0.0,
                1, 0, int(run_id in (hard_fault_run_ids or set())), loop_count, 0,
            ]
            lines.append("RAW," + ",".join(str(value) for value in fields))
            loop_count += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_stratified_split_keeps_whole_runs_and_each_regime_represented() -> None:
    assignments = stratified_run_split(
        {
            1: "deadzone", 2: "deadzone", 3: "deadzone", 4: "deadzone",
            10: "random", 11: "random", 12: "random", 13: "random",
        },
        seed=20260713,
    )

    assert set(assignments) == {1, 2, 3, 4, 10, 11, 12, 13}
    for regime_ids in ({1, 2, 3, 4}, {10, 11, 12, 13}):
        assert {assignments[run_id] for run_id in regime_ids} == {"train", "validation", "test"}


def test_builder_keeps_heldout_separate_and_generates_no_force_labels(tmp_path: Path) -> None:
    selection = tmp_path / "selection.log"
    heldout = tmp_path / "heldout.log"
    selection_sha = write_log(selection, [1, 2, 3, 4])
    heldout_sha = write_log(heldout, [101])
    manifest = {
        "schema_version": 1,
        "sources": [
            {
                "source_id": "selection_deadzone",
                "role": "selection",
                "regime": "deadzone",
                "path": selection.name,
                "sha256": selection_sha,
                "expected_run_ids": [1, 2, 3, 4],
            },
            {
                "source_id": "heldout_policy50",
                "role": "heldout",
                "regime": "policy50",
                "path": heldout.name,
                "sha256": heldout_sha,
                "expected_run_ids": [101],
            },
        ],
        "rejected_sources": [],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    output = tmp_path / "artifact"
    report = build_dataset(manifest_path, repo_root=tmp_path, output_dir=output, seed=20260713)

    data = np.load(output / "kinematic_dataset.npz")
    assert set(np.unique(data["selection_run_id"])) == {1, 2, 3, 4}
    assert set(np.unique(data["heldout_run_id"])) == {101}
    assert not any("force" in key for key in data.files)
    assert set(np.unique(data["selection_split"])) == {0, 1, 2}
    assert report["selection"]["run_count"] == 4
    assert report["heldout"]["run_count"] == 1

    artifact_manifest = json.loads((output / "artifact_manifest.json").read_text())
    assert artifact_manifest["force_labels_generated"] is False
    assert artifact_manifest["moving_mass_bounds_status"] == "required_before_force_labels"
    assert artifact_manifest["heldout_excluded_from_selection_splits"] is True


def test_builder_rejects_raw_log_hash_mismatch(tmp_path: Path) -> None:
    log = tmp_path / "selection.log"
    write_log(log, [1])
    manifest = {
        "schema_version": 1,
        "sources": [{
            "source_id": "bad",
            "role": "selection",
            "regime": "deadzone",
            "path": log.name,
            "sha256": "0" * 64,
            "expected_run_ids": [1],
        }],
        "rejected_sources": [],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    try:
        build_dataset(manifest_path, repo_root=tmp_path, output_dir=tmp_path / "out", seed=1)
    except ValueError as exc:
        assert "SHA-256 mismatch" in str(exc)
    else:
        raise AssertionError("hash mismatch must reject the dataset")


def test_builder_can_explicitly_exclude_stationary_or_stopped_runs_before_qc(tmp_path: Path) -> None:
    selection = tmp_path / "selection.log"
    heldout = tmp_path / "heldout.log"
    selection_sha = write_log(selection, [0, 1, 2, 3, 4], hard_fault_run_ids={0})
    heldout_sha = write_log(heldout, [101])
    manifest = {
        "schema_version": 1,
        "sources": [
            {
                "source_id": "selection_with_stationary",
                "role": "selection",
                "regime": "reversal",
                "path": selection.name,
                "sha256": selection_sha,
                "exclude_run_ids": [0],
                "expected_run_ids": [1, 2, 3, 4],
            },
            {
                "source_id": "heldout",
                "role": "heldout",
                "regime": "policy50",
                "path": heldout.name,
                "sha256": heldout_sha,
                "expected_run_ids": [101],
            },
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    output = tmp_path / "artifact"
    report = build_dataset(manifest_path, repo_root=tmp_path, output_dir=output, seed=1)

    data = np.load(output / "kinematic_dataset.npz")
    assert set(np.unique(data["selection_run_id"])) == {1, 2, 3, 4}
    source_report = next(item for item in report["source_reports"] if item["source_id"] == "selection_with_stationary")
    assert source_report["excluded_run_ids"] == [0]
