from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "v3"))

from run_actuator_campaign import (  # noqa: E402
    build_campaign_plan,
    build_consolidated_selection_plan,
    collector_command,
    inspect_raw_log,
    recenter_pwm_for_state,
)


def test_consolidated_selection_plan_merges_repeated_user_runs(tmp_path: Path) -> None:
    deadzone_log = tmp_path / "run_10001_deadzone.log"

    phases = build_consolidated_selection_plan(
        seed=20260713,
        completed_deadzone_log=deadzone_log,
    )

    assert [phase.name for phase in phases] == [
        "deadzone",
        "balanced_random",
        "transients",
        "policy50",
    ]
    assert phases[0].reuse_artifact == str(deadzone_log)
    assert phases[0].blocks == ()
    assert [block.max_abs_pwm for block in phases[1].blocks] == [310, 510, 710, 910]
    assert [block.kind for block in phases[2].blocks] == ["reversal", "coast"]
    assert [block.kind for block in phases[3].blocks] == ["policy50", "policy50"]
    assert len({block.run_id for phase in phases for block in phase.blocks}) == 8


def test_consolidated_plan_is_available_as_one_plan_only_command(tmp_path: Path) -> None:
    deadzone_log = tmp_path / "run_10001_deadzone.log"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "v3" / "run_actuator_campaign.py"),
            "--stage", "consolidated",
            "--plan-only",
            "--completed-deadzone-log", str(deadzone_log),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["stage"] == "consolidated"
    assert len(payload["phases"]) == 4
    assert "runs" not in payload


def test_pilot_plan_has_unique_ids_and_the_approved_sequence_mix() -> None:
    plan = build_campaign_plan("pilot", campaign_role="selection", seed=20260713)

    kinds = [run.kind for run in plan]
    assert {kind: kinds.count(kind) for kind in set(kinds)} == {
        "deadzone": 2,
        "random": 4,
        "reversal": 1,
        "coast": 1,
        "policy50": 2,
    }
    assert len({run.run_id for run in plan}) == len(plan) == 10
    assert {run.max_abs_pwm for run in plan} == {310}
    stochastic = [run.seed for run in plan if run.kind in {"random", "policy50"}]
    assert len(set(stochastic)) == len(stochastic)


def test_qc_accepts_clean_500hz_run(tmp_path: Path) -> None:
    log = tmp_path / "run.log"
    lines = []
    for index in range(100):
        fields = [
            10001, index * 2000, index // 10, 0, 0, 0, 0, 0,
            index, index / 60000.0, 0.0, 800, 3.1415926, 0.0,
            1, 0, 0, index, 0,
        ]
        lines.append("RAW," + ",".join(str(value) for value in fields))
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = inspect_raw_log(log, expected_run_id=10001)

    assert report["accepted"] is True
    assert report["raw_rows"] == 100
    assert report["median_dt_us"] == 2000.0


def test_qc_rejects_safety_override_and_recommends_less_aggressive_motion(tmp_path: Path) -> None:
    log = tmp_path / "unsafe.log"
    lines = []
    for index in range(100):
        soft_override = 1 if index == 70 else 0
        fields = [
            10002, index * 2000, index // 10, 0, 0, 510, 0 if soft_override else 510, 0,
            index, index / 60000.0, 0.0, 800, 3.1415926, 0.0,
            1, soft_override, 0, index, 0,
        ]
        lines.append("RAW," + ",".join(str(value) for value in fields))
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = inspect_raw_log(log, expected_run_id=10002)

    assert report["accepted"] is False
    assert "soft_override" in report["reasons"]
    assert "recenter_then_reduce_pwm_or_burst_duration" in report["recommendations"]


def test_collector_command_preserves_pilot_cap_and_motion_acknowledgement(tmp_path: Path) -> None:
    run = build_campaign_plan("pilot", campaign_role="selection", seed=20260713)[0]
    command = collector_command(
        run,
        port="/dev/serial/by-id/esp32",
        output=tmp_path / "run.log",
        python_executable="python3",
    )

    assert command[0] == "python3"
    assert command[command.index("--max-abs-pwm") + 1] == "310"
    assert command[command.index("--run-id") + 1] == str(run.run_id)
    assert "--i-understand-motion-risk" in command


def test_auto_recenter_uses_low_pwm_toward_zero_and_rejects_unsafe_state() -> None:
    assert recenter_pwm_for_state(cart_count=500, hard_fault=False) == -200
    assert recenter_pwm_for_state(cart_count=-500, hard_fault=False) == 220
    assert recenter_pwm_for_state(cart_count=100, hard_fault=False) == 0

    for count, fault in ((10_801, False), (0, True)):
        try:
            recenter_pwm_for_state(cart_count=count, hard_fault=fault)
        except RuntimeError:
            pass
        else:
            raise AssertionError("unsafe recenter state was accepted")
