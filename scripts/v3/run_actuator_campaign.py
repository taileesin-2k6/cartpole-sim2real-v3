#!/usr/bin/env python3
"""Plan and run guarded V3 actuator-identification campaigns."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys


@dataclass(frozen=True)
class CampaignRun:
    run_id: int
    kind: str
    seed: int
    duration_s: float = 8.0
    max_abs_pwm: int = 310


@dataclass(frozen=True)
class CampaignBlock:
    """One independently logged block inside a user-visible campaign phase."""

    run_id: int
    kind: str
    seed: int
    min_abs_pwm: int
    max_abs_pwm: int
    duration_s: float = 8.0


@dataclass(frozen=True)
class CampaignPhase:
    """A phase that the consolidated runner can execute without a new command."""

    name: str
    blocks: tuple[CampaignBlock, ...]
    reuse_artifact: str | None = None
    auto_recenter: bool = True
    settle_after_recenter_s: float = 3.0
    requires_high_pwm_gate: bool = False


PILOT_COUNTS = {
    "deadzone": 2,
    "random": 4,
    "reversal": 1,
    "coast": 1,
    "policy50": 2,
}


def build_consolidated_selection_plan(
    *,
    seed: int,
    completed_deadzone_log: Path | None = None,
) -> list[CampaignPhase]:
    """Collapse the ten attended pilot runs into four resumable phases.

    Raw block boundaries remain explicit so recentering, QC, derivatives, and
    later train/validation splitting never cross a physical discontinuity.
    Held-out replay is deliberately not part of this selection campaign.
    """
    next_id = 11_001

    def block(
        kind: str,
        *,
        min_abs_pwm: int,
        max_abs_pwm: int,
        duration_s: float = 8.0,
    ) -> CampaignBlock:
        nonlocal next_id
        index = next_id - 11_000
        result = CampaignBlock(
            run_id=next_id,
            kind=kind,
            seed=seed * 100 + index,
            min_abs_pwm=min_abs_pwm,
            max_abs_pwm=max_abs_pwm,
            duration_s=duration_s,
        )
        next_id += 1
        return result

    deadzone_blocks: tuple[CampaignBlock, ...]
    reuse_artifact: str | None
    if completed_deadzone_log is None:
        deadzone_blocks = (
            block("adaptive-deadzone", min_abs_pwm=120, max_abs_pwm=260),
        )
        reuse_artifact = None
    else:
        deadzone_blocks = ()
        reuse_artifact = str(completed_deadzone_log)

    return [
        CampaignPhase(
            name="deadzone",
            blocks=deadzone_blocks,
            reuse_artifact=reuse_artifact,
        ),
        CampaignPhase(
            name="balanced_random",
            blocks=(
                block("balanced-random", min_abs_pwm=0, max_abs_pwm=310),
                block("balanced-random", min_abs_pwm=311, max_abs_pwm=510),
                block("balanced-random", min_abs_pwm=511, max_abs_pwm=710),
                block("balanced-random", min_abs_pwm=711, max_abs_pwm=910),
            ),
            requires_high_pwm_gate=True,
        ),
        CampaignPhase(
            name="transients",
            blocks=(
                block("reversal", min_abs_pwm=240, max_abs_pwm=810),
                block("coast", min_abs_pwm=290, max_abs_pwm=510),
            ),
            requires_high_pwm_gate=True,
        ),
        CampaignPhase(
            name="policy50",
            blocks=(
                block("policy50", min_abs_pwm=0, max_abs_pwm=510),
                block("policy50", min_abs_pwm=0, max_abs_pwm=910),
            ),
            requires_high_pwm_gate=True,
        ),
    ]


def recenter_pwm_for_state(
    *,
    cart_count: int,
    hard_fault: bool,
    tolerance_counts: int = 120,
    abort_counts: int = 10_800,
) -> int:
    """Return the low signed PWM that drives the cart toward the original zero."""
    if hard_fault:
        raise RuntimeError("ESP32 hard fault during recenter")
    if abs(cart_count) > abort_counts:
        raise RuntimeError(f"unsafe recenter position: {cart_count} counts")
    if abs(cart_count) <= tolerance_counts:
        return 0
    return -200 if cart_count > 0 else 220


def inspect_raw_log(path: Path, *, expected_run_id: int) -> dict[str, object]:
    rows: list[list[str]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("RAW,"):
            continue
        values = next(csv.reader([line]))[1:]
        if len(values) == 19:
            rows.append(values)
    reasons: list[str] = []
    if len(rows) < 50:
        reasons.append("too_few_raw_rows")
    run_ids = {int(float(row[0])) for row in rows}
    if run_ids != {expected_run_id}:
        reasons.append("run_id_mismatch")
    sample_us = [int(float(row[1])) for row in rows]
    dts = [((later - earlier) & 0xFFFFFFFF) for earlier, later in zip(sample_us, sample_us[1:])]
    median_dt_us = float(statistics.median(dts)) if dts else None
    if median_dt_us is None or not 1500.0 <= median_dt_us <= 2500.0:
        reasons.append("sample_rate_not_500hz")
    if any(int(float(row[15])) for row in rows):
        reasons.append("soft_override")
    if any(int(float(row[16])) for row in rows):
        reasons.append("hard_fault")
    dropped = [int(float(row[18])) for row in rows]
    if dropped and dropped[-1] != dropped[0]:
        reasons.append("dropped_samples_increased")
    if rows and not any(int(float(row[14])) for row in rows):
        reasons.append("motor_never_enabled")
    recommendations: list[str] = []
    if "soft_override" in reasons or "hard_fault" in reasons:
        recommendations.append("recenter_then_reduce_pwm_or_burst_duration")
    if "dropped_samples_increased" in reasons:
        recommendations.append("discard_run_then_check_serial_and_pi_load")
    if "sample_rate_not_500hz" in reasons:
        recommendations.append("discard_run_then_check_firmware_and_serial_timing")
    return {
        "accepted": not reasons,
        "reasons": reasons,
        "recommendations": recommendations,
        "raw_rows": len(rows),
        "median_dt_us": median_dt_us,
        "run_ids": sorted(run_ids),
        "dropped_first_last": [dropped[0], dropped[-1]] if dropped else None,
    }


def build_campaign_plan(stage: str, *, campaign_role: str, seed: int) -> list[CampaignRun]:
    if stage != "pilot":
        raise ValueError(f"Unsupported campaign stage: {stage}")
    if campaign_role not in {"selection", "heldout"}:
        raise ValueError(f"Unsupported campaign role: {campaign_role}")

    rng = random.Random(seed)
    kinds = [kind for kind, count in PILOT_COUNTS.items() for _ in range(count)]
    rng.shuffle(kinds)
    run_id_start = 10_000 if campaign_role == "selection" else 20_000
    return [
        CampaignRun(run_id=run_id_start + index, kind=kind, seed=seed * 100 + index)
        for index, kind in enumerate(kinds, start=1)
    ]


def collector_command(
    run: CampaignRun,
    *,
    port: str,
    output: Path,
    python_executable: str,
) -> list[str]:
    collector = Path(__file__).with_name("collect_direct_pwm.py")
    return [
        python_executable,
        str(collector),
        "--port", port,
        "--kind", run.kind,
        "--run-id", str(run.run_id),
        "--seed", str(run.seed),
        "--duration-s", str(run.duration_s),
        "--max-abs-pwm", str(run.max_abs_pwm),
        "--output", str(output),
        "--i-understand-motion-risk",
    ]


def write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pilot", "consolidated"), default="pilot")
    parser.add_argument("--campaign-role", choices=("selection", "heldout"), default="selection")
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--port", default="/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--condition-note", default="")
    parser.add_argument(
        "--completed-deadzone-log",
        type=Path,
        help="Reuse an accepted deadzone artifact instead of collecting it again",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.stage == "consolidated":
        if args.campaign_role != "selection":
            raise SystemExit("The consolidated stage is selection-only; held-out must remain separate")
        phases = build_consolidated_selection_plan(
            seed=args.seed,
            completed_deadzone_log=args.completed_deadzone_log,
        )
        print(json.dumps({
            "stage": args.stage,
            "campaign_role": args.campaign_role,
            "seed": args.seed,
            "phases": [asdict(phase) for phase in phases],
            "heldout_excluded": True,
        }, indent=2))
        if args.plan_only:
            return 0
        raise SystemExit(
            "Consolidated motion execution is safety-locked until the asymmetric rail limits "
            "and the >310 PWM stopping-distance gate are implemented and validated"
        )

    plan = build_campaign_plan(args.stage, campaign_role=args.campaign_role, seed=args.seed)
    print(json.dumps({
        "stage": args.stage,
        "campaign_role": args.campaign_role,
        "seed": args.seed,
        "runs": [asdict(run) for run in plan],
    }, indent=2))
    if args.plan_only:
        return 0
    if not args.execute:
        raise SystemExit("Pass --plan-only to inspect or --execute to run the attended campaign")
    if args.output_dir is None:
        raise SystemExit("--output-dir is required with --execute")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, object] = {
        "schema_version": 1,
        "stage": args.stage,
        "campaign_role": args.campaign_role,
        "seed": args.seed,
        "condition_note": args.condition_note,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "complete": False,
        "runs": [],
    }
    manifest_path = args.output_dir / "campaign_manifest.json"
    write_json_atomic(manifest_path, manifest)
    run_records: list[dict[str, object]] = []
    for index, run in enumerate(plan, start=1):
        print(
            f"\n[{index}/{len(plan)}] {run.kind}, run_id={run.run_id}, "
            f"seed={run.seed}, cap=+/-{run.max_abs_pwm}"
        )
        confirmation = input(
            "Manually recenter cart, confirm clear rail/E-stop and pole hanging down; type RUN: "
        ).strip()
        if confirmation != "RUN":
            print("Campaign stopped before motion; confirmation was not RUN")
            return 3
        output = args.output_dir / f"run_{run.run_id}_{run.kind}.log"
        command = collector_command(
            run,
            port=args.port,
            output=output,
            python_executable=sys.executable,
        )
        completed = subprocess.run(command, check=False)
        record: dict[str, object] = {**asdict(run), "output": output.name, "collector_exit_code": completed.returncode}
        if completed.returncode != 0 or not output.is_file():
            record.update({"accepted": False, "reasons": ["collector_failed"]})
            run_records.append(record)
            manifest["runs"] = run_records
            write_json_atomic(manifest_path, manifest)
            return 2
        qc = inspect_raw_log(output, expected_run_id=run.run_id)
        record.update({"sha256": sha256_file(output), "qc": qc, "accepted": qc["accepted"]})
        run_records.append(record)
        manifest["runs"] = run_records
        write_json_atomic(manifest_path, manifest)
        print(json.dumps(qc, indent=2))
        if not qc["accepted"]:
            print("QC rejected the run; campaign stopped before the next motion")
            return 2
    manifest["complete"] = True
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json_atomic(manifest_path, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
