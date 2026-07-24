#!/usr/bin/env python3
"""Compare real PWM timing with a fixed-delay candidate without executing Isaac Sim."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from command_delay import summarize_fixed_delay_replay


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_dir", type=Path)
    parser.add_argument("--delay-steps", type=int, required=True)
    parser.add_argument("--physics-dt-ms", type=float, default=2.0)
    args = parser.parse_args()
    if args.delay_steps < 0 or args.physics_dt_ms <= 0:
        raise SystemExit("delay steps must be non-negative and physics dt positive")

    with (args.campaign_dir / "delay_samples.csv").open(encoding="utf-8", newline="") as source:
        rows = [row for row in csv.DictReader(source) if row["valid"] == "True"]
    fixed_delay_ms = args.delay_steps * args.physics_dt_ms
    totals = [float(row["delay_command_total_ms"]) for row in rows]
    summary = summarize_fixed_delay_replay(
        totals, fixed_delay_ms=fixed_delay_ms, physics_dt_ms=args.physics_dt_ms
    )

    event_fields = (
        "run_id", "trial_id", "sequence_id", "requested_pwm", "real_applied_delay_ms",
        "sim_applied_delay_ms", "signed_timing_error_ms", "absolute_timing_error_ms",
        "within_one_physics_tick",
    )
    event_rows: list[dict[str, object]] = []
    for row, real_delay in zip(rows, totals):
        signed_error = fixed_delay_ms - real_delay
        event_rows.append({
            "run_id": row["run_id"], "trial_id": row["trial_id"],
            "sequence_id": row["sequence_id"], "requested_pwm": row["requested_pwm"],
            "real_applied_delay_ms": real_delay, "sim_applied_delay_ms": fixed_delay_ms,
            "signed_timing_error_ms": signed_error,
            "absolute_timing_error_ms": abs(signed_error),
            "within_one_physics_tick": abs(signed_error) <= args.physics_dt_ms,
        })
    with (args.campaign_dir / "fixed_delay_candidate_errors.csv").open(
        "w", encoding="utf-8", newline=""
    ) as output:
        writer = csv.DictWriter(output, fieldnames=event_fields)
        writer.writeheader()
        writer.writerows(event_rows)

    by_pwm: dict[str, dict[str, float | int]] = {}
    for pwm in sorted({int(row["requested_pwm"]) for row in rows}):
        selected = [float(row["delay_command_total_ms"]) for row in rows
                    if int(row["requested_pwm"]) == pwm]
        by_pwm[str(pwm)] = summarize_fixed_delay_replay(
            selected, fixed_delay_ms=fixed_delay_ms, physics_dt_ms=args.physics_dt_ms
        )
    report = {
        **summary,
        "comparison_only": True,
        "executes_isaac_sim": False,
        "by_pwm": by_pwm,
        "candidate_within_one_tick": summary["fraction_within_one_physics_tick"] == 1.0,
    }
    (args.campaign_dir / "fixed_delay_candidate_comparison.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0 if report["candidate_within_one_tick"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
