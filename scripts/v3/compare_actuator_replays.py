#!/usr/bin/env python3
"""Combine independently launched Isaac replay modes into one comparison report."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from actuator_heldout_replay import error_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--candidate", action="append", required=True, metavar="NAME=DIR")
    parser.add_argument("--selected", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _load_rows(directory: Path) -> list[dict[str, str]]:
    with (directory / "replay_samples.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _force_metrics(rows: list[dict[str, str]]) -> dict[str, object]:
    result: dict[str, object] = {}
    sections = {
        "active_all": lambda row: int(row["target_index"]) >= 100,
        "first_0p5s": lambda row: 100 <= int(row["target_index"]) < 350,
    }
    for section, time_predicate in sections.items():
        result[section] = {}
        for direction, direction_predicate in {
            "all": lambda row: True,
            "right": lambda row: int(row["pwm_real"]) > 0,
            "left": lambda row: int(row["pwm_real"]) < 0,
            "zero": lambda row: int(row["pwm_real"]) == 0,
        }.items():
            subset = [row for row in rows if time_predicate(row) and direction_predicate(row)]
            errors = np.asarray([
                float(row["force_sim_n"]) - float(row["force_real_n"]) for row in subset
            ])
            result[section][direction] = {"samples": len(subset), **error_metrics(errors)}
    return result


def _plot_run(
    output: Path, run_id: int, series: dict[str, list[dict[str, str]]]
) -> None:
    fields = (
        ("cart_pos_real_m", "cart_pos_sim_m", "cart position (m)"),
        ("cart_vel_real_m_s", "cart_vel_sim_m_s", "cart velocity (m/s)"),
        ("pole_angle_real_rad", "pole_angle_sim_rad", "pole angle (rad)"),
        ("pole_vel_real_rad_s", "pole_vel_sim_rad_s", "pole velocity (rad/s)"),
    )
    fig, axes = plt.subplots(4, 1, figsize=(11, 12), sharex=True)
    real_rows = [row for row in next(iter(series.values())) if int(row["run_id"]) == run_id]
    time = [float(row["time_s"]) for row in real_rows]
    for axis, (real_field, sim_field, label) in zip(axes, fields, strict=True):
        axis.plot(time, [float(row[real_field]) for row in real_rows], color="black", linewidth=2, label="real")
        for name, rows in series.items():
            run_rows = [row for row in rows if int(row["run_id"]) == run_id]
            axis.plot(time, [float(row[sim_field]) for row in run_rows], linewidth=1.2, label=name)
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
    axes[0].legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(f"V3 untouched held-out run {run_id}")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    candidates: dict[str, Path] = {}
    for value in args.candidate:
        name, separator, raw_path = value.partition("=")
        if not separator or not name or not raw_path:
            raise ValueError(f"invalid --candidate {value!r}; expected NAME=DIR")
        candidates[name] = Path(raw_path)
    if args.selected not in candidates:
        raise ValueError("--selected must name one of the candidates")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    base_rows = _load_rows(args.base_dir)
    candidate_rows = {name: _load_rows(path) for name, path in candidates.items()}
    base_summary = json.loads((args.base_dir / "summary.json").read_text(encoding="utf-8"))
    candidate_summaries = {
        name: json.loads((path / "summary.json").read_text(encoding="utf-8"))
        for name, path in candidates.items()
    }
    heldout_regimes = sorted(base_summary["metrics"].get("by_regime", {}))
    expanded_heldout = {"deadzone", "coast", "policy50", "reversal"}.issubset(heldout_regimes)
    report = {
        "schema_version": 1,
        "selection_scope": (
            "nominal_0p348kg_expanded_untouched_heldout"
            if expanded_heldout
            else "nominal_0p348kg_untouched_policy50_heldout"
        ),
        "heldout_regimes": heldout_regimes,
        "selected_candidate": args.selected,
        "selection_reason": (
            "The candidate was frozen before this held-out replay. This report evaluates it without "
            "retraining, filter selection, or threshold tuning on these held-out runs."
        ),
        "base_only": {"summary": base_summary["metrics"], "force_windows": _force_metrics(base_rows)},
        "candidates": {
            name: {
                "summary": candidate_summaries[name]["metrics"],
                "force_windows": _force_metrics(candidate_rows[name]),
                "artifact_hashes": candidate_summaries[name]["artifact_hashes"],
            }
            for name in candidates
        },
        "accepted_for_ppo": False,
        "promotion_blocker": (
            "Nominal expanded held-out replay is present. Promotion still requires moving-mass "
            "endpoint sensitivity replays, an explicitly computed reversal-timing gate, and a "
            "near-zero phantom-force gate."
            if expanded_heldout
            else "The final gate still lacks independent deadzone, coast, and reversal held-out regimes."
        ),
    }
    (args.output_dir / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plot_series = {"base_only": base_rows, **candidate_rows}
    for run_id in sorted({int(row["run_id"]) for row in base_rows}):
        _plot_run(args.output_dir / f"run_{run_id}_overlay.png", run_id, plot_series)
    print(json.dumps({
        "selected_candidate": args.selected,
        "accepted_for_ppo": False,
        "output": str((args.output_dir / "comparison.json").resolve()),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
