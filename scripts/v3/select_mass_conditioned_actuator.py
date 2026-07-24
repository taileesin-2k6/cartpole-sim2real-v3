#!/usr/bin/env python3
"""Rank mass-conditioned actuator seeds using diagnostic true-Isaac replay."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.v3.evaluate_actuator_final_gates import evaluate_final_gates


MASSES = (0.325, 0.348, 0.360)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--base-0325-csv", type=Path, required=True)
    parser.add_argument("--base-0348-csv", type=Path, required=True)
    parser.add_argument("--base-0360-csv", type=Path, required=True)
    args = parser.parse_args()
    base_paths = {
        0.325: args.base_0325_csv,
        0.348: args.base_0348_csv,
        0.360: args.base_0360_csv,
    }

    candidates: list[dict[str, object]] = []
    for seed_dir in sorted(args.candidate_root.glob("seed_*")):
        if not seed_dir.is_dir():
            continue
        training = json.loads((seed_dir / "training_metrics.json").read_text(encoding="utf-8"))
        mass_reports: dict[str, object] = {}
        reversal_worst_ms = 0.0
        force_worst_mae_n = 0.0
        cart_position_worst_mae_m = 0.0
        all_gates_pass = True
        for mass in MASSES:
            tag = f"m{int(round(mass * 1000)):04d}"
            replay_dir = seed_dir / f"replay_{tag}"
            candidate_csv = replay_dir / "replay_samples.csv"
            summary = json.loads((replay_dir / "summary.json").read_text(encoding="utf-8"))
            gates = evaluate_final_gates(
                read_csv(base_paths[mass]), read_csv(candidate_csv), reused_heldout=True
            )
            gates["evaluation_mass_kg"] = mass
            gates["evaluation_scope"] = f"moving_mass_{mass:.3f}kg_reused_heldout_diagnostic_500hz"
            (replay_dir / "diagnostic_final_gates.json").write_text(
                json.dumps(gates, indent=2) + "\n", encoding="utf-8"
            )
            metrics = summary["metrics"]
            reversal_max = gates["reversal_timing"]["max_abs_error_ms"]
            reversal_worst_ms = max(reversal_worst_ms, float(reversal_max or float("inf")))
            force_worst_mae_n = max(force_worst_mae_n, float(metrics["force_error_n"]["all"]["mae"]))
            cart_position_worst_mae_m = max(
                cart_position_worst_mae_m,
                float(metrics["trajectory_active"]["cart_position_m"]["mae"]),
            )
            all_gates_pass = all_gates_pass and bool(gates["diagnostic_gate_pass"])
            mass_reports[f"{mass:.3f}"] = {
                "diagnostic_gate_pass": gates["diagnostic_gate_pass"],
                "reversal_mean_abs_error_ms": gates["reversal_timing"]["mean_abs_error_ms"],
                "reversal_max_abs_error_ms": reversal_max,
                "near_zero_force_gate_pass": gates["near_zero_force"]["gate_pass"],
                "near_zero_candidate_abs_force_p90_n": gates["near_zero_force"][
                    "candidate_abs_force_p90_n"
                ],
                "force_mae_n": metrics["force_error_n"]["all"]["mae"],
                "cart_position_mae_m": metrics["trajectory_active"]["cart_position_m"]["mae"],
                "cart_velocity_mae_m_s": metrics["trajectory_active"]["cart_velocity_m_s"]["mae"],
                "component_saturation_fraction": metrics["runtime_saturation"][
                    "component_saturation_fraction"
                ],
            }
        candidates.append({
            "seed": int(seed_dir.name.removeprefix("seed_")),
            "artifact_dir": str(seed_dir.resolve()),
            "all_three_mass_diagnostic_gates_pass": all_gates_pass,
            "worst_reversal_max_abs_error_ms": reversal_worst_ms,
            "worst_force_mae_n": force_worst_mae_n,
            "worst_cart_position_mae_m": cart_position_worst_mae_m,
            "validation_by_moving_mass_kg": training["validation_by_moving_mass_kg"],
            "replay_by_moving_mass_kg": mass_reports,
        })

    candidates.sort(key=lambda row: (
        not bool(row["all_three_mass_diagnostic_gates_pass"]),
        float(row["worst_reversal_max_abs_error_ms"]),
        float(row["worst_force_mae_n"]),
        float(row["worst_cart_position_mae_m"]),
    ))
    selection = {
        "schema_version": 1,
        "selection_basis": [
            "pass reversal and near-zero gates at 0.325, 0.348, and 0.360 kg",
            "minimize worst reversal maximum timing error",
            "minimize worst force MAE",
            "minimize worst active cart-position MAE",
        ],
        "evaluation_is_reused_heldout_diagnostic": True,
        "promotion_eligible": False,
        "selected_seed": None if not candidates else candidates[0]["seed"],
        "selected_artifact_dir": None if not candidates else candidates[0]["artifact_dir"],
        "candidates": candidates,
        "accepted_for_ppo": False,
        "next_gate": "Run one untouched sealed true-Isaac held-out replay before PPO promotion.",
    }
    output = args.candidate_root / "selection.json"
    output.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(selection, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
