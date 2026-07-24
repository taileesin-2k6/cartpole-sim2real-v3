#!/usr/bin/env python3
"""Evaluate the complete final 500 Hz actuator promotion contract."""

from __future__ import annotations

from collections import defaultdict
import argparse
import csv
import json
import math
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from scripts.v3.actuator_replay_contract import evaluation_provenance


def _number(row: Mapping[str, object], key: str) -> float:
    return float(row[key])


def _row_key(row: Mapping[str, object]) -> tuple[int, int]:
    return int(row["run_id"]), int(row["target_index"])


def _aligned_pairs(
    base_rows: Iterable[Mapping[str, object]],
    candidate_rows: Iterable[Mapping[str, object]],
) -> list[tuple[Mapping[str, object], Mapping[str, object]]]:
    base = {_row_key(row): row for row in base_rows}
    candidate = {_row_key(row): row for row in candidate_rows}
    if base.keys() != candidate.keys():
        missing_base = sorted(candidate.keys() - base.keys())[:10]
        missing_candidate = sorted(base.keys() - candidate.keys())[:10]
        raise ValueError(
            "base/candidate replay samples are not aligned: "
            f"missing_base={missing_base}, missing_candidate={missing_candidate}"
        )
    return [(base[key], candidate[key]) for key in sorted(base)]


def pwm_alignment_metrics(
    base_rows: Iterable[Mapping[str, object]],
    candidate_rows: Iterable[Mapping[str, object]],
) -> dict[str, object]:
    """Require exact real applied-PWM injection in both promotion replays."""
    pairs = _aligned_pairs(base_rows, candidate_rows)
    contracts = {
        str(row.get("replay_input_contract", "missing"))
        for pair in pairs for row in pair
    }
    matches = [
        int(base.get("pwm_sim", base["pwm_real"])) == int(base["pwm_real"])
        and int(candidate.get("pwm_sim", candidate["pwm_real"])) == int(candidate["pwm_real"])
        and int(base["pwm_real"]) == int(candidate["pwm_real"])
        for base, candidate in pairs
    ]
    by_regime: dict[str, float] = {}
    for regime in sorted({int(candidate["regime_code"]) for _, candidate in pairs}):
        selected = [
            matches[index]
            for index, (_, candidate) in enumerate(pairs)
            if int(candidate["regime_code"]) == regime
        ]
        by_regime[str(regime)] = float(np.mean(selected))
    fraction = float(np.mean(matches)) if matches else 0.0
    contract_pass = contracts == {"applied_pwm_500hz"}
    return {
        "required_input_contract": "applied_pwm_500hz",
        "observed_input_contracts": sorted(contracts),
        "samples": len(matches),
        "match_fraction": fraction,
        "match_fraction_by_regime": by_regime,
        "gate_pass": bool(matches and contract_pass and fraction == 1.0),
    }


def _mae(rows: list[Mapping[str, object]], sim_key: str, real_key: str, *, circular: bool = False) -> float:
    if circular:
        errors = [
            math.atan2(
                math.sin(_number(row, sim_key) - _number(row, real_key)),
                math.cos(_number(row, sim_key) - _number(row, real_key)),
            )
            for row in rows
        ]
    else:
        errors = [_number(row, sim_key) - _number(row, real_key) for row in rows]
    return float(np.mean(np.abs(errors)))


def fidelity_metrics(
    base_rows: Iterable[Mapping[str, object]],
    candidate_rows: Iterable[Mapping[str, object]],
    *,
    maximum_regime_force_mae_ratio: float = 1.10,
    required_regime_codes: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> dict[str, object]:
    """Require overall force improvement and bounded trajectory/regime regressions."""
    pairs = _aligned_pairs(base_rows, candidate_rows)
    base = [pair[0] for pair in pairs]
    candidate = [pair[1] for pair in pairs]
    required = {
        "force_real_n", "force_sim_n", "cart_pos_real_m", "cart_pos_sim_m",
        "cart_vel_real_m_s", "cart_vel_sim_m_s", "pole_angle_real_rad",
        "pole_angle_sim_rad", "pole_vel_real_rad_s", "pole_vel_sim_rad_s",
    }
    missing = sorted({key for row in base + candidate for key in required if key not in row})
    if missing:
        return {"missing_fields": missing, "gate_pass": False}

    base_force_mae = _mae(base, "force_sim_n", "force_real_n")
    candidate_force_mae = _mae(candidate, "force_sim_n", "force_real_n")
    observed_regimes = sorted({int(row["regime_code"]) for row in candidate})
    by_regime: dict[str, dict[str, object]] = {}
    regime_pass = True
    for regime in required_regime_codes:
        base_subset = [row for row in base if int(row["regime_code"]) == regime]
        candidate_subset = [row for row in candidate if int(row["regime_code"]) == regime]
        if not base_subset or not candidate_subset:
            by_regime[str(regime)] = {"samples": 0, "gate_pass": False}
            regime_pass = False
            continue
        base_mae = _mae(base_subset, "force_sim_n", "force_real_n")
        candidate_mae = _mae(candidate_subset, "force_sim_n", "force_real_n")
        allowed = base_mae * maximum_regime_force_mae_ratio + 0.01
        passed = candidate_mae <= allowed
        regime_pass = regime_pass and passed
        by_regime[str(regime)] = {
            "samples": len(candidate_subset),
            "base_force_mae_n": base_mae,
            "candidate_force_mae_n": candidate_mae,
            "maximum_allowed_candidate_force_mae_n": allowed,
            "gate_pass": passed,
        }

    trajectory_specs = {
        "cart_position_m": ("cart_pos_sim_m", "cart_pos_real_m", False, 0.0005),
        "cart_velocity_m_s": ("cart_vel_sim_m_s", "cart_vel_real_m_s", False, 0.005),
        "pole_angle_rad": ("pole_angle_sim_rad", "pole_angle_real_rad", True, 0.005),
        "pole_velocity_rad_s": ("pole_vel_sim_rad_s", "pole_vel_real_rad_s", False, 0.05),
    }
    trajectory: dict[str, dict[str, object]] = {}
    trajectory_pass = True
    for name, (sim_key, real_key, circular, tolerance) in trajectory_specs.items():
        base_mae = _mae(base, sim_key, real_key, circular=circular)
        candidate_mae = _mae(candidate, sim_key, real_key, circular=circular)
        allowed = base_mae * 1.10 + tolerance
        passed = candidate_mae <= allowed
        trajectory_pass = trajectory_pass and passed
        trajectory[name] = {
            "base_mae": base_mae,
            "candidate_mae": candidate_mae,
            "maximum_allowed_candidate_mae": allowed,
            "gate_pass": passed,
        }

    overall_force_pass = candidate_force_mae <= base_force_mae
    complete_regimes = all(regime in observed_regimes for regime in required_regime_codes)
    return {
        "required_regime_codes": list(required_regime_codes),
        "observed_regime_codes": observed_regimes,
        "base_force_mae_n": base_force_mae,
        "candidate_force_mae_n": candidate_force_mae,
        "overall_force_improves": overall_force_pass,
        "maximum_regime_force_mae_ratio": maximum_regime_force_mae_ratio,
        "by_regime": by_regime,
        "trajectory": trajectory,
        "gate_pass": bool(overall_force_pass and complete_regimes and regime_pass and trajectory_pass),
    }


def saturation_metrics(
    candidate_rows: Iterable[Mapping[str, object]],
    *,
    maximum_fraction: float = 0.05,
) -> dict[str, object]:
    """Bound residual and final-force clamp saturation on the sealed replay."""
    rows = list(candidate_rows)
    required = {"network_component_n", "force_preclamp_n"}
    missing = sorted({key for row in rows for key in required if key not in row})
    if missing:
        return {"missing_fields": missing, "gate_pass": False}
    component_saturated = [
        abs(_number(row, "network_component_n"))
        >= 0.98 * float(row.get("network_component_limit_n", 1.8))
        for row in rows
    ]
    final_clamped = [
        abs(_number(row, "force_preclamp_n"))
        >= float(row.get("force_limit_n", 3.25))
        for row in rows
    ]
    component_fraction = float(np.mean(component_saturated)) if rows else 1.0
    clamp_fraction = float(np.mean(final_clamped)) if rows else 1.0
    return {
        "maximum_fraction": maximum_fraction,
        "component_saturation_fraction": component_fraction,
        "final_force_clamp_fraction": clamp_fraction,
        "gate_pass": bool(
            rows
            and component_fraction <= maximum_fraction
            and clamp_fraction <= maximum_fraction
        ),
    }


def _zero_crossing_time(
    rows: list[Mapping[str, object]],
    start: int,
    *,
    velocity_key: str,
    incoming_sign: int,
    search_s: float,
) -> float | None:
    start_time = _number(rows[start], "time_s")
    for index in range(start, len(rows)):
        if _number(rows[index], "time_s") - start_time > search_s:
            break
        before = _number(rows[index - 1], velocity_key)
        after = _number(rows[index], velocity_key)
        if incoming_sign * before >= 0.0 and incoming_sign * after <= 0.0 and before != after:
            t0 = _number(rows[index - 1], "time_s")
            t1 = _number(rows[index], "time_s")
            return t0 - before * (t1 - t0) / (after - before)
    return None


def reversal_timing_metrics(
    rows: Iterable[Mapping[str, object]],
    *,
    max_error_s: float = 0.020,
    minimum_real_velocity_m_s: float = 0.025,
    search_s: float = 0.300,
    command_alignment_search_s: float = 0.020,
) -> dict[str, object]:
    """Compare real and sim reversal response latency after their applied PWM reversals."""
    grouped: dict[int, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["run_id"])].append(row)

    events: list[dict[str, object]] = []
    errors_s: list[float] = []
    unmatched = 0
    for run_id, run_rows in grouped.items():
        run_rows.sort(key=lambda row: _number(row, "time_s"))
        for index in range(1, len(run_rows)):
            old_pwm = int(run_rows[index - 1]["pwm_real"])
            new_pwm = int(run_rows[index]["pwm_real"])
            if old_pwm * new_pwm >= 0:
                continue
            old_deadzone = 198 if old_pwm > 0 else 170
            new_deadzone = 198 if new_pwm > 0 else 170
            incoming_sign = 1 if old_pwm > 0 else -1
            real_velocity = _number(run_rows[index - 1], "cart_vel_real_m_s")
            if (
                abs(old_pwm) <= old_deadzone
                or abs(new_pwm) <= new_deadzone
                or incoming_sign * real_velocity < minimum_real_velocity_m_s
            ):
                continue
            real_crossing = _zero_crossing_time(
                run_rows, index, velocity_key="cart_vel_real_m_s",
                incoming_sign=incoming_sign, search_s=search_s,
            )
            real_reversal_time = _number(run_rows[index], "time_s")
            sim_reversal_index = None
            for sim_index in range(1, len(run_rows)):
                sim_time = _number(run_rows[sim_index], "time_s")
                if abs(sim_time - real_reversal_time) > command_alignment_search_s + 1.0e-12:
                    continue
                previous_sim_pwm = int(run_rows[sim_index - 1].get("pwm_sim", run_rows[sim_index - 1]["pwm_real"]))
                current_sim_pwm = int(run_rows[sim_index].get("pwm_sim", run_rows[sim_index]["pwm_real"]))
                if previous_sim_pwm * current_sim_pwm < 0 and (current_sim_pwm > 0) == (new_pwm > 0):
                    sim_reversal_index = sim_index
                    break
            sim_crossing = None
            sim_reversal_time = None
            if sim_reversal_index is not None:
                sim_reversal_time = _number(run_rows[sim_reversal_index], "time_s")
                sim_crossing = _zero_crossing_time(
                    run_rows, sim_reversal_index, velocity_key="cart_vel_sim_m_s",
                    incoming_sign=incoming_sign, search_s=search_s,
                )
            error_s = None
            if real_crossing is not None and sim_crossing is not None and sim_reversal_time is not None:
                real_response_s = real_crossing - real_reversal_time
                sim_response_s = sim_crossing - sim_reversal_time
                error_s = sim_response_s - real_response_s
                errors_s.append(abs(error_s))
            else:
                unmatched += 1
            events.append({
                "run_id": run_id,
                "real_reversal_time_s": real_reversal_time,
                "sim_reversal_time_s": sim_reversal_time,
                "old_pwm": old_pwm,
                "new_pwm": new_pwm,
                "real_crossing_time_s": real_crossing,
                "sim_crossing_time_s": sim_crossing,
                "signed_error_ms": None if error_s is None else 1000.0 * error_s,
            })

    maximum = max(errors_s, default=math.inf)
    return {
        "definition": "cart_velocity_zero_crossing_response_latency_after_each_applied_pwm_reversal",
        "trace_resolution_ms": 2.0,
        "minimum_real_velocity_m_s": minimum_real_velocity_m_s,
        "search_window_ms": search_s * 1000.0,
        "command_alignment_search_ms": command_alignment_search_s * 1000.0,
        "gate_limit_ms": max_error_s * 1000.0,
        "eligible_events": len(events),
        "matched_events": len(errors_s),
        "unmatched_events": unmatched,
        "mean_abs_error_ms": None if not errors_s else 1000.0 * sum(errors_s) / len(errors_s),
        "max_abs_error_ms": None if not errors_s else 1000.0 * maximum,
        "events_within_limit": sum(error <= max_error_s for error in errors_s),
        "gate_pass": bool(events and unmatched == 0 and maximum <= max_error_s),
        "events": events,
    }


def near_zero_force_metrics(
    base_rows: Iterable[Mapping[str, object]],
    candidate_rows: Iterable[Mapping[str, object]],
    *,
    deadzone_regime_code: int = 1,
    maximum_real_velocity_m_s: float = 0.025,
) -> dict[str, object]:
    """Detect phantom force below static breakaway while the real cart is nearly still."""
    base_by_sample = {
        (int(row["run_id"]), int(row["target_index"])): row for row in base_rows
    }
    selected: list[tuple[Mapping[str, object], Mapping[str, object]]] = []
    for candidate in candidate_rows:
        pwm = int(candidate["pwm_real"])
        below_breakaway = -170 <= pwm <= 198
        if (
            int(candidate["regime_code"]) == deadzone_regime_code
            and below_breakaway
            and abs(_number(candidate, "cart_vel_real_m_s")) <= maximum_real_velocity_m_s
        ):
            key = (int(candidate["run_id"]), int(candidate["target_index"]))
            if key not in base_by_sample:
                raise ValueError(f"base replay lacks candidate sample {key}")
            selected.append((base_by_sample[key], candidate))
    if not selected:
        raise ValueError("no near-zero deadzone samples found")

    real = np.asarray([_number(candidate, "force_real_n") for _, candidate in selected])
    base = np.asarray([_number(row, "force_sim_n") for row, _ in selected])
    candidate = np.asarray([_number(row, "force_sim_n") for _, row in selected])
    real_abs_p90 = float(np.quantile(np.abs(real), 0.90))
    base_mae = float(np.mean(np.abs(base - real)))
    candidate_mae = float(np.mean(np.abs(candidate - real)))
    candidate_abs_p90 = float(np.quantile(np.abs(candidate), 0.90))
    return {
        "definition": "deadzone_regime_below_static_breakaway_and_nearly_stationary_real_cart",
        "samples": len(selected),
        "maximum_real_velocity_m_s": maximum_real_velocity_m_s,
        "real_abs_force_p90_n": real_abs_p90,
        "base_abs_force_p90_n": float(np.quantile(np.abs(base), 0.90)),
        "candidate_abs_force_p90_n": candidate_abs_p90,
        "base_force_mae_n": base_mae,
        "candidate_force_mae_n": candidate_mae,
        "candidate_does_not_exceed_real_p90": candidate_abs_p90 <= real_abs_p90,
        "candidate_does_not_regress_force_mae": candidate_mae <= base_mae,
        "gate_basis": (
            "candidate_p90_absolute_force_does_not_exceed_observed_real_p90_and_force_mae_does_not_regress"
        ),
        "gate_pass": bool(candidate_abs_p90 <= real_abs_p90 and candidate_mae <= base_mae),
    }


def evaluate_final_gates(
    base_rows: Iterable[Mapping[str, object]],
    candidate_rows: Iterable[Mapping[str, object]],
    *,
    reused_heldout: bool = False,
) -> dict[str, object]:
    """Apply the final gates to aligned 500 Hz base and candidate replay rows."""
    base_rows = list(base_rows)
    candidate_rows = list(candidate_rows)
    # The action history is reset at the beginning of each replayed run while
    # the real pre-history is unavailable. Match the replay summary contract by
    # excluding the first 100 physics ticks (200 ms) from fidelity gates.
    active_base = [row for row in base_rows if int(row["target_index"]) >= 100]
    active_candidate = [row for row in candidate_rows if int(row["target_index"]) >= 100]
    base_reversal = [row for row in active_base if int(row["regime_code"]) == 4]
    candidate_reversal = [row for row in active_candidate if int(row["regime_code"]) == 4]
    reversal = reversal_timing_metrics(candidate_reversal)
    near_zero = near_zero_force_metrics(active_base, active_candidate)
    pwm_alignment = pwm_alignment_metrics(base_rows, candidate_rows)
    fidelity = fidelity_metrics(active_base, active_candidate)
    saturation = saturation_metrics(active_candidate)
    provenance = evaluation_provenance(reused_heldout=reused_heldout)
    diagnostic_gate_pass = bool(
        reversal["gate_pass"]
        and near_zero["gate_pass"]
        and pwm_alignment["gate_pass"]
        and fidelity["gate_pass"]
        and saturation["gate_pass"]
    )
    return {
        "schema_version": 1,
        "evaluation_scope": f"nominal_0p348kg_{provenance['evaluation_scope']}_500hz",
        "heldout_used_for_training_or_selection": provenance[
            "heldout_used_for_training_or_filter_selection"
        ],
        "promotion_eligible": provenance["promotion_eligible"],
        "fidelity_warmup_excluded_steps": 100,
        "reversal_timing": reversal,
        "base_reversal_timing_diagnostic": reversal_timing_metrics(base_reversal),
        "near_zero_force": near_zero,
        "pwm_alignment": pwm_alignment,
        "fidelity": fidelity,
        "saturation": saturation,
        "diagnostic_gate_pass": diagnostic_gate_pass,
        "accepted_for_ppo": bool(diagnostic_gate_pass and provenance["promotion_eligible"]),
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-csv", type=Path, required=True)
    parser.add_argument("--candidate-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--diagnostic-reused-heldout",
        action="store_true",
        help="Report gates on an already opened held-out set without allowing promotion.",
    )
    args = parser.parse_args()
    report = evaluate_final_gates(
        _read_csv(args.base_csv),
        _read_csv(args.candidate_csv),
        reused_heldout=args.diagnostic_reused_heldout,
    )
    report["base_csv"] = str(args.base_csv.resolve())
    report["candidate_csv"] = str(args.candidate_csv.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["accepted_for_ppo"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
