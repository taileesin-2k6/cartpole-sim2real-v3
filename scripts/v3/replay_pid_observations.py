#!/usr/bin/env python3
"""Replay a V3 TorchScript policy on calm real-PID observations."""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import json
import math
from pathlib import Path
import statistics
from typing import Iterable


@dataclass(frozen=True)
class ReplaySample:
    seq: int
    logical_pid_pwm: int
    observation: tuple[float, float, float, float, float]


def action_to_pwm(action: float, pwm_limit: int = 910) -> int:
    return int(round(max(-1.0, min(1.0, float(action))) * pwm_limit))


def _quantile(values: list[float], fraction: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(ordered[lower])
    alpha = position - lower
    return float((1.0 - alpha) * ordered[lower] + alpha * ordered[upper])


def summarize_pwm(values: Iterable[int], *, policy_hz: float = 50.0) -> dict[str, float | int]:
    pwm = [int(value) for value in values]
    absolute = [abs(value) for value in pwm]
    nonzero_signs = [1 if value > 0 else -1 for value in pwm if value != 0]
    flips = sum(before != after for before, after in zip(nonzero_signs, nonzero_signs[1:]))
    duration_s = len(pwm) / policy_hz if policy_hz > 0.0 else math.nan
    return {
        "count": len(pwm),
        "abs_p50": _quantile(absolute, 0.50),
        "abs_p95": _quantile(absolute, 0.95),
        "abs_max": float(max(absolute)) if absolute else math.nan,
        "saturation_abs_ge_900_fraction": sum(value >= 900 for value in absolute) / len(pwm) if pwm else math.nan,
        "sign_flips": flips,
        "sign_flips_per_s": flips / duration_s if pwm and duration_s > 0.0 else math.nan,
    }


def build_replay_samples(
    rows: Iterable[dict],
    *,
    stride: int = 10,
    pole_angle_limit_rad: float = math.radians(5.0),
) -> list[ReplaySample]:
    """Keep contiguous calm enabled segments and sample each at policy cadence."""
    if stride <= 0:
        raise ValueError("stride must be positive")
    segments: list[list[dict]] = []
    current: list[dict] = []
    previous_seq: int | None = None
    for row in rows:
        seq = int(row["seq"])
        eligible = int(row["enable"]) == 1 and abs(float(row["pole_angle_rad"])) <= pole_angle_limit_rad
        contiguous = previous_seq is not None and seq == previous_seq + 1
        if not eligible or (current and not contiguous):
            if current:
                segments.append(current)
                current = []
        if eligible:
            current.append(row)
        previous_seq = seq
    if current:
        segments.append(current)

    samples: list[ReplaySample] = []
    for segment in segments:
        previous_logical_pwm = 0
        for row in segment[::stride]:
            logical_pwm = -int(round(float(row["pid_pwm_applied"])))
            observation = (
                float(row["cart_pos_m"]),
                float(row["pole_angle_rad"]),
                float(row["cart_vel_m_s"]),
                float(row["pole_vel_rad_s"]),
                previous_logical_pwm / 1023.0,
            )
            samples.append(ReplaySample(int(row["seq"]), logical_pwm, observation))
            previous_logical_pwm = logical_pwm
    return samples


def load_pid_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        parsed = entry.get("parsed", {})
        required = {
            "seq", "enable", "cart_pos_m", "pole_angle_rad", "cart_vel_m_s",
            "pole_vel_rad_s", "pid_pwm_applied",
        }
        if required.issubset(parsed):
            rows.append(parsed)
    return rows


def _state_support(samples: list[ReplaySample]) -> dict[str, dict[str, float]]:
    labels = ("cart_pos_m", "pole_angle_rad", "cart_vel_m_s", "pole_vel_rad_s")
    result: dict[str, dict[str, float]] = {}
    for index, label in enumerate(labels):
        absolute = [abs(sample.observation[index]) for sample in samples]
        result[label] = {
            "abs_p95": _quantile(absolute, 0.95),
            "abs_max": max(absolute) if absolute else math.nan,
        }
    return result


def _correlation(left: list[int], right: list[int]) -> float:
    if len(left) < 2 or len(left) != len(right):
        return math.nan
    left_mean = statistics.mean(left)
    right_mean = statistics.mean(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    left_energy = sum((a - left_mean) ** 2 for a in left)
    right_energy = sum((b - right_mean) ** 2 for b in right)
    denominator = math.sqrt(left_energy * right_energy)
    return numerator / denominator if denominator > 0.0 else math.nan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid-log", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True, help="Exported policy.ts")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=10)
    args = parser.parse_args()

    import torch

    samples = build_replay_samples(load_pid_rows(args.pid_log), stride=args.stride)
    if not samples:
        raise SystemExit("No contiguous enabled PID observations inside the 5-degree gate")
    observations = torch.tensor([sample.observation for sample in samples], dtype=torch.float32)
    policy = torch.jit.load(str(args.policy), map_location="cpu").eval()
    with torch.inference_mode():
        actions = policy(observations).reshape(-1).tolist()
    policy_pwm = [action_to_pwm(action) for action in actions]
    pid_pwm = [sample.logical_pid_pwm for sample in samples]
    report = {
        "schema": "cartpole_v3_pid_observation_replay_v1",
        "pid_log": str(args.pid_log.resolve()),
        "policy": str(args.policy.resolve()),
        "selection": {
            "enabled": True,
            "pole_angle_abs_max_deg": 5.0,
            "input_rate_hz": 500,
            "stride": args.stride,
            "policy_rate_hz": 50.0,
            "sample_count": len(samples),
            "pid_sign_conversion": "logical_pid_pwm = -pid_pwm_applied",
            "fifth_observation": "previous downsampled logical_pid_pwm / 1023",
        },
        "pid_reference": summarize_pwm(pid_pwm),
        "policy_on_pid_observations": summarize_pwm(policy_pwm),
        "signed_correlation": _correlation(pid_pwm, policy_pwm),
        "state_support": _state_support(samples),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
