#!/usr/bin/env python3
"""Shadow-replay a V3 policy on observations recorded by the real runner."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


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


def _summarize(rows: list[dict], policy_pwm: list[int]) -> dict[str, float | int]:
    absolute = [abs(value) for value in policy_pwm]
    nonzero_signs = [1 if value > 0 else -1 for value in policy_pwm if value != 0]
    flips = sum(before != after for before, after in zip(nonzero_signs, nonzero_signs[1:]))
    duration_s = max(float(rows[-1]["relative_s"]) - float(rows[0]["relative_s"]), 0.02) if rows else math.nan
    return {
        "count": len(rows),
        "abs_p50": _quantile(absolute, 0.50),
        "abs_p95": _quantile(absolute, 0.95),
        "abs_max": max(absolute) if absolute else math.nan,
        "saturation_abs_ge_900_fraction": sum(value >= 900 for value in absolute) / len(absolute) if absolute else math.nan,
        "sign_flips_per_s": flips / duration_s if rows else math.nan,
    }


def _load_frames(path: Path) -> list[dict]:
    frames: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("event") == "state_policy_frame" and int(row.get("enabled", 0)) == 1:
            frames.append(row)
    if not frames:
        raise ValueError(f"No enabled state_policy_frame rows in {path}")
    first_time = float(frames[0]["t_s"])
    for row in frames:
        row["relative_s"] = float(row["t_s"]) - first_time
    return frames


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-log", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import torch

    rows = _load_frames(args.real_log)
    observations = torch.tensor(
        [
            [
                float(row["cart_pos_m"]),
                float(row["pole_angle_rad"]),
                float(row["cart_vel_m_s"]),
                float(row["pole_vel_rad_s"]),
                float(row["pwm_applied"]) / 1023.0,
            ]
            for row in rows
        ],
        dtype=torch.float32,
    )
    policy = torch.jit.load(str(args.policy), map_location="cpu").eval()
    with torch.inference_mode():
        actions = policy(observations).reshape(-1).tolist()
    pwm = [int(round(max(-1.0, min(1.0, float(action))) * 910)) for action in actions]

    windows = {
        "all": (0.0, math.inf),
        "startup_0_5s": (0.0, 5.0),
        "settling_5_15s": (5.0, 15.0),
        "steady_after_15s": (15.0, math.inf),
        "touch_89_106s": (89.0, 106.0),
        "post_recovery_110s_plus": (110.0, math.inf),
    }
    report = {
        "schema": "cartpole_v3_real_observation_shadow_replay_v1",
        "real_log": str(args.real_log.resolve()),
        "policy": str(args.policy.resolve()),
        "observation_order": [
            "cart_pos_m",
            "pole_angle_rad",
            "cart_vel_m_s",
            "pole_vel_rad_s",
            "pwm_applied/1023",
        ],
        "windows": {},
    }
    for name, (start_s, end_s) in windows.items():
        indices = [index for index, row in enumerate(rows) if start_s <= float(row["relative_s"]) < end_s]
        report["windows"][name] = _summarize([rows[index] for index in indices], [pwm[index] for index in indices])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
