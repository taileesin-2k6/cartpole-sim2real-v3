#!/usr/bin/env python3
"""Replay a real command schedule through the registered V3 PwmActionTerm."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source"))

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("campaign_dir", type=Path)
parser.add_argument("--output", type=Path)
parser.add_argument("--command-delay-s", type=float, default=0.002)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import gymnasium as gym
import torch

import cartpole_sim2real_v3  # noqa: F401,E402
from cartpole_sim2real_v3.cartpole_env_cfg import CartpoleSim2RealV3EnvCfg  # noqa: E402


def main() -> int:
    with (args.campaign_dir / "host_events.csv").open(encoding="utf-8", newline="") as source:
        host_rows = list(csv.DictReader(source))
    with (args.campaign_dir / "delay_samples.csv").open(encoding="utf-8", newline="") as source:
        delay_by_sequence = {
            int(row["sequence_id"]): float(row["delay_command_total_ms"])
            for row in csv.DictReader(source) if row["valid"] == "True"
        }
    if not host_rows:
        raise ValueError("host_events.csv contains no commands")

    cfg = CartpoleSim2RealV3EnvCfg()
    cfg.scene.num_envs = 1
    cfg.actions.cart_pwm.command_delay_s = args.command_delay_s
    env = gym.make("Isaac-Cartpole-Sim2Real-v3", cfg=cfg, render_mode=None)
    replay_rows: list[dict[str, object]] = []
    try:
        env.reset()
        base = env.unwrapped
        term = base.action_manager.get_term("cart_pwm")
        term.reset()
        dt_s = float(term.cfg.physics_dt_s)
        first_send_ns = int(host_rows[0]["host_send_ns"])
        schedule: dict[int, list[dict[str, str]]] = {}
        for row in host_rows:
            relative_s = (int(row["host_send_ns"]) - first_send_ns) * 1.0e-9
            command_step = int(round(relative_s / dt_s))
            schedule.setdefault(command_step, []).append(row)

        pending: list[dict[str, object]] = []
        previous_applied = float(term.pwm_applied.item())
        final_step = max(schedule) + 4
        for physics_step in range(final_step + 1):
            for row in schedule.get(physics_step, []):
                requested_pwm = int(row["requested_pwm"])
                previous_requested = int(pending[-1]["requested_pwm"]) if pending else int(round(previous_applied))
                action = requested_pwm / (term.cfg.pwm_right if requested_pwm >= 0 else term.cfg.pwm_left)
                term.process_actions(torch.tensor([[action]], device=base.device))
                event = {
                    "sequence_id": int(row["sequence_id"]),
                    "requested_pwm": requested_pwm,
                    "command_step": physics_step,
                    "previous_requested_pwm": previous_requested,
                    "value_transition": requested_pwm != previous_requested,
                    "applied_step": None,
                }
                pending.append(event)

            term.apply_actions()
            applied = float(term.pwm_applied.item())
            if applied != previous_applied:
                for event in pending:
                    if (event["value_transition"] and event["applied_step"] is None
                            and int(event["requested_pwm"]) == int(round(applied))):
                        event["applied_step"] = physics_step
                        break
            previous_applied = applied

        errors: list[float] = []
        for event in pending:
            sequence_id = int(event["sequence_id"])
            if not event["value_transition"]:
                status = "same_value_command_not_observable_as_pwm_transition"
                sim_delay_ms = None
                error_ms = None
            elif event["applied_step"] is None:
                status = "missing_applied_transition"
                sim_delay_ms = None
                error_ms = None
            else:
                status = "ok"
                sim_delay_ms = (int(event["applied_step"]) - int(event["command_step"])) * dt_s * 1000.0
                error_ms = sim_delay_ms - delay_by_sequence[sequence_id]
                errors.append(abs(error_ms))
            replay_rows.append({**event, "sim_delay_ms": sim_delay_ms,
                                "real_delay_ms": delay_by_sequence.get(sequence_id),
                                "signed_timing_error_ms": error_ms, "status": status})

        ordered = sorted(errors)
        p90_index = max(0, math.ceil(0.90 * len(ordered)) - 1)
        summary = {
            "executes_isaac_sim": True,
            "task": "Isaac-Cartpole-Sim2Real-v3",
            "physics_dt_s": dt_s,
            "configured_delay_s": float(term.cfg.command_delay_s),
            "total_commands": len(pending),
            "observable_value_transitions": len(errors),
            "same_value_commands": sum(not bool(event["value_transition"]) for event in pending),
            "missing_applied_transitions": sum(event["status"] == "missing_applied_transition" for event in replay_rows),
            "median_absolute_timing_error_ms": float(torch.tensor(errors).median().item()) if errors else None,
            "p90_absolute_timing_error_ms": ordered[p90_index] if errors else None,
            "max_absolute_timing_error_ms": max(errors) if errors else None,
            "fraction_within_one_physics_tick": (
                sum(error <= dt_s * 1000.0 for error in errors) / len(errors) if errors else None
            ),
        }
        output = args.output or args.campaign_dir / "isaac_action_term_timing_replay.json"
        output.write_text(json.dumps({"summary": summary, "transitions": replay_rows}, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0 if errors and not summary["missing_applied_transitions"] else 2
    finally:
        env.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()
