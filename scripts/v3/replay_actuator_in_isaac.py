#!/usr/bin/env python3
"""Replay untouched V3 policy50 logs through the real Isaac cartpole runtime."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
ISAACLAB_ROOT = Path(os.environ.get("ISAACLAB_ROOT", str(Path.home() / "IsaacLab")))


def _prepare_paths() -> None:
    for path in (
        ROOT,
        ROOT / "source",
        ISAACLAB_ROOT / "source",
        ISAACLAB_ROOT / "source" / "isaaclab",
        ISAACLAB_ROOT / "source" / "isaaclab_tasks",
        ISAACLAB_ROOT / "source" / "isaaclab_assets",
        ISAACLAB_ROOT / "source" / "isaaclab_rl",
    ):
        if path.exists():
            value = str(path)
            sys.path = [entry for entry in sys.path if entry != value]
            sys.path.insert(0, value)


_prepare_paths()
from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--kinematic-dataset",
    type=Path,
    default=ROOT / "artifacts/v3_actuator_kinematics_20260713/kinematic_dataset.npz",
)
parser.add_argument("--artifact-dir", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--mode", choices=("base_only", "base_plus_network"), required=True)
parser.add_argument(
    "--replay-input-contract",
    choices=("applied_pwm_500hz", "policy_command_50hz"),
    default="applied_pwm_500hz",
    help=(
        "Use exact recorded pwm_applied for actuator promotion, or reconstruct "
        "50 Hz policy commands for a separate end-to-end runtime diagnostic."
    ),
)
parser.add_argument(
    "--diagnostic-reused-heldout",
    action="store_true",
    help="Mark a previously opened held-out set as diagnostic and ineligible for promotion.",
)
parser.add_argument("--moving-mass-kg", type=float, default=0.348)
parser.add_argument(
    "--mass-sensitivity-only",
    action="store_true",
    help="Evaluate the frozen nominal artifact at an approved moving-mass endpoint; never promotes it.",
)
parser.add_argument("--pole-mass-kg", type=float, default=0.153)
parser.add_argument("--pole-com-length-m", type=float, default=0.170)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app


import gymnasium as gym
from scipy.signal import savgol_filter
import torch

import cartpole_sim2real_v3  # noqa: E402,F401
from cartpole_sim2real_v3.cartpole_env_cfg import CartpoleSim2RealV3EnvCfg  # noqa: E402
from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg  # noqa: E402
import isaaclab.envs.mdp as mdp  # noqa: E402
from scripts.v3.actuator_heldout_replay import (  # noqa: E402
    circular_error,
    error_metrics,
    force_filter_contract,
    policy_commands_from_applied,
)
from scripts.v3.actuator_replay_contract import (  # noqa: E402
    APPROVED_BELT_EQUIVALENT_MASS_KG,
    evaluation_provenance,
    physics_tick_indices,
    validate_mass_contract,
)
from scripts.v3.prepare_actuator_force_dataset import (  # noqa: E402
    effective_force_label,
    unwrap_pole_counts,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _force_label(
    run: dict[str, np.ndarray], moving_mass_kg: float, *, window: int, order: int
) -> np.ndarray:
    dt = 0.002
    cart = run["cart_pos_m"].astype(np.float64)
    pole = unwrap_pole_counts(run["pole_count"])
    cart_acc = savgol_filter(cart, window, order, deriv=2, delta=dt, mode="interp")
    pole_vel = savgol_filter(pole, window, order, deriv=1, delta=dt, mode="interp")
    pole_acc = savgol_filter(pole, window, order, deriv=2, delta=dt, mode="interp")
    pole_smooth = savgol_filter(pole, window, order, mode="interp")
    return effective_force_label(
        cart_acc,
        pole_smooth,
        pole_vel,
        pole_acc,
        moving_mass_kg=moving_mass_kg,
        pole_mass_kg=args.pole_mass_kg,
        pole_com_length_m=args.pole_com_length_m,
    )


def _heldout_runs(dataset: np.lib.npyio.NpzFile) -> dict[int, dict[str, np.ndarray]]:
    required = (
        "run_id", "pwm_applied", "cart_pos_m", "cart_vel_logged_m_s",
        "pole_count", "pole_angle_logged_rad", "pole_vel_logged_rad_s", "regime",
    )
    missing = [f"heldout_{name}" for name in required if f"heldout_{name}" not in dataset.files]
    if missing:
        raise ValueError(f"kinematic artifact lacks held-out fields: {missing}")
    result: dict[int, dict[str, np.ndarray]] = {}
    for run_id in np.unique(dataset["heldout_run_id"]):
        mask = dataset["heldout_run_id"] == run_id
        result[int(run_id)] = {name: np.asarray(dataset[f"heldout_{name}"][mask]) for name in required}
    return result


def _make_cfg(*, network_enabled: bool) -> CartpoleSim2RealV3EnvCfg:
    cfg = CartpoleSim2RealV3EnvCfg()
    cfg.scene.num_envs = 1
    cfg.episode_length_s = 10.0
    cfg.terminations.cart_out_of_bounds = None
    cfg.terminations.pole_out_of_bounds = None
    cfg.events.randomize_moving_mass = None
    cart_mass = args.moving_mass_kg - args.pole_mass_kg
    if cart_mass <= 0.0:
        raise ValueError("moving mass must exceed pole mass")
    setattr(
        cfg.events,
        "heldout_nominal_cart_mass",
        EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=["cart"]),
                "mass_distribution_params": (cart_mass, cart_mass),
                "operation": "abs",
                "distribution": "uniform",
                "recompute_inertia": True,
            },
        ),
    )
    artifact = args.artifact_dir.resolve()
    cfg.actions.cart_pwm.artifact_manifest_file = str(artifact / "artifact_manifest.json")
    cfg.actions.cart_pwm.base_model_file = str(artifact / "base_model.json")
    cfg.actions.cart_pwm.allow_unaccepted_artifact = True
    cfg.actions.cart_pwm.moving_mass_condition_kg = args.moving_mass_kg
    if network_enabled:
        cfg.actions.cart_pwm.residual_network_file = str(artifact / "actuator_network.pt")
        cfg.actions.cart_pwm.residual_scaler_file = str(artifact / "actuator_scaler.pt")
    else:
        # V3 may have a default selected candidate configured. Base-only
        # replay must explicitly remove it to preserve the comparison contract.
        cfg.actions.cart_pwm.residual_network_file = ""
        cfg.actions.cart_pwm.residual_scaler_file = ""
    return cfg


def _replay_mode(
    mode: str,
    runs: dict[int, dict[str, np.ndarray]],
    *,
    network_enabled: bool,
    filter_window: int,
    filter_order: int,
    replay_input_contract: str,
    artifact_manifest: dict[str, object],
) -> list[dict[str, float | int | str]]:
    env = gym.make("Isaac-Cartpole-Sim2Real-v3", cfg=_make_cfg(network_enabled=network_enabled), render_mode=None)
    rows: list[dict[str, float | int | str]] = []
    try:
        base = env.unwrapped
        robot = base.scene["robot"]
        cart_ids, _ = robot.find_joints(["slider_to_cart"])
        pole_ids, _ = robot.find_joints(["cart_to_pole"])
        cart_id, pole_id = cart_ids[0], pole_ids[0]
        term = base.action_manager.get_term("cart_pwm")
        for run_id, run in runs.items():
            env.reset()
            joint_pos = robot.data.default_joint_pos.clone()
            joint_vel = robot.data.default_joint_vel.clone()
            joint_pos[:, cart_id] = float(run["cart_pos_m"][0])
            joint_pos[:, pole_id] = -float(run["pole_angle_logged_rad"][0])
            joint_vel[:, cart_id] = float(run["cart_vel_logged_m_s"][0])
            joint_vel[:, pole_id] = -float(run["pole_vel_logged_rad_s"][0])
            robot.write_joint_state_to_sim(joint_pos, joint_vel)
            term.reset()
            term.ensure_encoder_initialized()

            force_real = _force_label(
                run,
                args.moving_mass_kg,
                window=filter_window,
                order=filter_order,
            )

            def record_tick(target_index: int, pwm_command: int) -> None:
                component_limit = float(artifact_manifest.get("residual_limit_n", 3.25))
                rows.append({
                    "mode": mode,
                    "replay_input_contract": replay_input_contract,
                    "run_id": run_id,
                    "regime_code": int(run["regime"][target_index]),
                    "target_index": target_index,
                    "time_s": target_index * 0.002,
                    "pwm_command": pwm_command,
                    "pwm_real": int(run["pwm_applied"][target_index]),
                    "pwm_sim": int(round(float(term.pwm_applied.item()))),
                    "cart_pos_real_m": float(run["cart_pos_m"][target_index]),
                    "cart_pos_sim_m": float(term.encoder_cart_pos.item()),
                    "cart_vel_real_m_s": float(run["cart_vel_logged_m_s"][target_index]),
                    "cart_vel_sim_m_s": float(term.encoder_cart_vel.item()),
                    "pole_angle_real_rad": float(run["pole_angle_logged_rad"][target_index]),
                    "pole_angle_sim_rad": float(term.encoder_pole_angle.item()),
                    "pole_vel_real_rad_s": float(run["pole_vel_logged_rad_s"][target_index]),
                    "pole_vel_sim_rad_s": float(term.encoder_pole_vel.item()),
                    "force_real_n": float(force_real[target_index]),
                    "force_sim_n": float(term.applied_force.item()),
                    "network_component_n": float(term.network_component.item()),
                    "force_preclamp_n": float(term.force_preclamp.item()),
                    "network_component_limit_n": component_limit,
                    "force_limit_n": float(term.cfg.force_limit_right_n),
                })
                base.scene.write_data_to_sim()
                base.sim.step(render=False)
                base.scene.update(dt=base.physics_dt)

            if replay_input_contract == "applied_pwm_500hz":
                for target_index, pwm_value in enumerate(run["pwm_applied"]):
                    pwm_applied = int(pwm_value)
                    term.apply_replayed_pwm(torch.tensor(
                        [[pwm_applied]], device=base.device, dtype=torch.float32
                    ))
                    record_tick(target_index, pwm_applied)
            else:
                commands = policy_commands_from_applied(
                    run["pwm_applied"], decimation=base.cfg.decimation, delay_steps=term._delay_steps
                )
                max_steps = min(len(commands), len(run["pwm_applied"]) // base.cfg.decimation)
                tick_indices = physics_tick_indices(
                    num_policy_steps=max_steps,
                    decimation=base.cfg.decimation,
                )
                for policy_step in range(max_steps):
                    pwm_command = int(commands[policy_step])
                    action = torch.tensor([[pwm_command / 910.0]], device=base.device, dtype=torch.float32)
                    # Deployment lifecycle: process once at 50 Hz, apply at 500 Hz.
                    base.action_manager.process_action(action)
                    for substep in range(base.cfg.decimation):
                        target_index = tick_indices[policy_step * base.cfg.decimation + substep]
                        base.action_manager.apply_action()
                        record_tick(target_index, pwm_command)
    finally:
        env.close()
    return rows


def _summarize(
    rows: list[dict[str, float | int | str]],
    artifact_manifest: dict[str, object],
    *,
    network_enabled: bool,
    regime_codes: dict[str, int],
) -> dict[str, object]:
    active = [row for row in rows if int(row["target_index"]) >= 100]
    first_half_second = [row for row in rows if 100 <= int(row["target_index"]) < 350]

    def errors(subset: list[dict[str, float | int | str]], sim: str, real: str, *, circular: bool = False):
        if circular:
            return np.asarray([circular_error(float(row[sim]), float(row[real])) for row in subset])
        return np.asarray([float(row[sim]) - float(row[real]) for row in subset])

    force_sections: dict[str, object] = {}
    for name, predicate in {
        "all": lambda row: True,
        "right": lambda row: int(row["pwm_real"]) > 0,
        "left": lambda row: int(row["pwm_real"]) < 0,
        "zero": lambda row: int(row["pwm_real"]) == 0,
    }.items():
        subset = [row for row in active if predicate(row)]
        force_sections[name] = {"samples": len(subset), **error_metrics(errors(subset, "force_sim_n", "force_real_n"))}
    velocity_span = max(float(row["cart_vel_real_m_s"]) for row in active) - min(
        float(row["cart_vel_real_m_s"]) for row in active
    )
    output_mode = str(artifact_manifest.get("network_output_mode", "residual_correction"))
    component_limit = (
        float(artifact_manifest["residual_limit_n"])
        if output_mode == "residual_correction" else 3.25
    )
    component_saturation = np.asarray([
        abs(float(row["network_component_n"])) >= 0.98 * component_limit for row in active
    ])
    final_clamp = np.asarray([abs(float(row["force_preclamp_n"])) >= 3.25 for row in active])

    by_regime: dict[str, object] = {}
    for regime_name, regime_code in sorted(regime_codes.items()):
        subset = [row for row in active if int(row["regime_code"]) == regime_code]
        if not subset:
            continue
        force_error = errors(subset, "force_sim_n", "force_real_n")
        by_regime[regime_name] = {
            "samples": len(subset),
            "pwm_match_fraction": float(np.mean([
                int(row["pwm_sim"]) == int(row["pwm_real"]) for row in subset
            ])),
            "force_error_n": error_metrics(force_error),
            "cart_position_m": error_metrics(errors(subset, "cart_pos_sim_m", "cart_pos_real_m")),
            "cart_velocity_m_s": error_metrics(errors(subset, "cart_vel_sim_m_s", "cart_vel_real_m_s")),
            "pole_angle_rad": error_metrics(errors(
                subset, "pole_angle_sim_rad", "pole_angle_real_rad", circular=True
            )),
            "pole_velocity_rad_s": error_metrics(errors(
                subset, "pole_vel_sim_rad_s", "pole_vel_real_rad_s"
            )),
        }
    return {
        "samples": len(rows),
        "active_samples": len(active),
        "pwm_match_fraction": float(np.mean([
            int(row["pwm_sim"]) == int(row["pwm_real"]) for row in rows
        ])),
        "force_error_n": force_sections,
        "runtime_saturation": {
            "network_enabled": network_enabled,
            "network_output_mode": output_mode if network_enabled else "base_only",
            "component_limit_n": component_limit if network_enabled else None,
            "component_saturation_fraction": float(np.mean(component_saturation)) if network_enabled else 0.0,
            "final_force_clamp_fraction": float(np.mean(final_clamp)),
        },
        "by_regime": by_regime,
        "trajectory_active": {
            "cart_position_m": error_metrics(errors(active, "cart_pos_sim_m", "cart_pos_real_m")),
            "cart_velocity_m_s": error_metrics(errors(active, "cart_vel_sim_m_s", "cart_vel_real_m_s")),
            "pole_angle_rad": error_metrics(errors(active, "pole_angle_sim_rad", "pole_angle_real_rad", circular=True)),
            "pole_velocity_rad_s": error_metrics(errors(active, "pole_vel_sim_rad_s", "pole_vel_real_rad_s")),
            "real_cart_velocity_span_m_s": velocity_span,
        },
        "trajectory_first_0p5s_after_motion_start": {
            "cart_position_m": error_metrics(errors(first_half_second, "cart_pos_sim_m", "cart_pos_real_m")),
            "cart_velocity_m_s": error_metrics(errors(first_half_second, "cart_vel_sim_m_s", "cart_vel_real_m_s")),
            "pole_angle_rad": error_metrics(errors(first_half_second, "pole_angle_sim_rad", "pole_angle_real_rad", circular=True)),
            "pole_velocity_rad_s": error_metrics(errors(first_half_second, "pole_vel_sim_rad_s", "pole_vel_real_rad_s")),
        },
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact_manifest = json.loads((args.artifact_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
    filter_window, filter_order = force_filter_contract(artifact_manifest)
    artifact_mass_kg = float(artifact_manifest["moving_mass_kg"])
    if artifact_manifest.get("mass_conditioned", False):
        support = artifact_manifest["moving_mass_feature"]
        if not float(support["min_kg"]) <= args.moving_mass_kg <= float(support["max_kg"]):
            raise ValueError("replay moving mass is outside conditioned actuator support")
        mass_evaluation_mode = "mass_conditioned_support"
    else:
        mass_evaluation_mode = validate_mass_contract(
            artifact_mass_kg,
            args.moving_mass_kg,
            sensitivity_only=args.mass_sensitivity_only,
        )
    data = np.load(args.kinematic_dataset)
    runs = _heldout_runs(data)
    kinematic_manifest = json.loads(
        (args.kinematic_dataset.parent / "artifact_manifest.json").read_text(encoding="utf-8")
    )
    regime_codes = {str(name): int(code) for name, code in kinematic_manifest["regime_codes"].items()}
    network_enabled = args.mode == "base_plus_network"
    provenance = evaluation_provenance(reused_heldout=args.diagnostic_reused_heldout)
    rows = _replay_mode(
        args.mode,
        runs,
        network_enabled=network_enabled,
        filter_window=filter_window,
        filter_order=filter_order,
        replay_input_contract=args.replay_input_contract,
        artifact_manifest=artifact_manifest,
    )
    pwm_match_fraction = float(np.mean([
        int(row["pwm_sim"]) == int(row["pwm_real"]) for row in rows
    ]))
    if args.replay_input_contract == "applied_pwm_500hz" and pwm_match_fraction != 1.0:
        raise RuntimeError(
            "actuator-only applied-PWM replay must match the real 500 Hz trace exactly; "
            f"got {pwm_match_fraction:.9f}"
        )
    _write_csv(args.output_dir / "replay_samples.csv", rows)
    summary = {
        "schema_version": 1,
        "executes_true_isaac_cartpole": True,
        "task": "Isaac-Cartpole-Sim2Real-v3",
        "evaluation_scope": provenance["evaluation_scope"],
        "heldout_used_for_training_or_filter_selection": provenance[
            "heldout_used_for_training_or_filter_selection"
        ],
        "promotion_eligible": provenance["promotion_eligible"] and not args.mass_sensitivity_only,
        "mass_evaluation_mode": mass_evaluation_mode,
        "artifact_training_mass_kg": artifact_mass_kg,
        "moving_mass_kg": args.moving_mass_kg,
        "effective_cart_body_mass_kg": args.moving_mass_kg - args.pole_mass_kg,
        "cart_component_mass_kg": (
            args.moving_mass_kg - args.pole_mass_kg - APPROVED_BELT_EQUIVALENT_MASS_KG
        ),
        "belt_equivalent_mass_kg": APPROVED_BELT_EQUIVALENT_MASS_KG,
        "cart_mass_kg": args.moving_mass_kg - args.pole_mass_kg,
        "pole_mass_kg": args.pole_mass_kg,
        "physics_dt_s": 0.002,
        "trace_dt_s": 0.002,
        "trace_rate_hz": 500,
        "policy_dt_s": 0.020,
        "command_delay_steps": 2,
        "replay_input_contract": args.replay_input_contract,
        "force_filter_window": filter_window,
        "force_filter_order": filter_order,
        "kinematic_dataset": str(args.kinematic_dataset.resolve()),
        "kinematic_dataset_sha256": _sha256(args.kinematic_dataset),
        "artifact_dir": str(args.artifact_dir.resolve()),
        "artifact_hashes": {
            name: _sha256(args.artifact_dir / name)
            for name in ("artifact_manifest.json", "base_model.json", "actuator_network.pt", "actuator_scaler.pt")
        },
        "run_ids": sorted(runs),
        "mode": args.mode,
        "metrics": _summarize(
            rows,
            artifact_manifest,
            network_enabled=network_enabled,
            regime_codes=regime_codes,
        ),
        "accepted_for_ppo": False,
        "api_references": [
            "isaaclab_api_md/06-isaaclab.envs.md",
            "isaaclab_api_md/03-isaaclab.assets.md",
            "isaaclab_api_md/14-isaaclab.envs.mdp.md",
        ],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()
