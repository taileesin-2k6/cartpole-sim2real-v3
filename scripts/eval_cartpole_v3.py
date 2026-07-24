"""Evaluate a V3 checkpoint on nominal, broad-DR, or hard-combo distributions."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ISAACLAB_ROOT = Path(os.environ.get("ISAACLAB_ROOT", str(Path.home() / "IsaacLab")))


def _prepend(path: Path) -> None:
    value = str(path)
    sys.path = [item for item in sys.path if item != value]
    sys.path.insert(0, value)


for _path in (
    ROOT,
    ROOT / "source" / "isaaclab_tasks",
    ROOT / "source" / "isaaclab_assets",
    ROOT / "source",
    ISAACLAB_ROOT / "source" / "isaaclab",
    ISAACLAB_ROOT / "source" / "isaaclab_tasks",
    ISAACLAB_ROOT / "source" / "isaaclab_assets",
    ISAACLAB_ROOT / "source" / "isaaclab_rl",
    ISAACLAB_ROOT / "source",
    ISAACLAB_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl",
):
    if _path.exists():
        _prepend(_path)

from isaaclab.app import AppLauncher  # noqa: E402


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--metrics-out", type=Path, required=True)
parser.add_argument("--task", default="Isaac-Cartpole-Sim2Real-v3")
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
parser.add_argument("--mode", choices=("nominal", "broad", "hard_combo", "recovery"), required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--num-envs", type=int, default=30000)
parser.add_argument("--max-steps", type=int, default=750)
parser.add_argument("--episode-length-s", type=float, default=15.0)
parser.add_argument("--job-output-dir", type=Path, default=None)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

os.environ["CARTPOLE_SIM2REAL_EPISODE_LENGTH_S"] = str(args_cli.episode_length_s)
os.environ["CARTPOLE_V3_ENABLE_COMBINED_DR"] = "1" if args_cli.mode != "nominal" else "0"
os.environ["CARTPOLE_V3_REAL_RECOVERY_TUNE"] = "1" if args_cli.mode == "recovery" else "0"
sys.argv = [sys.argv[0], *hydra_args]

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

from isaaclab.envs import (  # noqa: E402
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import cartpole_sim2real_v3  # noqa: E402,F401


RANGES = {
    "moving_mass_total_kg": (0.325, 0.360),
    "pole_mass_kg": (0.146, 0.160),
    "pole_length_tip_m": (0.365, 0.383),
    "pole_com_length_m": (0.160, 0.170),
    "pole_com_x_m": (-0.001, 0.001),
    "pole_com_y_m": (-0.002, 0.002),
    "pole_inertia_scale": (0.9, 1.1),
    "pole_izz_com_kg_m2": (2.0e-6, 6.0e-6),
    "pole_joint_damping": (2.1285e-6, 2.2715e-6),
    "pole_joint_friction": (4.75e-7, 5.25e-7),
    "pole_joint_armature": (0.001845, 0.002755),
}


def _parity(rows: torch.Tensor, mask: int) -> torch.Tensor:
    result = torch.zeros_like(rows, dtype=torch.long)
    for bit in range(5):
        if mask & (1 << bit):
            result += ((rows & (1 << bit)) != 0).long()
    return result.remainder(2)


def _hard_override(num_envs: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Make a 32-row pairwise endpoint covering design and repeat it evenly."""
    rows = torch.arange(num_envs, device=device, dtype=torch.long).remainder(32)
    names = tuple(RANGES)
    override: dict[str, torch.Tensor] = {"hard_corner_group": rows.clone()}
    for index, name in enumerate(names):
        low, high = RANGES[name]
        bit = _parity(rows, index + 1).to(torch.float32)
        override[name] = low + bit * (high - low)
    delay_bit = _parity(rows, len(names) + 1)
    override["command_delay_steps"] = 1 + delay_bit
    return override


def _hard_reset(base_env, env, num_envs: int, seed: int, device: torch.device):
    robot = base_env.scene["robot"]
    pole_id = robot.joint_names.index("cart_to_pole")
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    magnitudes_angle = torch.empty(num_envs, device=device).uniform_(
        math.radians(5.0), math.radians(6.0), generator=generator
    )
    magnitudes_velocity = torch.empty(num_envs, device=device).uniform_(0.22, 0.25, generator=generator)
    # Keep reset-sign quadrants independent of the 32-row endpoint group. Each
    # endpoint row is therefore exercised under all four hard-reset sign pairs.
    quadrant = (torch.arange(num_envs, device=device, dtype=torch.long) // 32).remainder(4)
    angle_sign = torch.where((quadrant == 0) | (quadrant == 1), 1.0, -1.0)
    velocity_sign = torch.where((quadrant == 0) | (quadrant == 2), 1.0, -1.0)
    joint_pos = robot.data.joint_pos.clone()
    joint_vel = robot.data.joint_vel.clone()
    joint_pos[:, pole_id] = angle_sign * magnitudes_angle
    joint_vel[:, pole_id] = velocity_sign * magnitudes_velocity
    env_ids = torch.arange(num_envs, device=device, dtype=torch.long)
    robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
    base_env.scene.write_data_to_sim()
    base_env.sim.forward()
    base_env.scene.update(dt=base_env.physics_dt)
    base_env.action_manager.get_term("cart_pwm").reset(env_ids)
    return quadrant, joint_pos[:, pole_id].clone(), joint_vel[:, pole_id].clone(), env.get_observations()


def _summary(values: torch.Tensor) -> dict[str, float]:
    values = values.detach().float().cpu()
    return {
        "mean": float(values.mean()),
        "median": float(torch.quantile(values, 0.50)),
        "p10": float(torch.quantile(values, 0.10)),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
    }


def _hist_quantile(hist: torch.Tensor, quantile: float) -> int:
    target = max(1, int(math.ceil(float(hist.sum()) * quantile)))
    index = torch.searchsorted(
        torch.cumsum(hist, dim=0), torch.tensor(target, device=hist.device)
    ).item()
    return int(index - 910)


def _group_summary(mask: torch.Tensor, durations: torch.Tensor, success: torch.Tensor) -> dict[str, float]:
    selected = mask & torch.isfinite(durations)
    if not bool(selected.any()):
        return {"count": 0, "success_rate": 0.0, "mean_duration_steps": 0.0}
    return {
        "count": int(selected.sum()),
        "success_rate": float(success[selected].float().mean()),
        "mean_duration_steps": float(durations[selected].mean()),
    }


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    started = time.time()
    output_dir = (args_cli.job_output_dir or args_cli.metrics_out.parent).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    num_envs = int(args_cli.num_envs)
    device = torch.device(args_cli.device or "cuda:0")
    agent_cfg.seed = args_cli.seed
    env_cfg.seed = args_cli.seed
    env_cfg.scene.num_envs = num_envs
    env_cfg.episode_length_s = args_cli.episode_length_s
    env_cfg.log_dir = str(output_dir)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    base_env = env.unwrapped
    if args_cli.mode == "hard_combo":
        base_env._v3_combined_dr_override = _hard_override(num_envs, base_env.device)

    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(str(args_cli.checkpoint.resolve()))
    policy = runner.get_inference_policy(device=base_env.device)

    obs = env.reset()[0]
    quadrant = torch.full((num_envs,), -1, device=base_env.device, dtype=torch.long)
    initial_angle = torch.zeros(num_envs, device=base_env.device)
    initial_velocity = torch.zeros(num_envs, device=base_env.device)
    if args_cli.mode == "hard_combo":
        quadrant, initial_angle, initial_velocity, obs = _hard_reset(
            base_env, env, num_envs, args_cli.seed, base_env.device
        )
    else:
        robot = base_env.scene["robot"]
        pole_id = robot.joint_names.index("cart_to_pole")
        quadrant = (
            2 * (robot.data.joint_pos[:, pole_id] < 0).long()
            + (robot.data.joint_vel[:, pole_id] < 0).long()
        )
        initial_angle = robot.data.joint_pos[:, pole_id].clone()
        initial_velocity = robot.data.joint_vel[:, pole_id].clone()

    state = getattr(base_env, "_v3_combined_dr_state", {})
    mass = state.get("moving_mass_total_kg", torch.full((num_envs,), float("nan"), device=base_env.device)).clone()
    delay = state.get("command_delay_steps", torch.full((num_envs,), -1, device=base_env.device)).clone()
    hard_group = (
        base_env._v3_combined_dr_override["hard_corner_group"].clone()
        if args_cli.mode == "hard_combo"
        else torch.full((num_envs,), -1, device=base_env.device, dtype=torch.long)
    )
    recovery_reset_state = getattr(base_env, "_v3_real_recovery_reset_state", {})
    recovery_reset = recovery_reset_state.get(
        "recovery", torch.zeros(num_envs, device=base_env.device, dtype=torch.bool)
    ).clone()

    durations = torch.zeros(num_envs, device=base_env.device)
    rewards_total = torch.zeros(num_envs, device=base_env.device)
    recorded = torch.zeros(num_envs, device=base_env.device, dtype=torch.bool)
    termination = {name: torch.zeros(num_envs, device=base_env.device) for name in base_env.termination_manager.active_terms}
    max_abs = {name: torch.zeros(num_envs, device=base_env.device) for name in ("x_m", "theta_rad", "x_dot_m_s", "theta_dot_rad_s")}
    pwm_samples = torch.zeros(num_envs, device=base_env.device)
    pwm_zero = torch.zeros(num_envs, device=base_env.device)
    pwm_saturated = torch.zeros(num_envs, device=base_env.device)
    reversals = torch.zeros(num_envs, device=base_env.device)
    rapid_reversals = torch.zeros(num_envs, device=base_env.device)
    force_clamp = torch.zeros(num_envs, device=base_env.device)
    residual_saturation = torch.zeros(num_envs, device=base_env.device)
    previous_pwm = torch.zeros(num_envs, device=base_env.device)
    previous_reversal = torch.zeros(num_envs, device=base_env.device, dtype=torch.bool)
    pwm_histogram = torch.zeros(1821, device=base_env.device, dtype=torch.long)
    valid_steps = torch.zeros(num_envs, device=base_env.device)
    cart_abs_sum = torch.zeros(num_envs, device=base_env.device)
    cart_sq_sum = torch.zeros(num_envs, device=base_env.device)
    cart_vel_sq_sum = torch.zeros(num_envs, device=base_env.device)
    cart_within_tare = torch.zeros(num_envs, device=base_env.device)
    cart_outside_recovery_margin = torch.zeros(num_envs, device=base_env.device)
    action_term = base_env.action_manager.get_term("cart_pwm")
    robot = base_env.scene["robot"]
    cart_id = robot.joint_names.index("slider_to_cart")
    pole_id = robot.joint_names.index("cart_to_pole")
    with torch.inference_mode():
        for _step in range(args_cli.max_steps):
            active = ~recorded
            actions = policy(obs)
            if not torch.isfinite(actions).all():
                raise RuntimeError("policy produced NaN/Inf action")
            obs, rewards, dones, _ = env.step(actions)
            rewards = rewards.reshape(-1)
            dones = dones.reshape(-1).bool()
            active_float = active.float()
            durations += active_float
            rewards_total += rewards * active_float
            x = robot.data.joint_pos[:, cart_id]
            theta = robot.data.joint_pos[:, pole_id]
            x_dot = robot.data.joint_vel[:, cart_id]
            theta_dot = robot.data.joint_vel[:, pole_id]
            for name, values in (("x_m", x), ("theta_rad", theta), ("x_dot_m_s", x_dot), ("theta_dot_rad_s", theta_dot)):
                max_abs[name] = torch.maximum(max_abs[name], values.abs() * active_float)
            cart_abs_sum += x.abs() * active_float
            cart_sq_sum += x.square() * active_float
            cart_vel_sq_sum += x_dot.square() * active_float
            cart_within_tare += (x.abs() <= 0.02).float() * active_float
            cart_outside_recovery_margin += (x.abs() >= 0.16).float() * active_float
            pwm = action_term.pwm_applied[:, 0]
            pwm_samples += active_float
            pwm_zero += (pwm == 0).float() * active_float
            pwm_saturated += (pwm.abs() >= 0.9 * 910.0).float() * active_float
            is_reversal = (pwm * previous_pwm) < 0
            reversals += is_reversal.float() * active_float
            rapid_reversals += (is_reversal & previous_reversal).float() * active_float
            previous_pwm = torch.where(active, pwm, previous_pwm)
            previous_reversal = torch.where(active, is_reversal, previous_reversal)
            pwm_histogram += torch.bincount(
                pwm[active].round().long().clamp(-910, 910) + 910, minlength=1821
            )
            force_clamp += (action_term.force_preclamp.abs() > 3.25).float().reshape(-1) * active_float
            residual_saturation += (
                action_term.network_component.abs() >= 0.99 * action_term.cfg.residual_limit_n
            ).float().reshape(-1) * active_float
            valid_steps += active_float
            if dones.any():
                done_ids = torch.nonzero(dones & active, as_tuple=False).squeeze(-1)
                for name in termination:
                    termination[name][done_ids] = base_env.termination_manager.get_term(name)[done_ids].float()
                recorded[done_ids] = True
            if bool(recorded.all()):
                break
    # Environments still alive at the horizon count as successful 15-second timeouts.
    durations = torch.where(recorded, durations, torch.full_like(durations, float(args_cli.max_steps)))
    timeout = termination.get("time_out", torch.zeros_like(durations))
    timeout = torch.where(recorded, timeout, torch.ones_like(timeout))
    success = timeout > 0.5
    duration_payload = _summary(durations)
    def _fraction(counts: torch.Tensor) -> float:
        return float((counts / valid_steps.clamp_min(1.0)).mean())

    metrics = {
        "mode": args_cli.mode,
        "seed": args_cli.seed,
        "checkpoint": str(args_cli.checkpoint.resolve()),
        "num_envs": num_envs,
        "episode_length_s": args_cli.episode_length_s,
        "max_steps": args_cli.max_steps,
        "success_timeout_fraction": float(success.float().mean()),
        "duration_steps": duration_payload,
        "reward": _summary(rewards_total),
        "termination_fraction": {name: float(value.mean()) for name, value in termination.items()},
        "state_abs_max": {name: _summary(value) for name, value in max_abs.items()},
        "cart_tare": {
            "mean_abs_m": _fraction(cart_abs_sum),
            "rms_m": float(torch.sqrt(cart_sq_sum / valid_steps.clamp_min(1.0)).mean()),
            "within_abs_0p02_fraction": _fraction(cart_within_tare),
            "outside_abs_0p16_fraction": _fraction(cart_outside_recovery_margin),
            "velocity_rms_m_s": float(torch.sqrt(cart_vel_sq_sum / valid_steps.clamp_min(1.0)).mean()),
        },
        "pwm": {
            "zero_fraction": _fraction(pwm_zero),
            "near_rail_fraction": _fraction(pwm_saturated),
            "reversal_rate_per_step": _fraction(reversals),
            "rapid_reversal_rate_per_step": _fraction(rapid_reversals),
            "quantiles": {
                "p10": _hist_quantile(pwm_histogram, 0.10),
                "median": _hist_quantile(pwm_histogram, 0.50),
                "p90": _hist_quantile(pwm_histogram, 0.90),
            },
            "histogram_range": [-910, 910],
            "histogram_counts": pwm_histogram.detach().cpu().tolist(),
        },
        "force_clamp_fraction": _fraction(force_clamp),
        "actuator_residual_saturation_fraction": _fraction(residual_saturation),
        "groups": {
            "moving_mass_low": _group_summary(mass < 0.3425, durations, success),
            "moving_mass_high": _group_summary(mass >= 0.3425, durations, success),
            "delay_1_tick": _group_summary(delay == 1, durations, success),
            "delay_2_tick": _group_summary(delay == 2, durations, success),
            "quadrant_0": _group_summary(quadrant == 0, durations, success),
            "quadrant_1": _group_summary(quadrant == 1, durations, success),
            "quadrant_2": _group_summary(quadrant == 2, durations, success),
            "quadrant_3": _group_summary(quadrant == 3, durations, success),
            "recovery_reset": _group_summary(recovery_reset, durations, success),
            "nominal_reset": _group_summary(~recovery_reset, durations, success),
        },
        "hard_corner_groups": {
            str(group): _group_summary(hard_group == group, durations, success) for group in range(32)
        },
        "resolved_config": {
            "env_class": env_cfg.__class__.__name__,
            "agent_class": agent_cfg.__class__.__name__,
            "physics_dt_s": float(env_cfg.sim.dt),
            "decimation": int(env_cfg.decimation),
        },
        "duration_s": round(time.time() - started, 3),
    }
    dump_yaml(str(output_dir / "env.yaml"), env_cfg)
    dump_yaml(str(output_dir / "agent.yaml"), agent_cfg)
    args_cli.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args_cli.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
