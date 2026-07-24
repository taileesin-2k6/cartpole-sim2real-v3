#!/usr/bin/env python3
"""Replay live ESP32 encoder counts through the actual v3 Isaac estimator."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import queue
import signal
import statistics
import subprocess
import sys
import threading
import time


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
ISAACLAB_ROOT = Path(os.environ.get("ISAACLAB_ROOT", str(Path.home() / "IsaacLab")))


def observation_errors(*, isaac: list[float], esp32: list[float]) -> list[float]:
    if len(isaac) != 4 or len(esp32) != 4:
        raise ValueError("expected four observations")
    errors = [isaac[index] - esp32[index] for index in range(4)]
    errors[1] = math.atan2(math.sin(errors[1]), math.cos(errors[1]))
    return errors


def error_metrics(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    absolute = sorted(abs(value) for value in values)
    p95_index = max(0, math.ceil(0.95 * len(absolute)) - 1)
    return {
        "mae": statistics.fmean(absolute),
        "rmse": statistics.fmean(value * value for value in values) ** 0.5,
        "p95_abs": absolute[p95_index],
        "max_abs": absolute[-1],
    }


def _prepare_paths() -> None:
    paths = (
        WORKSPACE_ROOT, WORKSPACE_ROOT / "source", ISAACLAB_ROOT / "source",
        ISAACLAB_ROOT / "source" / "isaaclab", ISAACLAB_ROOT / "source" / "isaaclab_tasks",
        ISAACLAB_ROOT / "source" / "isaaclab_assets", ISAACLAB_ROOT / "source" / "isaaclab_rl",
    )
    for path in paths:
        if path.exists():
            value = str(path)
            sys.path = [entry for entry in sys.path if entry != value]
            sys.path.insert(0, value)


def _start_relay(ssh_host: str, *, tare: bool) -> subprocess.Popen:
    relay = WORKSPACE_ROOT / "scripts/v3/stream_esp32_observations.py"
    remote = "python3 -u - --hardware-ready" + (" --tare" if tare else "")
    process = subprocess.Popen(
        ["ssh", ssh_host, remote], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, bufsize=0,
    )
    assert process.stdin is not None
    process.stdin.write(relay.read_bytes())
    process.stdin.close()
    return process


def _stop_relay(process: subprocess.Popen, ssh_host: str) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
    # A dropped SSH client does not reliably terminate a stdin-fed remote Python.
    try:
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", ssh_host,
             "pids=$(pgrep -f '^python3 -u - --hardware-ready'); "
             "if [ -n \"$pids\" ]; then kill -KILL $pids; fi"],
            check=False, timeout=5,
        )
    except subprocess.TimeoutExpired:
        pass
    safe_script = (
        "import glob,serial,time; p=glob.glob('/dev/serial/by-id/*'); "
        "d=serial.Serial(p[0],1000000,timeout=.1) if p else None; "
        "[(d.write((c+'\\n').encode()),d.flush(),time.sleep(.05)) for c in "
        "('RAW_LOG,0','STOP','DISABLE')] if d else None; d.close() if d else None"
    )
    try:
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", ssh_host, "python3", "-"],
            input=safe_script.encode("utf-8"), check=False, timeout=8,
        )
    except subprocess.TimeoutExpired:
        pass


def main() -> int:
    _prepare_paths()
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-host", default="cartpole-pi-eth")
    parser.add_argument("--tare", action="store_true")
    parser.add_argument("--hardware-ready", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Initialize Isaac task without SSH or serial")
    parser.add_argument("--runs-dir", type=Path, default=WORKSPACE_ROOT / "runs/v3_isaac_live_replay")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not args.dry_run and not args.hardware_ready:
        raise SystemExit("Refusing ESP32 connection without --hardware-ready")

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    import gymnasium as gym
    import torch
    import cartpole_sim2real_v3  # noqa: F401
    from scripts.v3.observation_stream import StreamContinuityGuard, parse_raw_line, require_passive_sample

    run_dir = args.runs_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    raw_log = (run_dir / "raw.log").open("w", encoding="utf-8", buffering=1)
    ticks_file = (run_dir / "ticks.csv").open("w", encoding="utf-8", newline="", buffering=1)
    fieldnames = ["sample_us", "loop_count", "esp_cart_pos", "esp_pole_angle", "esp_cart_vel",
                  "esp_pole_vel", "isaac_cart_pos", "isaac_pole_angle", "isaac_cart_vel",
                  "isaac_pole_vel", "err_cart_pos", "err_pole_angle", "err_cart_vel", "err_pole_vel"]
    writer = csv.DictWriter(ticks_file, fieldnames=fieldnames)
    writer.writeheader()

    env = None
    relay = None
    sample_queue: queue.Queue = queue.Queue(maxsize=20_000)
    stop_reader = threading.Event()
    shutdown_requested = threading.Event()
    summary = {"samples_500hz": 0, "policy_samples_50hz": 0, "gaps": 0,
               "safety": "STOP/DISABLE; passive PWM=0 only",
               "scope": "actual v3 observation estimator replay; not PhysX dynamics equivalence"}
    signal_names = ("cart_pos_m", "pole_angle_rad", "cart_vel_m_s", "pole_vel_rad_s")
    errors_50hz: list[list[float]] = [[], [], [], []]
    dt_us_values: list[int] = []
    try:
        cfg = gym.spec("Isaac-Cartpole-Sim2Real-v3").kwargs["env_cfg_entry_point"]
        module_name, class_name = cfg.split(":")
        module = __import__(module_name, fromlist=[class_name])
        env_cfg = getattr(module, class_name)()
        env_cfg.scene.num_envs = 1
        env_cfg.episode_length_s = 86_400.0
        env_cfg.sim.device = args.device or env_cfg.sim.device
        env = gym.make("Isaac-Cartpole-Sim2Real-v3", cfg=env_cfg, render_mode=None)
        base_env = env.unwrapped
        if base_env.num_envs != 1:
            raise RuntimeError(f"live replay requires exactly one environment, got {base_env.num_envs}")
        env.reset()
        robot = base_env.scene["robot"]
        cart_id = int(robot.find_joints("slider_to_cart")[0][0])
        pole_id = int(robot.find_joints("cart_to_pole")[0][0])
        term = base_env.action_manager.get_term("cart_pwm")
        term.reset()

        # Match the confirmed real starting pose before serial is opened.
        joint_pos = robot.data.joint_pos.clone()
        joint_vel = torch.zeros_like(robot.data.joint_vel)
        joint_pos[:, cart_id] = 0.0
        joint_pos[:, pole_id] = math.pi
        robot.write_joint_state_to_sim(joint_pos, joint_vel)
        base_env.scene.write_data_to_sim()
        base_env.sim.forward()
        base_env.scene.update(dt=base_env.physics_dt)
        base_env.sim.render()
        initial_cart = float(robot.data.joint_pos[0, cart_id].item())
        initial_pole = float(robot.data.joint_pos[0, pole_id].item())
        pole_down_error = math.atan2(math.sin(initial_pole - math.pi), math.cos(initial_pole - math.pi))
        if abs(initial_cart) > 1.0e-6 or abs(pole_down_error) > 1.0e-5:
            raise RuntimeError(
                f"initial Isaac pose mismatch: cart={initial_cart}, pole={initial_pole}"
            )
        summary["initial_pose"] = {"cart_pos_m": initial_cart, "pole_angle_rad": initial_pole}

        if args.dry_run:
            policy = base_env.observation_manager.compute_group("policy", update_history=False)
            summary["dry_run_policy_shape"] = list(policy.shape)
            summary["active_terms"] = base_env.observation_manager.active_terms["policy"]
            print(f"[DRY RUN OK] policy shape={tuple(policy.shape)} terms={summary['active_terms']}")
            return 0

        relay = _start_relay(args.ssh_host, tare=args.tare)

        def request_shutdown(_signum, _frame) -> None:
            shutdown_requested.set()

        signal.signal(signal.SIGINT, request_shutdown)
        signal.signal(signal.SIGTERM, request_shutdown)

        def reader() -> None:
            try:
                assert relay.stdout is not None
                for raw in iter(relay.stdout.readline, b""):
                    line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                    raw_log.write(line + "\n")
                    if line.startswith("RAW,"):
                        sample_queue.put(parse_raw_line(line))
            except Exception as exc:
                sample_queue.put(exc)
            finally:
                stop_reader.set()

        threading.Thread(target=reader, daemon=True).start()
        previous_sample_us = None
        last_render = 0.0
        continuity = StreamContinuityGuard()
        print(f"[READY] Isaac live replay logging to {run_dir}", flush=True)
        while simulation_app.is_running():
            if shutdown_requested.is_set():
                break
            if stop_reader.is_set() and sample_queue.empty():
                break
            try:
                sample = sample_queue.get(timeout=0.01)
            except queue.Empty:
                base_env.sim.render()
                continue
            if isinstance(sample, Exception):
                raise sample
            require_passive_sample(sample)
            continuity.accept(sample)
            if previous_sample_us is not None:
                dt_us_values.append((sample.sample_us - previous_sample_us) & 0xFFFFFFFF)
            previous_sample_us = sample.sample_us
            cart_counts = torch.tensor([[sample.cart_count]], dtype=torch.int64, device=base_env.device)
            pole_counts = torch.tensor([[sample.pole_count]], dtype=torch.int64, device=base_env.device)
            term.replay_encoder_counts(cart_counts, pole_counts)
            summary["samples_500hz"] += 1
            if summary["samples_500hz"] % 10 != 0:
                continue
            policy = base_env.observation_manager.compute_group("policy", update_history=False)[0].detach().cpu().tolist()
            isaac_obs = [float(value) for value in policy[:4]]
            esp_obs = [sample.cart_pos_m, sample.pole_angle_rad, sample.cart_vel_m_s, sample.pole_vel_rad_s]
            errors = observation_errors(isaac=isaac_obs, esp32=esp_obs)
            for index, error in enumerate(errors):
                errors_50hz[index].append(error)
            writer.writerow(dict(zip(fieldnames, [sample.sample_us, sample.loop_count, *esp_obs, *isaac_obs, *errors])))
            summary["policy_samples_50hz"] += 1
            now = time.monotonic()
            if now - last_render >= 1.0 / 30.0:
                cart_pos = isaac_obs[0]
                # USD joint-positive leans left; canonical encoder-positive leans right.
                pole_angle = -isaac_obs[1]
                joint_pos = robot.data.joint_pos.clone()
                joint_vel = torch.zeros_like(robot.data.joint_vel)
                joint_pos[:, cart_id] = cart_pos
                joint_pos[:, pole_id] = pole_angle
                joint_vel[:, cart_id] = sample.cart_vel_m_s
                joint_vel[:, pole_id] = sample.pole_vel_rad_s
                robot.write_joint_state_to_sim(joint_pos, joint_vel)
                base_env.scene.write_data_to_sim()
                base_env.sim.forward()
                base_env.scene.update(dt=base_env.physics_dt)
                base_env.sim.render()
                last_render = now
                print(
                    f"[PASSIVE] n={summary['policy_samples_50hz']} real={esp_obs} isaac={isaac_obs} err={errors}",
                    end="\r", flush=True,
                )
        print()
    except Exception as exc:
        summary["abort_reason"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if relay is not None:
            _stop_relay(relay, args.ssh_host)
        summary["error_metrics_50hz_every_10th_tick"] = {
            name: error_metrics(errors_50hz[index]) for index, name in enumerate(signal_names)
        }
        if dt_us_values:
            ordered_dt = sorted(dt_us_values)
            summary["real_dt_us"] = {
                "min": ordered_dt[0],
                "median": statistics.median(ordered_dt),
                "p95": ordered_dt[max(0, math.ceil(0.95 * len(ordered_dt)) - 1)],
                "max": ordered_dt[-1],
            }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        ticks_file.close()
        raw_log.close()
        if env is not None:
            env.close()
        simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
