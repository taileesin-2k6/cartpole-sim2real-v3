#!/usr/bin/env python3
"""Collect paired coast/sub-breakaway response trials on Cartpole V3."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import queue
import threading
import time

from collect_cart_lowpass import (
    MOTION_ARM_COMMANDS,
    RecenterController,
    StateSample,
    parse_state,
    resolve_port,
)


RIGHT_TEST_PWM = (100, 150, 180)
LEFT_TEST_PWM = (-80, -130, -160)


def campaign(repeats: int) -> list[tuple[str, int, int]]:
    """Return (direction, test PWM, repeat), with coast paired to every level."""
    trials: list[tuple[str, int, int]] = []
    for repeat in range(1, repeats + 1):
        right = RIGHT_TEST_PWM if repeat % 2 else tuple(reversed(RIGHT_TEST_PWM))
        left = LEFT_TEST_PWM if repeat % 2 else tuple(reversed(LEFT_TEST_PWM))
        for pwm in right:
            trials.extend((("right", 0, repeat), ("right", pwm, repeat)))
        for pwm in left:
            trials.extend((("left", 0, repeat), ("left", pwm, repeat)))
    return trials


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--test-duration-s", type=float, default=1.0)
    parser.add_argument("--settle-s", type=float, default=3.0)
    parser.add_argument("--target-speed-m-s", type=float, default=0.05)
    parser.add_argument("--launch-pwm-right", type=int, default=230)
    parser.add_argument("--launch-pwm-left", type=int, default=-210)
    parser.add_argument("--launch-timeout-s", type=float, default=1.5)
    parser.add_argument("--recenter-timeout-s", type=float, default=10.0)
    parser.add_argument("--abort-counts", type=int, default=10800)
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--hardware-ready", action="store_true")
    return parser.parse_args()


def print_plan(args: argparse.Namespace, trials: list[tuple[str, int, int]]) -> None:
    print("Cartpole V3 sub-breakaway campaign C")
    print(f"  right test PWM: 0 paired with {RIGHT_TEST_PWM}")
    print(f"  left test PWM:  0 paired with {LEFT_TEST_PWM}")
    print(f"  target speed: +/-{args.target_speed_m_s:.3f} m/s")
    print(f"  test: {args.test_duration_s:.1f} s; settle after recenter: {args.settle_s:.1f} s")
    print(f"  repeats: {args.repeats}; total trials: {len(trials)}")
    for index, (direction, pwm, repeat) in enumerate(trials, 1):
        print(f"  {index:02d}: repeat={repeat} direction={direction} test_pwm={pwm:+d}")


def main() -> int:
    args = parse_args()
    trials = campaign(args.repeats)
    print_plan(args, trials)
    if args.plan_only:
        return 0
    if not args.hardware_ready:
        raise SystemExit(
            "Refusing motion: center the cart, clear the rail, verify power/E-stop, "
            "then pass --hardware-ready"
        )
    if args.repeats < 1 or args.repeats > 10:
        raise SystemExit("--repeats must be in 1..10")
    if args.test_duration_s <= 0.0 or args.test_duration_s > 1.0:
        raise SystemExit("--test-duration-s must be in (0, 1.0]")

    try:
        import serial
    except ModuleNotFoundError as exc:
        raise SystemExit("pyserial is required: install package 'pyserial'") from exc

    port_name = resolve_port(args.port)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    latest_state: queue.Queue[StateSample] = queue.Queue(maxsize=1)
    stop_reader = threading.Event()
    serial_path = args.output_dir / "serial.log"
    event_path = args.output_dir / "trial_events.csv"
    summaries: list[dict[str, object]] = []

    with serial.Serial(port_name, args.baud, timeout=0.05) as device, \
            serial_path.open("w", encoding="utf-8") as serial_log, \
            event_path.open("w", encoding="utf-8", newline="") as event_file:
        event_writer = csv.writer(event_file)
        event_writer.writerow(("host_time_s", "run_id", "phase", "direction", "test_pwm", "repeat"))

        def reader() -> None:
            while not stop_reader.is_set():
                raw = device.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                serial_log.write(line + "\n")
                sample = parse_state(line)
                if sample is not None:
                    try:
                        latest_state.get_nowait()
                    except queue.Empty:
                        pass
                    latest_state.put_nowait(sample)

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        sequence_id = 0

        def send(command: str) -> None:
            device.write((command + "\n").encode("ascii"))
            device.flush()

        def set_pwm(pwm: int) -> None:
            nonlocal sequence_id
            sequence_id += 1
            send(f"PWM,{sequence_id},{pwm}")

        def newest_state(timeout_s: float = 0.15) -> StateSample:
            try:
                sample = latest_state.get(timeout=timeout_s)
            except queue.Empty as exc:
                raise RuntimeError("STATE telemetry lost") from exc
            if sample.hard_fault:
                raise RuntimeError("ESP32 hard fault")
            if abs(sample.cart_count) >= args.abort_counts:
                raise RuntimeError(f"cart reached campaign abort bound: {sample.cart_count} counts")
            return sample

        def hold_pwm(pwm: int, duration_s: float) -> None:
            deadline = time.monotonic() + duration_s
            while time.monotonic() < deadline:
                sample = newest_state()
                outward = (pwm > 0 and sample.cart_count > args.abort_counts) or \
                           (pwm < 0 and sample.cart_count < -args.abort_counts)
                if outward:
                    raise RuntimeError("outward test motion reached abort bound")
                set_pwm(pwm)
                time.sleep(0.02)

        def recenter() -> int:
            controller = RecenterController(abort_counts=args.abort_counts)
            deadline = time.monotonic() + args.recenter_timeout_s
            last_count = 0
            while time.monotonic() < deadline:
                sample = newest_state()
                last_count = sample.cart_count
                set_pwm(controller.command(sample))
                if controller.settled:
                    hold_pwm(0, 0.3)
                    return last_count
            raise RuntimeError(f"recenter timeout at {last_count} counts")

        def launch(direction: str) -> StateSample:
            sign = 1.0 if direction == "right" else -1.0
            pwm = args.launch_pwm_right if direction == "right" else args.launch_pwm_left
            deadline = time.monotonic() + args.launch_timeout_s
            while time.monotonic() < deadline:
                sample = newest_state()
                if sign * sample.cart_vel_m_s >= args.target_speed_m_s:
                    return sample
                set_pwm(pwm)
                time.sleep(0.02)
            raise RuntimeError(f"launch failed to reach target speed toward {direction}")

        try:
            for command in ("STOP", "RAW_LOG,0", "TELEMETRY,1", "TARE"):
                send(command)
            time.sleep(0.25)
            for command in MOTION_ARM_COMMANDS:
                send(command)
                time.sleep(0.05)

            for run_id, (direction, test_pwm, repeat) in enumerate(trials, 1):
                send(f"RUN,{run_id}")
                send("RAW_LOG,1")
                event_writer.writerow((time.time(), run_id, "recenter", direction, test_pwm, repeat))
                centered_count = recenter()
                event_writer.writerow((time.time(), run_id, "settle", direction, test_pwm, repeat))
                hold_pwm(0, args.settle_s)
                event_writer.writerow((time.time(), run_id, "launch", direction, test_pwm, repeat))
                launch_sample = launch(direction)
                event_writer.writerow((time.time(), run_id, "test", direction, test_pwm, repeat))
                hold_pwm(test_pwm, args.test_duration_s)
                set_pwm(0)
                event_writer.writerow((time.time(), run_id, "done", direction, test_pwm, repeat))
                summaries.append({
                    "run_id": run_id,
                    "direction": direction,
                    "test_pwm": test_pwm,
                    "repeat": repeat,
                    "launch_speed_m_s": launch_sample.cart_vel_m_s,
                    "launch_count": launch_sample.cart_count,
                    "recentered_count": centered_count,
                })
                send("RAW_LOG,0")
        finally:
            try:
                send("STOP")
                send("RAW_LOG,0")
                send("ACTUATOR_TEST,0")
            finally:
                stop_reader.set()
                thread.join(timeout=1.0)
                serial_log.flush()
                event_file.flush()

    summary = {
        "port": port_name,
        "right_test_pwm": [0, *RIGHT_TEST_PWM],
        "left_test_pwm": [0, *LEFT_TEST_PWM],
        "test_duration_s": args.test_duration_s,
        "settle_s": args.settle_s,
        "target_speed_m_s": args.target_speed_m_s,
        "trials": summaries,
    }
    (args.output_dir / "campaign_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
