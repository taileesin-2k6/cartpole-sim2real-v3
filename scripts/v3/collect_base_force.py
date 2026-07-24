#!/usr/bin/env python3
"""Collect guarded free-pole pulse/coast runs for V3 base-force fitting."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import glob
import json
from pathlib import Path
import queue
import threading
import time


PORT_GLOBS = ("/dev/serial/by-id/*", "/dev/ttyUSB*", "/dev/ttyACM*")
COMMISSION_PULSES = ((350, 500), (-350, 500), (910, 150), (-910, 150))
FULL_PULSES = ((350, 120), (-350, 120), (500, 100), (-500, 100),
               (700, 70), (-700, 70), (910, 50), (-910, 50))
FORCE_LIMIT_PULSES = ((910, 150), (-910, 150))


@dataclass(frozen=True)
class State:
    sample_us: int
    cart_count: int
    cart_pos_m: float
    cart_vel_m_s: float
    pole_angle_rad: float
    pole_vel_rad_s: float
    pwm_applied: int
    enabled: int
    hard_fault: int


def parse_state(line: str) -> State | None:
    if not line.startswith("STATE,"):
        return None
    try:
        fields = next(csv.reader([line]))
        if len(fields) != 11:
            return None
        return State(
            sample_us=int(fields[1]), cart_count=int(fields[3]),
            cart_pos_m=float(fields[4]), cart_vel_m_s=float(fields[5]),
            pole_angle_rad=float(fields[6]), pole_vel_rad_s=float(fields[7]),
            pwm_applied=int(fields[8]), enabled=int(fields[9]), hard_fault=int(fields[10]),
        )
    except (ValueError, csv.Error):
        return None


def resolve_port(requested: str) -> str:
    if requested != "auto":
        return requested
    for pattern in PORT_GLOBS:
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[0]
    raise RuntimeError("no ESP32 serial port found")


def pulse_plan(mode: str, repeats: int) -> list[tuple[int, int]]:
    if mode == "commission":
        base = COMMISSION_PULSES
    elif mode == "force-limit":
        base = FORCE_LIMIT_PULSES
    else:
        base = FULL_PULSES
    return [pulse for _ in range(repeats) for pulse in base]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("commission", "force-limit", "full"), default="commission")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--settle-s", type=float, default=3.0)
    parser.add_argument("--recenter-timeout-s", type=float, default=15.0)
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--hardware-ready-free-pole", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    plan = pulse_plan(args.mode, args.repeats)
    print(f"V3 base-force {args.mode}: {len(plan)} free-pole trials")
    print(f"After every recenter: require {args.settle_s:.1f} s continuously settled")
    for index, (pwm, duration_ms) in enumerate(plan, 1):
        print(f"  {index:02d}: PWM {pwm:+d} for {duration_ms} ms, then coast 600 ms")
    if args.plan_only:
        return 0
    if not args.hardware_ready_free_pole:
        raise SystemExit("Refusing motion: center cart, leave pole freely hanging down, clear rail, then pass --hardware-ready-free-pole")
    if args.settle_s < 3.0:
        raise SystemExit("--settle-s must be at least 3.0")
    if not 1 <= args.repeats <= 10:
        raise SystemExit("--repeats must be in 1..10")
    try:
        import serial
    except ModuleNotFoundError as exc:
        raise SystemExit("pyserial is required") from exc

    port_name = resolve_port(args.port)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    transcript = args.output_dir / "serial.log"
    latest: queue.Queue[State] = queue.Queue(maxsize=1)
    stop_reader = threading.Event()
    summaries: list[dict[str, object]] = []

    with serial.Serial(port_name, args.baud, timeout=0.05) as device, transcript.open("w", encoding="utf-8") as log:
        def send(command: str) -> None:
            device.write((command + "\n").encode("ascii")); device.flush()

        def reader() -> None:
            while not stop_reader.is_set():
                raw = device.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                log.write(line + "\n"); log.flush()
                sample = parse_state(line)
                if sample is not None:
                    try: latest.get_nowait()
                    except queue.Empty: pass
                    latest.put_nowait(sample)

        thread = threading.Thread(target=reader, daemon=True); thread.start()
        sequence = 0

        def set_pwm(pwm: int) -> None:
            nonlocal sequence
            sequence += 1; send(f"PWM,{sequence},{pwm}")

        def hold(pwm: int, duration_s: float, start_count: int | None = None) -> None:
            deadline = time.monotonic() + duration_s
            while time.monotonic() < deadline:
                set_pwm(pwm)
                time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
                if pwm and start_count is not None:
                    s = sample_or_fail()
                    if s.hard_fault or abs(s.cart_count - start_count) > 6000:
                        set_pwm(0)
                        raise RuntimeError(
                            f"pulse safety stop: displacement={s.cart_count-start_count} counts, fault={s.hard_fault}"
                        )

        def sample_or_fail(timeout: float = 0.15) -> State:
            try: return latest.get(timeout=timeout)
            except queue.Empty as exc: raise RuntimeError("STATE telemetry lost") from exc

        def recenter_and_settle() -> State:
            deadline = time.monotonic() + args.recenter_timeout_s
            while time.monotonic() < deadline:
                s = sample_or_fail()
                if s.hard_fault or abs(s.cart_count) > 10800:
                    raise RuntimeError(f"unsafe recenter state: count={s.cart_count}, fault={s.hard_fault}")
                if abs(s.cart_count) <= 120 and abs(s.cart_vel_m_s) <= 0.01:
                    set_pwm(0); break
                set_pwm(-200 if s.cart_count > 0 else 220)
            else:
                raise RuntimeError("recenter timeout")

            stable_since: float | None = None
            while time.monotonic() < deadline:
                s = sample_or_fail()
                set_pwm(0)
                pole_down_error = abs(abs(s.pole_angle_rad) - 3.141592653589793)
                stable = (abs(s.cart_count) <= 120 and abs(s.cart_vel_m_s) <= 0.01
                          and pole_down_error <= 0.20 and abs(s.pole_vel_rad_s) <= 0.10
                          and not s.hard_fault)
                if stable:
                    stable_since = stable_since or time.monotonic()
                    if time.monotonic() - stable_since >= args.settle_s:
                        return s
                else:
                    stable_since = None
            raise RuntimeError("failed 3 s free-pole settling gate")

        try:
            for command in ("STOP", "RAW_LOG,0", "TELEMETRY,1", "TARE", "ACTUATOR_TEST,1", "CLEAR_FAULT", "ENABLE"):
                send(command); time.sleep(0.05)
            for run_id, (pwm, duration_ms) in enumerate(plan, 1):
                settled = recenter_and_settle()
                send(f"RUN,{run_id}"); send("RAW_LOG,1")
                hold(0, 0.2); start_count = settled.cart_count
                hold(pwm, duration_ms / 1000.0, start_count=start_count); hold(0, 0.6)
                end = sample_or_fail()
                send("RAW_LOG,0")
                if end.hard_fault or abs(end.cart_count - start_count) > 6000:
                    raise RuntimeError(f"trial {run_id} safety stop: displacement={end.cart_count-start_count} counts")
                summaries.append({"run_id": run_id, "pwm": pwm, "duration_ms": duration_ms,
                                  "start_count": start_count, "end_count": end.cart_count})
        finally:
            try:
                send("STOP"); send("RAW_LOG,0"); send("ACTUATOR_TEST,0")
            finally:
                stop_reader.set(); thread.join(timeout=1.0); log.flush()

    (args.output_dir / "campaign_summary.json").write_text(json.dumps({
        "mode": args.mode, "port": port_name, "settle_s": args.settle_s,
        "pole": "free_hanging_down", "runs": summaries,
    }, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
