#!/usr/bin/env python3
"""Interactive one-encoder-revolution jog for V3 direct-PWM firmware.

Keys:
  z  set current cart count as baseline
  l  move LEFT by one encoder rev, default -2400 counts
  r  move RIGHT by one encoder rev, default +2400 counts
  s  stop motor
  q  stop and quit

This requires cartpole_direct_pwm_v3.ino on the ESP32.
"""

from __future__ import annotations

import argparse
import csv
import glob
import select
import sys
import termios
import time
import tty

import serial


CART_COUNTS_PER_METER = 60000.0
COUNTS_PER_ENCODER_REV = 2400


def resolve_port(port: str) -> str:
    if port != "auto":
        return port
    candidates: list[str] = []
    for pattern in ("/dev/serial/by-id/*", "/dev/ttyUSB*", "/dev/ttyACM*"):
        candidates.extend(sorted(glob.glob(pattern)))
    if not candidates:
        raise SystemExit("No ESP32 serial device found.")
    return candidates[0]


def send_line(device: serial.Serial, command: str) -> None:
    device.write((command.strip() + "\n").encode("utf-8"))
    device.flush()


def parse_state(line: str) -> tuple[int, float, float, int, int] | None:
    try:
        parts = next(csv.reader([line]))
    except csv.Error:
        return None
    if len(parts) != 11 or parts[0] != "STATE":
        return None
    try:
        return int(parts[3]), float(parts[4]), float(parts[5]), int(parts[8]), int(parts[10])
    except ValueError:
        return None


def read_state(device: serial.Serial, timeout_s: float, *, debug: bool = False) -> tuple[int, float, float, int, int] | None:
    deadline = time.monotonic() + timeout_s
    latest = None
    debug_lines = 0
    while time.monotonic() < deadline:
        raw = device.readline()
        if not raw:
            continue
        line = raw.decode("utf-8", errors="replace").strip()
        parsed = parse_state(line)
        if parsed is not None:
            latest = parsed
            # Drain a tiny bit so we use the freshest available STATE.
            if not device.in_waiting:
                return latest
        elif debug and line and debug_lines < 8:
            print(f"\nSERIAL {line}", flush=True)
            debug_lines += 1
    return latest


def read_key() -> str | None:
    readable, _, _ = select.select([sys.stdin], [], [], 0.0)
    if not readable:
        return None
    return sys.stdin.read(1)


def stop(device: serial.Serial, sequence: int) -> int:
    sequence += 1
    send_line(device, f"PWM,{sequence},0")
    send_line(device, "STOP")
    send_line(device, "DISABLE")
    return sequence


def jog_one_rev(device: serial.Serial, *, direction: int, pwm: int, timeout_s: float, cart_limit_m: float, sequence: int) -> int:
    start_state = read_state(device, 1.5, debug=True)
    if start_state is None:
        print("\nNo STATE telemetry; refusing jog.", flush=True)
        return sequence
    start_count, start_pos, _, _, hard_fault = start_state
    if hard_fault:
        send_line(device, "CLEAR_FAULT")
        time.sleep(0.03)
    if abs(start_pos) > cart_limit_m:
        print(f"\nRefuse: cart starts outside limit {start_pos:+.4f}m", flush=True)
        return sequence

    target_delta = direction * COUNTS_PER_ENCODER_REV
    command_pwm = direction * abs(pwm)
    send_line(device, "ACTUATOR_TEST,1")
    send_line(device, "CLEAR_FAULT")
    time.sleep(0.03)
    send_line(device, "ENABLE")
    time.sleep(0.03)
    sequence += 1
    send_line(device, f"PWM,{sequence},{command_pwm}")
    print(
        f"\nJOG {'RIGHT' if direction > 0 else 'LEFT'} start={start_count:+d} "
        f"target_delta={target_delta:+d} pwm={command_pwm:+d}",
        flush=True,
    )

    deadline = time.monotonic() + timeout_s
    last_print = 0.0
    next_resend = time.monotonic() + 0.02
    while time.monotonic() < deadline:
        key = read_key()
        if key in {"s", "q", "\x03"}:
            print("\nManual stop.", flush=True)
            return stop(device, sequence)
        now = time.monotonic()
        if now >= next_resend:
            # The firmware has a 120 ms command timeout. Keep refreshing the
            # requested PWM at a 50 Hz policy-like cadence while the jog is active.
            sequence += 1
            send_line(device, f"PWM,{sequence},{command_pwm}")
            next_resend += 0.02
        state = read_state(device, 0.08)
        if state is None:
            continue
        count, pos_m, vel_m_s, applied_pwm, hard_fault = state
        delta = count - start_count
        remaining = abs(target_delta) - abs(delta)
        if now - last_print >= 0.05:
            print(
                "\r"
                f"count={count:+7d} delta={delta:+6d}/{target_delta:+6d} "
                f"remaining={remaining:+5d} pos={pos_m:+.4f}m vel={vel_m_s:+.3f} pwm={applied_pwm:+4d}",
                end="",
                flush=True,
            )
            last_print = now
        if hard_fault or abs(pos_m) >= cart_limit_m:
            print("\nSafety stop: hard fault or cart limit.", flush=True)
            return stop(device, sequence)
        if abs(delta) >= abs(target_delta):
            sequence += 1
            send_line(device, f"PWM,{sequence},0")
            time.sleep(0.05)
            final_state = read_state(device, 0.2) or state
            final_count, final_pos, final_vel, _, _ = final_state
            final_delta = final_count - start_count
            print(
                "\nDONE "
                f"final_delta={final_delta:+d} counts "
                f"distance={final_delta / CART_COUNTS_PER_METER:+.5f}m "
                f"rev={final_delta / COUNTS_PER_ENCODER_REV:+.3f} "
                f"final_pos={final_pos:+.4f}m final_vel={final_vel:+.3f}",
                flush=True,
            )
            return stop(device, sequence)

    print("\nTimeout stop.", flush=True)
    return stop(device, sequence)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="auto")
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--pwm", type=int, default=230)
    parser.add_argument("--timeout-s", type=float, default=5.0)
    parser.add_argument("--cart-limit-m", type=float, default=0.18)
    args = parser.parse_args()

    port = resolve_port(args.port)
    print(f"port={port}", flush=True)
    print("Keys: z baseline, l left 1 rev, r right 1 rev, s stop, q quit.", flush=True)
    print(f"1 rev = {COUNTS_PER_ENCODER_REV} counts = {COUNTS_PER_ENCODER_REV / CART_COUNTS_PER_METER:.5f}m", flush=True)

    old_term = termios.tcgetattr(sys.stdin) if sys.stdin.isatty() else None
    if old_term is not None:
        tty.setcbreak(sys.stdin.fileno())

    sequence = 1
    baseline: int | None = None
    last_print = 0.0
    try:
        with serial.Serial(port, args.baud, timeout=0.01) as device:
            time.sleep(0.5)
            device.reset_input_buffer()
            for command in ("STOP", "DISABLE", "ACTUATOR_TEST,0", "RAW_LOG,0", "TELEMETRY,1", "META"):
                send_line(device, command)
                time.sleep(0.04)
            while True:
                key = read_key() if old_term is not None else None
                if key == "q":
                    sequence = stop(device, sequence)
                    break
                if key == "s":
                    sequence = stop(device, sequence)
                elif key == "z":
                    sequence = stop(device, sequence)
                    send_line(device, "TARE")
                    send_line(device, "CLEAR_FAULT")
                    time.sleep(0.08)
                    state = read_state(device, 1.0, debug=True)
                    if state is not None:
                        baseline = state[0]
                        print(f"\nTARE+BASE count={baseline:+d} pos={state[1]:+.6f}m fault={state[4]}", flush=True)
                    else:
                        print("\nTARE sent, but no STATE telemetry yet.", flush=True)
                elif key == "l":
                    sequence = jog_one_rev(
                        device, direction=-1, pwm=args.pwm,
                        timeout_s=args.timeout_s, cart_limit_m=args.cart_limit_m,
                        sequence=sequence,
                    )
                elif key == "r":
                    sequence = jog_one_rev(
                        device, direction=1, pwm=args.pwm,
                        timeout_s=args.timeout_s, cart_limit_m=args.cart_limit_m,
                        sequence=sequence,
                    )

                state = read_state(device, 0.02)
                if state is None:
                    continue
                count, pos_m, vel_m_s, applied_pwm, hard_fault = state
                now = time.monotonic()
                if now - last_print >= 0.1:
                    delta_text = "?" if baseline is None else f"{count - baseline:+d}"
                    print(
                        "\r"
                        f"count={count:+7d} delta_from_z={delta_text:>7} "
                        f"pos={pos_m:+.5f}m vel={vel_m_s:+.3f} pwm={applied_pwm:+4d} fault={hard_fault}",
                        end="",
                        flush=True,
                    )
                    last_print = now
    finally:
        if old_term is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_term)
    print("\nclosed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
