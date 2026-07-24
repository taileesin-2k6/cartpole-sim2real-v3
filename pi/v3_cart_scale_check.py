#!/usr/bin/env python3
"""Check V3 cart encoder scale from direct-PWM STATE telemetry.

Motor-safe by default: sends STOP/DISABLE and only reads cart_count/cart_pos_m.
Press z to set the baseline, then move the cart manually by one encoder wheel
revolution. With the current contract, 2400 counts should be 0.04 m.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import select
import sys
import termios
import time
import tty

import serial


CART_COUNTS_PER_METER = 60000.0
COUNTS_PER_ENCODER_REV = 2400.0
METERS_PER_ENCODER_REV = COUNTS_PER_ENCODER_REV / CART_COUNTS_PER_METER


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


def parse_state(line: str) -> tuple[int, float] | None:
    try:
        parts = next(csv.reader([line]))
    except csv.Error:
        return None
    if len(parts) != 11 or parts[0] != "STATE":
        return None
    try:
        return int(parts[3]), float(parts[4])
    except ValueError:
        return None


def read_key() -> str | None:
    readable, _, _ = select.select([sys.stdin], [], [], 0.0)
    if not readable:
        return None
    return sys.stdin.read(1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="auto")
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--rate-hz", type=float, default=10.0)
    args = parser.parse_args()

    port = resolve_port(args.port)
    print(f"port={port}", flush=True)
    print("Motor disabled. Keys: z=set baseline here, q=quit.", flush=True)
    print(f"Expected: 1 encoder rev = {COUNTS_PER_ENCODER_REV:.0f} counts = {METERS_PER_ENCODER_REV:.5f} m.", flush=True)

    old_term = termios.tcgetattr(sys.stdin) if sys.stdin.isatty() else None
    if old_term is not None:
        tty.setcbreak(sys.stdin.fileno())

    base_count: int | None = None
    base_pos: float | None = None
    last_print = 0.0
    try:
        with serial.Serial(port, args.baud, timeout=0.02) as device:
            time.sleep(0.5)
            device.reset_input_buffer()
            for command in ("STOP", "DISABLE", "ACTUATOR_TEST,0", "RAW_LOG,0", "TELEMETRY,1", "META"):
                send_line(device, command)
                time.sleep(0.04)
            while True:
                key = read_key() if old_term is not None else None
                if key == "q":
                    break
                raw = device.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="replace").strip()
                parsed = parse_state(line)
                if parsed is None:
                    if line.startswith("V3_META"):
                        print(line, flush=True)
                    continue
                count, pos_m = parsed
                if base_count is None or key == "z":
                    base_count = count
                    base_pos = pos_m
                    print(f"\nBASE count={base_count:+d} pos={base_pos:+.6f}m", flush=True)
                assert base_pos is not None
                delta_count = count - base_count
                delta_m_state = pos_m - base_pos
                delta_m_count = delta_count / CART_COUNTS_PER_METER
                rev_est = delta_count / COUNTS_PER_ENCODER_REV
                error_m = delta_m_count - rev_est * METERS_PER_ENCODER_REV
                now = time.monotonic()
                if now - last_print < 1.0 / max(args.rate_hz, 0.1):
                    continue
                last_print = now
                print(
                    "\r"
                    f"count={count:+7d} pos={pos_m:+.5f}m  "
                    f"dcount={delta_count:+7d} dm_state={delta_m_state:+.5f}m "
                    f"dm_count={delta_m_count:+.5f}m rev_est={rev_est:+.3f} "
                    f"scale_err={error_m:+.6f}m",
                    end="",
                    flush=True,
                )
    finally:
        if old_term is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_term)
    print("\nclosed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
