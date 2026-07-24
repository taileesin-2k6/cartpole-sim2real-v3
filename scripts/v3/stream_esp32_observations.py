#!/usr/bin/env python3
"""Pi-side passive serial relay for the v3 observation audit."""

from __future__ import annotations

import argparse
import glob
import sys
import time
from typing import BinaryIO, TextIO


PORT_GLOBS = ("/dev/serial/by-id/*", "/dev/ttyUSB*", "/dev/ttyACM*")
EXPECTED_FIRMWARE = "cartpole_direct_pwm_v3_v3_atomic_raw"
EXPECTED_HEADER = (
    "V3_HEADER,run_id,sample_us,sequence_id,rx_us,write_us,pwm_command,pwm_applied,driver_pwm,"
    "cart_count,cart_pos_m,cart_vel_m_s,pole_count,pole_angle_rad,pole_vel_rad_s,enabled,"
    "soft_override,hard_fault,loop_count,dropped_samples"
)


class RelayHandshakeError(RuntimeError):
    pass


def _send(device: BinaryIO, command: str) -> None:
    device.write((command + "\n").encode("ascii"))
    device.flush()


def _read_until(device: BinaryIO, expected: str, *, timeout_s: float = 3.0) -> list[str]:
    deadline = time.monotonic() + timeout_s
    lines: list[str] = []
    while time.monotonic() < deadline:
        raw = device.readline()
        if not raw:
            continue
        line = raw.decode("utf-8", errors="replace").strip()
        lines.append(line)
        if line == expected:
            return lines
    raise RelayHandshakeError(f"timeout waiting for {expected!r}; received={lines[-5:]}")


def _handshake(device: BinaryIO, output: TextIO, *, tare: bool) -> None:
    for command, ack in (("STOP", "V3_ACK,enabled=0"), ("DISABLE", "V3_ACK,enabled=0")):
        _send(device, command)
        _read_until(device, ack)

    _send(device, "META")
    metadata = _read_until(device, EXPECTED_HEADER)
    if not any(f"firmware={EXPECTED_FIRMWARE}" in line for line in metadata):
        raise RelayHandshakeError("unexpected or missing v3 firmware identity")
    if not any("control_hz=500,policy_hz=50" in line for line in metadata):
        raise RelayHandshakeError("unexpected or missing 500/50 Hz metadata")
    for line in metadata:
        output.write(line + "\n")
    output.flush()

    if tare:
        _send(device, "TARE")
        _read_until(device, "V3_ACK,tare=1")
    _send(device, "RAW_LOG,1")
    _read_until(device, "V3_ACK,raw_log=1")


def relay_stream(device: BinaryIO, output: TextIO, *, tare: bool) -> None:
    """Relay firmware rows until interrupted, enforcing passive commands."""
    try:
        _handshake(device, output, tare=tare)
        while True:
            raw = device.readline()
            if not raw:
                continue
            output.write(raw.decode("utf-8", errors="replace"))
            output.flush()
    finally:
        for command in ("RAW_LOG,0", "STOP", "DISABLE"):
            try:
                _send(device, command)
            except Exception:
                pass


def resolve_port(requested: str) -> str:
    if requested != "auto":
        return requested
    for pattern in PORT_GLOBS:
        candidates = sorted(glob.glob(pattern))
        if candidates:
            return candidates[0]
    raise RuntimeError("no ESP32 serial device found")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="auto")
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--tare", action="store_true")
    parser.add_argument("--hardware-ready", action="store_true")
    args = parser.parse_args()
    if not args.hardware_ready:
        raise SystemExit("Refusing serial access without --hardware-ready")
    try:
        import serial
    except ModuleNotFoundError as exc:
        raise SystemExit("pyserial is required on the Raspberry Pi") from exc
    with serial.Serial(resolve_port(args.port), args.baud, timeout=0.05) as device:
        # Opening CP2102 may reset the ESP32. Do not send safety commands into
        # the bootloader/startup window and mistake the missing ACK for firmware drift.
        time.sleep(2.0)
        device.reset_input_buffer()
        try:
            relay_stream(device, sys.stdout, tare=args.tare)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
