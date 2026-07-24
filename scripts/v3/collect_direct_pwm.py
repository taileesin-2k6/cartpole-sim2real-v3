#!/usr/bin/env python3
"""Run one guarded direct-PWM experiment and save the untouched ESP32 stream."""

from __future__ import annotations

import argparse
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable

from pwm_test_sequences import build_sequence


EXPECTED_METADATA = {
    "firmware": "cartpole_direct_pwm_v3_v7_priority_serial",
    "schema": "2",
    "pwm_bits": "10",
    "pwm_hw_max": "1023",
    "pwm_right": "910",
    "pwm_left": "-910",
    "cart_soft_limit_counts": "12000",
    "cart_hard_limit_counts": "13200",
    "control_hz": "500",
    "policy_hz": "50",
    "zero_mode": "coast",
}

ESP32_BOOT_SETTLE_S = 2.0


def validate_firmware_metadata(lines: list[str]) -> dict[str, str]:
    observed: dict[str, set[str]] = {}
    for line in lines:
        if not line.startswith("V3_META,"):
            continue
        for field in line.split(",")[1:]:
            if "=" in field:
                key, value = field.split("=", 1)
                observed.setdefault(key, set()).add(value)
    for key, expected in EXPECTED_METADATA.items():
        actual = observed.get(key, set())
        if expected not in actual:
            raise ValueError(f"V3 firmware metadata {key} mismatch: {sorted(actual)!r} does not contain {expected!r}")
    return dict(EXPECTED_METADATA)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, help="ESP32 serial port")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--kind",
        choices=("motion-smoke", "deadzone", "random", "reversal", "coast", "policy50"),
        required=True,
    )
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--duration-s", type=float, default=8.0)
    parser.add_argument("--smoke-pulse-ms", type=int, choices=(20, 40), default=20)
    parser.add_argument("--max-abs-pwm", type=int, choices=range(1, 911))
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--i-understand-motion-risk", action="store_true")
    parser.add_argument(
        "--dry-run-zero-only",
        action="store_true",
        help="Commission serial/logging with PWM fixed at zero; never enables motion output",
    )
    return parser.parse_args()


def send(port: Any, command: str) -> None:
    port.write((command + "\n").encode("ascii"))
    port.flush()


def _serial_factory(*args: Any, **kwargs: Any) -> Any:
    import serial

    return serial.Serial(*args, **kwargs)


def collect(
    args: argparse.Namespace,
    *,
    serial_factory: Callable[..., Any] = _serial_factory,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    if not args.dry_run_zero_only and not args.i_understand_motion_risk:
        raise SystemExit("Refusing to move hardware without --i-understand-motion-risk")

    segments = [] if args.dry_run_zero_only else build_sequence(
        args.kind,
        seed=args.seed,
        duration_s=args.duration_s,
        motion_smoke_pulse_ms=getattr(args, "smoke_pulse_ms", 20),
        max_abs_pwm=getattr(args, "max_abs_pwm", None),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lines: queue.Queue[str] = queue.Queue()
    metadata_lines: list[str] = []
    received_lines: list[str] = []
    stop_reader = threading.Event()

    partial_output = args.output.with_name(args.output.name + ".partial")
    partial_output.unlink(missing_ok=True)
    try:
        with serial_factory(args.port, args.baud, timeout=0.05) as port, partial_output.open("w", encoding="utf-8") as out:
            # Opening the CP2102 may reset the ESP32. Commands sent during boot are
            # silently lost, so wait before clearing boot text and requesting META.
            sleep(ESP32_BOOT_SETTLE_S)
            if hasattr(port, "reset_input_buffer"):
                port.reset_input_buffer()

            def reader() -> None:
                while not stop_reader.is_set():
                    raw = port.readline()
                    if raw:
                        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                        received_lines.append(line)
                        if line.startswith("V3_META,"):
                            metadata_lines.append(line)
                        lines.put(line)

            thread = threading.Thread(target=reader, daemon=True)
            thread.start()

            def drain() -> None:
                while True:
                    try:
                        line = lines.get_nowait()
                    except queue.Empty:
                        return
                    out.write(line + "\n")

            def await_line(expected: str, timeout_s: float = 1.0) -> None:
                deadline = time.monotonic() + timeout_s
                while time.monotonic() < deadline:
                    if expected in received_lines:
                        return
                    sleep(0.01)
                raise RuntimeError(f"Timed out waiting for ESP32 reply: {expected}")

            try:
                send(port, "STOP")
                send(port, "META")
                metadata_deadline = time.monotonic() + 1.0
                while time.monotonic() < metadata_deadline:
                    if all(any(f"{key}=" in line for line in metadata_lines) for key in EXPECTED_METADATA):
                        break
                    sleep(0.01)
                validate_firmware_metadata(metadata_lines)
                send(port, "ACTUATOR_TEST,1")
                await_line("V3_ACK,actuator_test=1")
                send(port, "CLEAR_FAULT")
                await_line("V3_ACK,fault=0")
                send(port, f"RUN,{args.run_id}")
                send(port, "TELEMETRY,1")
                send(port, "RAW_LOG,1")
                if not args.dry_run_zero_only:
                    send(port, "ENABLE")
                    await_line("V3_ACK,enabled=1")
                sleep(0.25)
                sequence_id = 0
                if args.dry_run_zero_only:
                    sequence_id = 1
                    send(port, "PWM,1,0")
                    drain()
                else:
                    for segment in segments:
                        sequence_id += 1
                        send(port, f"PWM,{sequence_id},{segment.pwm}")
                        deadline = time.monotonic() + segment.duration_ms / 1000.0
                        while time.monotonic() < deadline:
                            drain()
                            sleep(0.001)
                send(port, f"PWM,{sequence_id + 1},0")
                sleep(0.3)
            finally:
                send(port, "STOP")
                send(port, "RAW_LOG,0")
                send(port, "ACTUATOR_TEST,0")
                stop_reader.set()
                thread.join(timeout=1.0)
                drain()
                out.flush()
        partial_output.replace(args.output)
    except BaseException:
        partial_output.unlink(missing_ok=True)
        raise


def main() -> int:
    args = parse_args()
    collect(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
