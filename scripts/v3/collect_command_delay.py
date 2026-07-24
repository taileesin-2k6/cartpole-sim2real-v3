#!/usr/bin/env python3
"""Collect Pi-send to ESP32-first-PWM-write timing for Cartpole V3."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import queue
import random
import re
import sys
import threading
import time

from command_delay import parse_sync_reply, write_sync_command


ACK_RE = re.compile(
    r"^V3_ACK,sequence_id=(\d+),pwm=(-?\d+),rx_us=(\d+),marker_us=(\d+),marker_count=(\d+)$"
)
EXPECTED_FIRMWARE = "cartpole_direct_pwm_v3_v7_priority_serial"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Prefer /dev/serial/by-id/... on the Pi")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--transitions", type=int, default=120)
    parser.add_argument("--pattern", default="0,100,0,-80,0")
    parser.add_argument("--interval-ms", type=float, default=20.0)
    parser.add_argument("--jitter-ms", type=float, default=1.8)
    parser.add_argument("--sync-samples", type=int, default=40)
    parser.add_argument("--sync-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=2302)
    parser.add_argument("--timeout-stress-every", type=int, default=0)
    parser.add_argument("--timeout-stress-pause-ms", type=float, default=125.0)
    parser.add_argument("--gpio-marker-chip", default="", help="For example /dev/gpiochip0")
    parser.add_argument("--gpio-marker-line", type=int, default=17)
    parser.add_argument("--run-id", type=int, default=int(time.time()))
    parser.add_argument("--dry-run-zero-only", action="store_true")
    parser.add_argument("--hardware-ready", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.transitions < 1:
        raise SystemExit("--transitions must be positive")
    if args.sync_samples < 10:
        raise SystemExit("--sync-samples must be at least 10")
    if args.jitter_ms < 0 or args.jitter_ms >= args.interval_ms:
        raise SystemExit("--jitter-ms must be in [0, interval-ms)")
    if args.timeout_stress_every < 0 or args.timeout_stress_pause_ms < 0:
        raise SystemExit("timeout stress arguments cannot be negative")
    try:
        pattern = [int(value) for value in args.pattern.split(",")]
    except ValueError as exc:
        raise SystemExit("--pattern must be comma-separated signed integers") from exc
    if not pattern or any(abs(value) > 910 for value in pattern):
        raise SystemExit("pattern values must be within -910..910")
    if args.dry_run_zero_only:
        pattern = [0]
    elif not args.hardware_ready:
        raise SystemExit(
            "Refusing PWM campaign: center cart, clear rail, verify E-stop/power, "
            "then pass --hardware-ready"
        )

    try:
        import serial
    except ModuleNotFoundError as exc:
        raise SystemExit("pyserial is required on the Raspberry Pi") from exc

    gpio_request = None
    gpio_value = None
    if args.gpio_marker_chip:
        try:
            import gpiod
        except ModuleNotFoundError as exc:
            raise SystemExit("python gpiod is required for --gpio-marker-chip") from exc
        gpio_value = gpiod.line.Value
        gpio_request = gpiod.request_lines(
            args.gpio_marker_chip,
            consumer="cartpole-v3-command-delay",
            config={args.gpio_marker_line: gpiod.LineSettings(
                direction=gpiod.line.Direction.OUTPUT,
                output_value=gpiod.line.Value.INACTIVE,
            )},
        )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    serial_path = args.output_dir / "serial.log"
    received: queue.Queue[tuple[int, str]] = queue.Queue()
    stop_reader = threading.Event()
    host_rows: list[dict[str, object]] = []
    sync_rows: list[dict[str, object]] = []
    metadata: list[str] = []
    rng = random.Random(args.seed)

    with serial.Serial(args.port, args.baud, timeout=0.02, write_timeout=0.2) as device, \
            serial_path.open("w", encoding="utf-8", buffering=1) as serial_log:
        device.reset_input_buffer()

        def reader() -> None:
            while not stop_reader.is_set():
                raw = device.readline()
                if not raw:
                    continue
                receive_ns = time.monotonic_ns()
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                serial_log.write(line + "\n")
                received.put((receive_ns, line))

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()

        def send(command: str, *, mark: bool = False) -> tuple[int, int]:
            payload = (command + "\n").encode("ascii")
            if mark and gpio_request is not None:
                gpio_request.set_value(args.gpio_marker_line, gpio_value.ACTIVE)
            send_ns = time.monotonic_ns()
            try:
                device.write(payload)
                write_return_ns = time.monotonic_ns()
            finally:
                if mark and gpio_request is not None:
                    gpio_request.set_value(args.gpio_marker_line, gpio_value.INACTIVE)
            return send_ns, write_return_ns

        def await_line(predicate, timeout_s: float = 1.0) -> tuple[int, str]:
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                try:
                    item = received.get(timeout=min(0.05, deadline - time.monotonic()))
                except queue.Empty:
                    continue
                if predicate(item[1]):
                    return item
            raise RuntimeError("timed out waiting for ESP32 reply")

        sync_id = 0

        def collect_sync(count: int) -> None:
            nonlocal sync_id
            for _ in range(count):
                sync_id += 1
                send_event = write_sync_command(device, sync_id)
                receive_ns, line = await_line(
                    lambda value: value.startswith(f"V3_SYNC_REPLY,sync_id={sync_id},")
                )
                reply = parse_sync_reply(line)
                host_receive_us = receive_ns // 1000
                esp_processing_us = (reply.esp_tx_us - reply.esp_rx_us) & 0xFFFFFFFF
                rtt_us = host_receive_us - reply.host_send_us - esp_processing_us
                offset_us = (
                    reply.host_send_us + host_receive_us
                    - reply.esp_rx_us - reply.esp_tx_us
                ) / 2.0
                sync_rows.append({
                    "sync_id": sync_id,
                    "host_send_ns": send_event.host_send_ns,
                    "esp_rx_us": reply.esp_rx_us,
                    "esp_tx_us": reply.esp_tx_us,
                    "host_receive_ns": receive_ns,
                    "rtt_us": rtt_us,
                    "estimated_offset_us": offset_us,
                })
                time.sleep(0.004)

        try:
            for command in ("STOP", "RAW_LOG,0", "TELEMETRY,0", "META"):
                send(command)
                time.sleep(0.04)
            while True:
                try:
                    _, line = received.get_nowait()
                except queue.Empty:
                    break
                if line.startswith("V3_META,"):
                    metadata.append(line)
            if not any(f"firmware={EXPECTED_FIRMWARE}" in line for line in metadata):
                raise RuntimeError(f"expected firmware {EXPECTED_FIRMWARE}; got {metadata}")

            collect_sync(args.sync_samples)
            send(f"RUN,{args.run_id}")
            await_line(lambda value: value == f"V3_ACK,run_id={args.run_id}")
            send("RAW_LOG,1")
            await_line(lambda value: value == "V3_ACK,raw_log=1")
            send("ACTUATOR_TEST,1")
            await_line(lambda value: value == "V3_ACK,actuator_test=1")
            send("CLEAR_FAULT")
            await_line(lambda value: value == "V3_ACK,fault=0")
            if not args.dry_run_zero_only:
                send("ENABLE")
                await_line(lambda value: value == "V3_ACK,enabled=1")
            time.sleep(0.1)

            next_send = time.monotonic()
            for trial_id in range(1, args.transitions + 1):
                if args.sync_every and trial_id > 1 and (trial_id - 1) % args.sync_every == 0:
                    collect_sync(3)
                requested_pwm = pattern[(trial_id - 1) % len(pattern)]
                if args.timeout_stress_every and trial_id > 1 and (trial_id - 1) % args.timeout_stress_every == 0:
                    time.sleep(args.timeout_stress_pause_ms / 1000.0)
                    next_send = time.monotonic()
                next_send += (args.interval_ms + rng.uniform(-args.jitter_ms, args.jitter_ms)) / 1000.0
                remaining = next_send - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
                send_ns, write_return_ns = send(f"PWM,{trial_id},{requested_pwm}", mark=True)
                ack_receive_ns: int | None = None
                ack_status = "missing"
                try:
                    ack_receive_ns, ack_line = await_line(
                        lambda value: bool(ACK_RE.match(value))
                        and int(ACK_RE.match(value).group(1)) == trial_id,  # type: ignore[union-attr]
                        timeout_s=0.15,
                    )
                    ack_status = "ok" if f"pwm={requested_pwm}," in ack_line else "mismatch"
                except RuntimeError:
                    pass
                host_rows.append({
                    "run_id": args.run_id,
                    "trial_id": trial_id,
                    "sequence_id": trial_id,
                    "requested_pwm": requested_pwm,
                    "host_send_ns": send_ns,
                    "host_write_return_ns": write_return_ns,
                    "host_ack_receive_ns": ack_receive_ns or "",
                    "ack_status": ack_status,
                })

            time.sleep(0.15)
            collect_sync(args.sync_samples)
        finally:
            try:
                send("PWM,4294967294,0")
                send("STOP")
                send("RAW_LOG,0")
                send("ACTUATOR_TEST,0")
            finally:
                time.sleep(0.1)
                stop_reader.set()
                thread.join(timeout=1.0)

    if gpio_request is not None:
        gpio_request.release()

    def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
        with path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    write_csv(args.output_dir / "host_events.csv", host_rows, [
        "run_id", "trial_id", "sequence_id", "requested_pwm", "host_send_ns",
        "host_write_return_ns", "host_ack_receive_ns", "ack_status",
    ])
    write_csv(args.output_dir / "sync_events.csv", sync_rows, [
        "sync_id", "host_send_ns", "esp_rx_us", "esp_tx_us", "host_receive_ns",
        "rtt_us", "estimated_offset_us",
    ])
    summary = {
        "firmware_metadata": metadata,
        "baud": args.baud,
        "control_hz": 500,
        "command_rate_hz_nominal": 1000.0 / args.interval_ms,
        "pattern": pattern,
        "transitions": args.transitions,
        "seed": args.seed,
        "platform": sys.platform,
        "python": sys.version,
        "port": args.port,
        "dry_run_zero_only": args.dry_run_zero_only,
        "timeout_stress_every": args.timeout_stress_every,
        "timeout_stress_pause_ms": args.timeout_stress_pause_ms,
        "gpio_marker_chip": args.gpio_marker_chip,
        "gpio_marker_line": args.gpio_marker_line if args.gpio_marker_chip else None,
    }
    (args.output_dir / "campaign_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
