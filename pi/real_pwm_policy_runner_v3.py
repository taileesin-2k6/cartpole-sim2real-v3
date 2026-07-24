#!/usr/bin/env python3
"""Guarded Raspberry Pi runner for the V3 direct-PWM cartpole policy.

Firmware contract:
  PWM,<sequence_id>,<signed_pwm>

Positive signed PWM is the project logical convention: cart moves right.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import glob
import json
from pathlib import Path
import queue
import select
import sys
import termios
import threading
import time
import tty

import serial

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pi.pi_policy_server import PolicyRuntime  # noqa: E402


PWM_HW_SCALE = 1023.0


@dataclass
class V3State:
    esp_time_us: int
    sequence_id: int
    cart_count: int
    cart_pos_m: float
    cart_vel_m_s: float
    pole_angle_rad: float
    pole_vel_rad_s: float
    pwm_applied: int
    enabled: int
    hard_fault: int

    @property
    def pole_angle_deg(self) -> float:
        return self.pole_angle_rad * 180.0 / 3.141592653589793


def resolve_port(port: str) -> str:
    if port != "auto":
        return port
    candidates: list[str] = []
    for pattern in ("/dev/serial/by-id/*", "/dev/ttyUSB*", "/dev/ttyACM*"):
        candidates.extend(sorted(glob.glob(pattern)))
    if not candidates:
        raise SystemExit("No ESP32 serial device found.")
    return candidates[0]


def parse_state(line: str) -> V3State | None:
    try:
        parts = next(csv.reader([line]))
    except csv.Error:
        return None
    if len(parts) != 11 or parts[0] != "STATE":
        return None
    try:
        state = V3State(
            esp_time_us=int(parts[1]),
            sequence_id=int(parts[2]),
            cart_count=int(parts[3]),
            cart_pos_m=float(parts[4]),
            cart_vel_m_s=float(parts[5]),
            pole_angle_rad=float(parts[6]),
            pole_vel_rad_s=float(parts[7]),
            pwm_applied=int(parts[8]),
            enabled=int(parts[9]),
            hard_fault=int(parts[10]),
        )
    except ValueError:
        return None
    if abs(state.cart_pos_m) > 1.0 or abs(state.cart_vel_m_s) > 10.0:
        return None
    if abs(state.pole_angle_rad) > 3.5 or abs(state.pole_vel_rad_s) > 100.0:
        return None
    return state


def send_line(device: serial.Serial, command: str) -> None:
    device.write((command.strip() + "\n").encode("utf-8"))
    device.flush()


def log_event(handle, event: dict) -> None:
    if handle is None:
        return
    row = {
        "pi_time_s": time.monotonic(),
        **event,
    }
    handle.write(json.dumps(row, sort_keys=True) + "\n")
    # RAW arrives at 500 Hz. Flushing every RAW record can stop the Pi reader
    # long enough to fill the USB-UART TX path and delay STATE telemetry.
    # state/policy rows below still flush at 50 Hz, carrying pending RAW rows.
    if event.get("event") != "esp_raw":
        handle.flush()


def send_logged(device: serial.Serial, command: str, log_handle, *, phase: str) -> None:
    command = command.strip()
    log_event(log_handle, {"event": "pi_tx", "phase": phase, "command": command})
    send_line(device, command)


def read_key() -> str | None:
    readable, _, _ = select.select([sys.stdin], [], [], 0.0)
    if not readable:
        return None
    return sys.stdin.read(1)


class SerialLineReader:
    """Continuously drain USB serial so inference/logging cannot overflow RX."""

    def __init__(self, device, *, capacity: int = 8192) -> None:
        self.device = device
        self.lines: queue.Queue[tuple[float, str]] = queue.Queue(maxsize=capacity)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="esp32-serial-reader", daemon=True)
        self.dropped_lines = 0

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=1.0)

    def _run(self) -> None:
        while not self.stop_event.is_set():
            try:
                raw = self.device.readline()
            except (OSError, serial.SerialException):
                return
            if not raw:
                continue
            item = (time.monotonic(), raw.decode("utf-8", errors="replace").strip())
            try:
                self.lines.put_nowait(item)
            except queue.Full:
                # Preserve current telemetry rather than blocking the UART reader.
                try:
                    self.lines.get_nowait()
                except queue.Empty:
                    pass
                self.dropped_lines += 1
                self.lines.put_nowait(item)

    def get(self, timeout_s: float) -> tuple[float, str] | None:
        try:
            return self.lines.get(timeout=max(0.0, timeout_s))
        except queue.Empty:
            return None


def read_until_state(reader: SerialLineReader, timeout_s: float) -> tuple[V3State | None, list[tuple[float, str]]]:
    deadline = time.monotonic() + timeout_s
    side_lines: list[tuple[float, str]] = []
    latest_state: V3State | None = None
    while time.monotonic() < deadline:
        item = reader.get(deadline - time.monotonic())
        if item is None:
            break
        receive_s, line = item
        state = parse_state(line)
        if state is not None:
            latest_state = state
        elif line:
            side_lines.append((receive_s, line))
        if latest_state is not None and reader.lines.empty():
            return latest_state, side_lines
    return latest_state, side_lines


def parse_raw_line(line: str) -> dict | None:
    parts = line.split(",")
    if len(parts) != 20 or parts[0] != "RAW":
        return None
    names = (
        "run_id", "sample_us", "sequence_id", "rx_us", "write_us",
        "pwm_command", "pwm_applied", "driver_pwm", "cart_count", "cart_pos_m",
        "cart_vel_m_s", "pole_count", "pole_angle_rad", "pole_vel_rad_s",
        "enabled", "soft_override", "hard_fault", "loop_count", "dropped_samples",
    )
    ints = {
        "run_id", "sample_us", "sequence_id", "rx_us", "write_us",
        "pwm_command", "pwm_applied", "driver_pwm", "cart_count",
        "pole_count", "enabled", "soft_override", "hard_fault",
        "loop_count", "dropped_samples",
    }
    parsed: dict[str, int | float] = {}
    try:
        for name, value in zip(names, parts[1:]):
            parsed[name] = int(value) if name in ints else float(value)
    except ValueError:
        return None
    return parsed


def log_side_lines(log_handle, side_lines: list[tuple[float, str]], *, phase: str) -> None:
    for receive_s, line in side_lines:
        event = "esp_raw" if line.startswith("RAW,") else "esp_line"
        payload: dict = {
            "event": event,
            "phase": phase,
            "line": line,
            "pi_receive_s": receive_s,
            "line_kind": line.split(",", 1)[0],
        }
        raw = parse_raw_line(line)
        if raw is not None:
            payload.update(raw)
            payload["policy_pwm"] = raw["pwm_command"]
            payload["esp_pwm"] = raw["pwm_applied"]
        log_event(log_handle, payload)


def obs_from_state(policy: PolicyRuntime, state: V3State, args: argparse.Namespace):
    values = {
        "cart_pos_m": -state.cart_pos_m if args.invert_cart_sign else state.cart_pos_m,
        "pole_angle_rad": -state.pole_angle_rad if args.invert_pole_sign else state.pole_angle_rad,
        "cart_vel_m_s": -state.cart_vel_m_s if args.invert_cart_vel_sign else state.cart_vel_m_s,
        "pole_vel_rad_s": -state.pole_vel_rad_s if args.invert_pole_vel_sign else state.pole_vel_rad_s,
        "last_pwm_applied_duty": state.pwm_applied / PWM_HW_SCALE,
        # Backward-compatible names used by older velocity artifacts.
        "last_target_velocity_m_s": 0.0,
    }
    return policy.np.asarray([[values.get(name, 0.0) for name in policy.obs_order]], dtype=policy.np.float32)


def infer_pwm(policy: PolicyRuntime, state: V3State, args: argparse.Namespace) -> tuple[float, int]:
    action_raw = float(policy._infer_batch(obs_from_state(policy, state, args)).reshape(-1)[0])
    action = max(-1.0, min(1.0, action_raw))
    pwm = int(round(action * float(args.pwm_scale)))
    pwm = max(-args.max_abs_pwm, min(args.max_abs_pwm, pwm))
    if args.invert_action_sign:
        pwm = -pwm
    return action_raw, pwm


def print_status(prefix: str, state: V3State, *, action_raw: float | None = None, pwm_cmd: int | None = None) -> None:
    action_text = "" if action_raw is None else f" action_raw={action_raw:+.3f}"
    pwm_text = "" if pwm_cmd is None else f" policy_pwm={pwm_cmd:+d}"
    print(
        f"{prefix} cart={state.cart_pos_m:+.4f}m count={state.cart_count:+6d} "
        f"vel={state.cart_vel_m_s:+.3f} pole={state.pole_angle_deg:+.2f}deg "
        f"pvel={state.pole_vel_rad_s:+.3f} esp_pwm={state.pwm_applied:+d} "
        f"enabled={state.enabled} fault={state.hard_fault}{action_text}{pwm_text}",
        flush=True,
    )


def print_fail_banner(fail_class: str, state: V3State, *, limit: float) -> None:
    if fail_class == "cart_out":
        print(
            f"CART OUT: cart={state.cart_pos_m:+.4f}m limit=+/-{limit:.3f}m "
            f"pole={state.pole_angle_deg:+.2f}deg vel={state.cart_vel_m_s:+.3f} "
            f"pvel={state.pole_vel_rad_s:+.3f} esp_pwm={state.pwm_applied:+d}",
            flush=True,
        )
    elif fail_class == "pole_out":
        print(
            f"POLE OUT: pole={state.pole_angle_deg:+.2f}deg limit=+/-{limit:.1f}deg "
            f"cart={state.cart_pos_m:+.4f}m vel={state.cart_vel_m_s:+.3f} "
            f"pvel={state.pole_vel_rad_s:+.3f} esp_pwm={state.pwm_applied:+d}",
            flush=True,
        )


def log_row(handle, *, state: V3State, t_s: float, seq: int, action_raw: float | None, pwm_cmd: int | None, policy_frame: bool, phase: str = "run") -> None:
    if handle is None:
        return
    handle.write(
        json.dumps(
            {
                "event": "state_policy_frame" if policy_frame else "state",
                "phase": phase,
                "t_s": t_s,
                "policy_frame": policy_frame,
                "pi_sequence_id": seq,
                "esp_sequence_id": state.sequence_id,
                "esp_time_us": state.esp_time_us,
                "action_raw": action_raw,
                "pwm_command": pwm_cmd,
                "pwm_applied": state.pwm_applied,
                "policy_pwm": pwm_cmd,
                "esp_pwm": state.pwm_applied,
                "cart_count": state.cart_count,
                "cart_pos_m": state.cart_pos_m,
                "cart_vel_m_s": state.cart_vel_m_s,
                "pole_angle_rad": state.pole_angle_rad,
                "pole_angle_deg": state.pole_angle_deg,
                "pole_vel_rad_s": state.pole_vel_rad_s,
                "enabled": state.enabled,
                "hard_fault": state.hard_fault,
            },
            sort_keys=True,
        )
        + "\n"
    )
    handle.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="auto")
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--duration-s", type=float, default=5.0)
    parser.add_argument("--rate-hz", type=float, default=50.0)
    parser.add_argument("--telemetry-timeout-s", type=float, default=0.08)
    parser.add_argument("--telemetry-miss-limit", type=int, default=2)
    parser.add_argument("--pwm-scale", type=int, default=910)
    parser.add_argument("--max-abs-pwm", type=int, default=350)
    parser.add_argument("--start-angle-deg", type=float, default=5.0)
    parser.add_argument("--kill-angle-deg", type=float, default=30.0)
    parser.add_argument("--cart-limit-m", type=float, default=0.18)
    parser.add_argument("--warmup-iters", type=int, default=200)
    parser.add_argument("--arm", action="store_true")
    parser.add_argument("--manual-enable-key", action="store_true")
    parser.add_argument("--align-print-period-s", type=float, default=0.1)
    parser.add_argument("--probe-policy-s", type=float, default=0.0)
    parser.add_argument("--raw-log", action="store_true", help="Ask ESP32 to stream 500 Hz RAW samples too.")
    parser.add_argument("--log-file", default="")
    parser.add_argument("--invert-cart-sign", action="store_true")
    parser.add_argument("--invert-pole-sign", action="store_true")
    parser.add_argument("--invert-cart-vel-sign", action="store_true")
    parser.add_argument("--invert-pole-vel-sign", action="store_true")
    parser.add_argument("--invert-action-sign", action="store_true")
    args = parser.parse_args()

    args.port = resolve_port(args.port)
    policy = PolicyRuntime(args.artifact.resolve(), args.warmup_iters, 1.0e-4)
    contract = policy.contract
    if contract.get("action_contract") != "direct_signed_pwm":
        raise SystemExit(f"Artifact is not a V3 direct PWM artifact: action_contract={contract.get('action_contract')!r}")
    print(
        "policy ready "
        + json.dumps(
            {
                "artifact": str(args.artifact.resolve()),
                "obs_order": policy.obs_order,
                "self_test": policy.self_test,
                "warmup": policy.warmup,
                "max_abs_pwm": args.max_abs_pwm,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    print("Keys: z=TARE while pole hangs down, e=ENABLE/start policy, s/q=STOP.", flush=True)

    log_handle = None
    if args.log_file:
        log_path = Path(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("w", encoding="utf-8")

    interactive = sys.stdin.isatty()
    old_term = termios.tcgetattr(sys.stdin) if interactive else None
    if interactive:
        tty.setcbreak(sys.stdin.fileno())

    stop_reason = "unknown"
    reader: SerialLineReader | None = None
    try:
        with serial.Serial(args.port, args.baud, timeout=0.01) as device:
            time.sleep(0.5)
            device.reset_input_buffer()
            reader = SerialLineReader(device)
            reader.start()
            for cmd in ("STOP", "DISABLE", "TELEMETRY,1", f"RAW_LOG,{1 if args.raw_log else 0}", "ACTUATOR_TEST,0", "META"):
                send_logged(device, cmd, log_handle, phase="startup")
                time.sleep(0.05)

            state, side = read_until_state(reader, 1.5)
            log_side_lines(log_handle, side, phase="startup")
            for _, line in side[-8:]:
                if line.startswith(("V3_META", "V3_ACK", "V3_REJECT")):
                    print(line, flush=True)
            if state is None:
                raise SystemExit("No parseable V3 STATE telemetry from ESP32.")
            print_status("preflight", state)
            log_row(log_handle, state=state, t_s=time.monotonic(), seq=0, action_raw=None, pwm_cmd=None, policy_frame=False, phase="preflight")

            if args.probe_policy_s > 0.0:
                policy.reset()
                deadline = time.monotonic() + args.probe_policy_s
                last_print = 0.0
                while time.monotonic() < deadline:
                    key = read_key() if interactive else None
                    if key in {"q", "s", "\x03"}:
                        stop_reason = "probe_keyboard_stop"
                        return 0
                    if key == "z":
                        send_logged(device, "TARE", log_handle, phase="probe")
                        policy.reset()
                        print(">>> TARE", flush=True)
                    state, side = read_until_state(reader, args.telemetry_timeout_s)
                    log_side_lines(log_handle, side, phase="probe")
                    if state is None:
                        continue
                    action_raw, pwm_cmd = infer_pwm(policy, state, args)
                    log_row(log_handle, state=state, t_s=time.monotonic(), seq=0, action_raw=action_raw, pwm_cmd=pwm_cmd, policy_frame=False, phase="probe")
                    if time.monotonic() - last_print >= 0.1:
                        print_status("probe", state, action_raw=action_raw, pwm_cmd=pwm_cmd)
                        last_print = time.monotonic()
                stop_reason = "probe_done"
                return 0

            if args.manual_enable_key:
                print("Waiting for key: z tare while hanging, then lift upright and press e to arm.", flush=True)
                print("Align preview: motor is disabled; policy_pwm is only a preview until you press e.", flush=True)
                last_align_print = 0.0
                while True:
                    key = read_key() if interactive else None
                    if key in {"q", "s", "\x03"}:
                        stop_reason = "keyboard_stop_before_arm"
                        return 0
                    if key == "z":
                        send_logged(device, "TARE", log_handle, phase="align")
                        send_logged(device, "CLEAR_FAULT", log_handle, phase="align")
                        policy.reset()
                        print(">>> TARE + CLEAR_FAULT", flush=True)
                    elif key == "e":
                        state, side = read_until_state(reader, 0.2)
                        log_side_lines(log_handle, side, phase="arm")
                        if state is None:
                            continue
                        if abs(state.cart_pos_m) > args.cart_limit_m:
                            print_status("refuse_cart_limit", state)
                            continue
                        if abs(state.pole_angle_deg) > args.start_angle_deg:
                            print_status("refuse_angle", state)
                            continue
                        send_logged(device, "CLEAR_FAULT", log_handle, phase="arm")
                        time.sleep(0.03)
                        send_logged(device, "ENABLE", log_handle, phase="arm")
                        policy.reset()
                        print(">>> CLEAR_FAULT + ENABLE; starting policy PWM loop", flush=True)
                        break
                    state, side = read_until_state(reader, 0.05)
                    log_side_lines(log_handle, side, phase="align")
                    if state is not None:
                        now = time.monotonic()
                        if now - last_align_print >= args.align_print_period_s:
                            action_raw, pwm_cmd = infer_pwm(policy, state, args)
                            print_status("align", state, action_raw=action_raw, pwm_cmd=pwm_cmd)
                            log_row(log_handle, state=state, t_s=now, seq=0, action_raw=action_raw, pwm_cmd=pwm_cmd, policy_frame=False, phase="align")
                            last_align_print = now
            elif args.arm:
                if abs(state.cart_pos_m) > args.cart_limit_m or abs(state.pole_angle_deg) > args.start_angle_deg:
                    raise SystemExit("Refusing to arm: cart/pole outside start window. Use --manual-enable-key.")
                send_logged(device, "CLEAR_FAULT", log_handle, phase="arm")
                time.sleep(0.03)
                send_logged(device, "ENABLE", log_handle, phase="arm")
                policy.reset()
            else:
                print("Dry run only: use --arm --manual-enable-key to drive motor.", flush=True)
                return 0

            sequence = 1
            period_s = 1.0 / args.rate_hz
            deadline = time.monotonic() + args.duration_s
            next_tick = time.monotonic()
            misses = 0
            valid_frames = 0
            last_status = 0.0
            while time.monotonic() < deadline:
                key = read_key() if interactive else None
                if key in {"q", "s", "\x03"}:
                    stop_reason = "keyboard_stop"
                    break
                now = time.monotonic()
                if now < next_tick:
                    time.sleep(min(0.001, next_tick - now))
                    continue
                next_tick += period_s
                state, side = read_until_state(reader, args.telemetry_timeout_s)
                log_side_lines(log_handle, side, phase="run")
                if state is None:
                    misses += 1
                    if misses >= args.telemetry_miss_limit:
                        stop_reason = "telemetry_timeout"
                        break
                    continue
                misses = 0
                if state.hard_fault:
                    stop_reason = "hard_fault"
                    print_status("fault", state)
                    log_row(log_handle, state=state, t_s=time.monotonic(), seq=sequence, action_raw=None, pwm_cmd=None, policy_frame=False, phase="fault")
                    break
                if abs(state.cart_pos_m) >= args.cart_limit_m:
                    stop_reason = "cart_limit"
                    print_fail_banner("cart_out", state, limit=args.cart_limit_m)
                    print_status("cart_limit", state)
                    log_row(log_handle, state=state, t_s=time.monotonic(), seq=sequence, action_raw=None, pwm_cmd=None, policy_frame=False, phase="cart_limit")
                    log_event(log_handle, {"event": "fail_class", "fail_class": "cart_out", "reason": stop_reason, "limit_m": args.cart_limit_m})
                    break
                if abs(state.pole_angle_deg) >= args.kill_angle_deg:
                    stop_reason = "pole_angle_limit"
                    print_fail_banner("pole_out", state, limit=args.kill_angle_deg)
                    print_status("pole_limit", state)
                    log_row(log_handle, state=state, t_s=time.monotonic(), seq=sequence, action_raw=None, pwm_cmd=None, policy_frame=False, phase="pole_limit")
                    log_event(log_handle, {"event": "fail_class", "fail_class": "pole_out", "reason": stop_reason, "limit_deg": args.kill_angle_deg})
                    break
                action_raw, pwm_cmd = infer_pwm(policy, state, args)
                send_logged(device, f"PWM,{sequence},{pwm_cmd}", log_handle, phase="run")
                valid_frames += 1
                log_row(log_handle, state=state, t_s=time.monotonic(), seq=sequence, action_raw=action_raw, pwm_cmd=pwm_cmd, policy_frame=True)
                sequence += 1
                if time.monotonic() - last_status >= 0.1:
                    print_status("run", state, action_raw=action_raw, pwm_cmd=pwm_cmd)
                    last_status = time.monotonic()
            else:
                stop_reason = "duration_complete"
            print(f"STOP reason={stop_reason} valid_frames={valid_frames}", flush=True)
            log_event(log_handle, {"event": "stop_reason", "reason": stop_reason, "valid_frames": valid_frames})
            send_logged(device, "PWM,4294967294,0", log_handle, phase="stop")
            send_logged(device, "STOP", log_handle, phase="stop")
            send_logged(device, "DISABLE", log_handle, phase="stop")
            return 0
    finally:
        if reader is not None:
            reader.close()
        if log_handle is not None:
            log_handle.close()
        if interactive and old_term is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_term)


if __name__ == "__main__":
    raise SystemExit(main())
