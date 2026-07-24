from __future__ import annotations

from argparse import Namespace
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "v3"))

from collect_direct_pwm import collect, validate_firmware_metadata  # noqa: E402


VALID_METADATA = [
    "V3_META,firmware=cartpole_direct_pwm_v3_v7_priority_serial,schema=2,"
    "pwm_bits=10,pwm_hw_max=1023,pwm_right=910,pwm_left=-910,dead_right=198,dead_left=-170,"
    "cart_soft_limit_counts=12000,cart_hard_limit_counts=13200",
    "V3_META,control_hz=500,policy_hz=50,zero_mode=coast,motor_sign=1,cart_sign=1,pole_sign=1",
    "V3_ACK,actuator_test=1",
    "V3_ACK,fault=0",
]


class RecordingSerial:
    def __init__(self, lines: list[str] | None = None) -> None:
        self.commands: list[str] = []
        self.lines = list(VALID_METADATA if lines is None else lines)

    def __enter__(self) -> "RecordingSerial":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def write(self, payload: bytes) -> None:
        self.commands.append(payload.decode("ascii").strip())

    def flush(self) -> None:
        return None

    def readline(self) -> bytes:
        if self.lines:
            return (self.lines.pop(0) + "\n").encode("ascii")
        return b""


class FailingSerial(RecordingSerial):
    def write(self, payload: bytes) -> None:
        command = payload.decode("ascii").strip()
        if command == "ENABLE":
            self.commands.append(command)
            raise RuntimeError("injected serial failure")
        super().write(payload)


def test_zero_only_commissioning_never_sends_nonzero_pwm_and_disarms(tmp_path: Path) -> None:
    port = RecordingSerial()
    args = Namespace(
        port="fake",
        output=tmp_path / "commission.log",
        kind="policy50",
        run_id=1,
        seed=3,
        duration_s=1.0,
        baud=1_000_000,
        i_understand_motion_risk=False,
        dry_run_zero_only=True,
    )

    collect(args, serial_factory=lambda *_args, **_kwargs: port, sleep=lambda _seconds: None)

    pwm_commands = [command for command in port.commands if command.startswith("PWM,")]
    assert pwm_commands
    assert all(command.rsplit(",", 1)[-1] == "0" for command in pwm_commands)
    assert port.commands.index("ACTUATOR_TEST,1") < port.commands.index("CLEAR_FAULT")
    assert port.commands.index("CLEAR_FAULT") < port.commands.index("RAW_LOG,1")
    assert "ENABLE" not in port.commands
    assert port.commands[-3:] == ["STOP", "RAW_LOG,0", "ACTUATOR_TEST,0"]


def test_collector_waits_for_esp32_boot_before_first_command(tmp_path: Path) -> None:
    events: list[tuple[str, float | str]] = []

    class BootRecordingSerial(RecordingSerial):
        def write(self, payload: bytes) -> None:
            command = payload.decode("ascii").strip()
            events.append(("command", command))
            super().write(payload)

    port = BootRecordingSerial()
    args = Namespace(
        port="fake",
        output=tmp_path / "boot-wait.log",
        kind="policy50",
        run_id=10,
        seed=3,
        duration_s=1.0,
        baud=1_000_000,
        i_understand_motion_risk=False,
        dry_run_zero_only=True,
    )

    def record_sleep(seconds: float) -> None:
        events.append(("sleep", seconds))

    collect(args, serial_factory=lambda *_args, **_kwargs: port, sleep=record_sleep)

    first_command_index = next(index for index, event in enumerate(events) if event[0] == "command")
    assert any(
        event[0] == "sleep" and float(event[1]) >= 2.0
        for event in events[:first_command_index]
    )


def test_failed_motion_run_disarms_and_does_not_publish_partial_log(tmp_path: Path) -> None:
    port = FailingSerial()
    output = tmp_path / "failed.log"
    args = Namespace(
        port="fake",
        output=output,
        kind="policy50",
        run_id=2,
        seed=4,
        duration_s=1.0,
        baud=1_000_000,
        i_understand_motion_risk=True,
        dry_run_zero_only=False,
    )

    try:
        collect(args, serial_factory=lambda *_args, **_kwargs: port, sleep=lambda _seconds: None)
    except RuntimeError as error:
        assert str(error) == "injected serial failure"
    else:
        raise AssertionError("collector did not propagate the serial failure")

    assert port.commands[-3:] == ["STOP", "RAW_LOG,0", "ACTUATOR_TEST,0"]
    assert not output.exists()
    assert not list(tmp_path.glob("*.partial"))


def test_motion_requires_the_exact_v3_firmware_and_timing_contract() -> None:
    validate_firmware_metadata(VALID_METADATA)

    valid_then_corrupted_duplicate = [
        *VALID_METADATA,
        "V3_META,firmware=c_max=1023,pwm_right=910",
    ]
    validate_firmware_metadata(valid_then_corrupted_duplicate)

    wrong_rate = [
        line.replace("control_hz=500", "control_hz=250")
        for line in VALID_METADATA
    ]
    try:
        validate_firmware_metadata(wrong_rate)
    except ValueError as error:
        assert "control_hz" in str(error)
    else:
        raise AssertionError("collector accepted the wrong firmware control rate")

    unsafe_rail_fallback = [
        line.replace("cart_soft_limit_counts=12000", "cart_soft_limit_counts=8400")
        for line in VALID_METADATA
    ]
    try:
        validate_firmware_metadata(unsafe_rail_fallback)
    except ValueError as error:
        assert "cart_soft_limit_counts" in str(error)
    else:
        raise AssertionError("collector accepted the old unsafe rail fallback")


def test_motion_run_checks_metadata_before_enable(tmp_path: Path) -> None:
    port = RecordingSerial([
        "V3_META,firmware=cartpole_direct_pwm_v3_v7_priority_serial,schema=2,"
        "pwm_bits=10,pwm_hw_max=1023,pwm_right=910,pwm_left=-910,"
        "cart_soft_limit_counts=12000,cart_hard_limit_counts=13200",
        "V3_META,control_hz=250,policy_hz=50,zero_mode=coast",
    ])
    args = Namespace(
        port="fake",
        output=tmp_path / "wrong-firmware.log",
        kind="policy50",
        run_id=3,
        seed=5,
        duration_s=0.0,
        baud=1_000_000,
        i_understand_motion_risk=True,
        dry_run_zero_only=False,
    )

    try:
        collect(args, serial_factory=lambda *_args, **_kwargs: port, sleep=lambda _seconds: None)
    except ValueError as error:
        assert "control_hz" in str(error)
    else:
        raise AssertionError("collector moved past invalid firmware metadata")

    assert "ENABLE" not in port.commands
    assert port.commands[-3:] == ["STOP", "RAW_LOG,0", "ACTUATOR_TEST,0"]
