"""Parsing primitives for passive ESP32 v3 observation capture."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RawSample:
    run_id: int
    sample_us: int
    sequence_id: int
    rx_us: int
    write_us: int
    pwm_command: int
    pwm_applied: int
    driver_pwm: int
    cart_count: int
    cart_pos_m: float
    cart_vel_m_s: float
    pole_count: int
    pole_angle_rad: float
    pole_vel_rad_s: float
    enabled: bool
    soft_override: bool
    hard_fault: bool
    loop_count: int
    dropped_samples: int


class PassiveSafetyError(RuntimeError):
    """Raised when telemetry proves the passive-capture boundary was crossed."""


class StreamContinuityError(RuntimeError):
    """Raised before an estimator can integrate across missing/reordered RAW rows."""


class StreamContinuityGuard:
    def __init__(self) -> None:
        self._previous: RawSample | None = None

    def accept(self, sample: RawSample) -> None:
        previous = self._previous
        if previous is not None:
            if sample.run_id != previous.run_id:
                raise StreamContinuityError(f"run_id changed: {previous.run_id} -> {sample.run_id}")
            if sample.loop_count != previous.loop_count + 1:
                raise StreamContinuityError(
                    f"loop_count gap/reorder: {previous.loop_count} -> {sample.loop_count}"
                )
            if sample.dropped_samples != previous.dropped_samples:
                raise StreamContinuityError(
                    f"dropped_samples changed: {previous.dropped_samples} -> {sample.dropped_samples}"
                )
            delta_us = (sample.sample_us - previous.sample_us) & 0xFFFFFFFF
            if delta_us == 0 or delta_us >= 0x80000000:
                raise StreamContinuityError(
                    f"sample_us did not advance: {previous.sample_us} -> {sample.sample_us}"
                )
        self._previous = sample


def require_passive_sample(sample: RawSample) -> None:
    if sample.enabled or sample.pwm_applied != 0 or sample.driver_pwm != 0:
        raise PassiveSafetyError(
            f"unsafe telemetry: enabled={int(sample.enabled)}, "
            f"pwm_applied={sample.pwm_applied}, driver_pwm={sample.driver_pwm}"
        )


def parse_raw_line(line: str) -> RawSample:
    fields = line.strip().split(",")
    if len(fields) != 20 or fields[0] != "RAW":
        raise ValueError("expected current 19-field V3 RAW row")
    return RawSample(
        run_id=int(fields[1]), sample_us=int(fields[2]), sequence_id=int(fields[3]),
        rx_us=int(fields[4]), write_us=int(fields[5]), pwm_command=int(fields[6]),
        pwm_applied=int(fields[7]), driver_pwm=int(fields[8]), cart_count=int(fields[9]),
        cart_pos_m=float(fields[10]), cart_vel_m_s=float(fields[11]), pole_count=int(fields[12]),
        pole_angle_rad=float(fields[13]), pole_vel_rad_s=float(fields[14]), enabled=bool(int(fields[15])),
        soft_override=bool(int(fields[16])), hard_fault=bool(int(fields[17])),
        loop_count=int(fields[18]), dropped_samples=int(fields[19]),
    )
