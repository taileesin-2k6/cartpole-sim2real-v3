"""Deterministic direct-PWM identification sequences."""

from __future__ import annotations

from dataclasses import dataclass
import random


@dataclass(frozen=True)
class PwmSegment:
    pwm: int
    duration_ms: int


def deadzone_sequence() -> list[PwmSegment]:
    right = [0, 140, 170, 190, 198, 205, 220, 260, 310]
    left = [0, -120, -150, -165, -170, -180, -200, -240, -290]
    result = [PwmSegment(0, 300)]
    for right_pwm, left_pwm in zip(right[1:], left[1:], strict=True):
        result.extend(
            (
                PwmSegment(right_pwm, 120),
                PwmSegment(0, 250),
                PwmSegment(left_pwm, 120),
                PwmSegment(0, 250),
            )
        )
    return result


def coast_sequence() -> list[PwmSegment]:
    result = [PwmSegment(0, 300)]
    for right_pwm, left_pwm, drive_ms in ((310, -290, 120), (410, -390, 100), (510, -490, 80)):
        for _ in range(3):
            result.extend((PwmSegment(right_pwm, drive_ms), PwmSegment(0, 400)))
            result.extend((PwmSegment(left_pwm, drive_ms), PwmSegment(0, 400)))
    return result


def reversal_sequence() -> list[PwmSegment]:
    segments: list[PwmSegment] = [PwmSegment(0, 200)]
    for right, left in ((260, -240), (410, -390), (610, -590), (810, -790)):
        for duration in (20, 40, 80):
            segments.extend((PwmSegment(right, duration), PwmSegment(left, duration)) * 3)
            segments.append(PwmSegment(0, 120))
    return segments


def random_sequence(seed: int, duration_s: float = 8.0) -> list[PwmSegment]:
    rng = random.Random(seed)
    levels = [0, 160, -160, 180, -180, 200, -200, 240, -240, 310, -310,
              410, -410, 510, -510, 610, -610, 710, -710, 810, -810, 910, -910]
    durations = [20, 40, 60, 100]
    result = [PwmSegment(0, 200)]
    elapsed_ms = 0
    same_sign_count = 0
    last_sign = 0
    while elapsed_ms < int(duration_s * 1000):
        pwm = rng.choice(levels)
        sign = (pwm > 0) - (pwm < 0)
        if sign != 0 and sign == last_sign:
            same_sign_count += 1
        else:
            same_sign_count = 1 if sign else 0
        if same_sign_count > 3:
            pwm = -pwm if pwm else rng.choice((240, -240))
            sign = (pwm > 0) - (pwm < 0)
            same_sign_count = 1
        duration = rng.choice(durations)
        result.append(PwmSegment(pwm, duration))
        elapsed_ms += duration
        last_sign = sign
    result.append(PwmSegment(0, 300))
    return result


def policy50_sequence(seed: int, duration_s: float = 8.0) -> list[PwmSegment]:
    """Exercise the actuator with the deployed 50 Hz zero-order-hold cadence."""
    rng = random.Random(seed)
    coverage = [
        0,
        50, -50,
        100, -100,
        150, -130,
        180, -160,
        198, -170,
        220, -200,
        310, -310,
        510, -510,
        710, -710,
        910, -910,
    ]
    rng.shuffle(coverage)
    slot_count = max(len(coverage), round(duration_s * 50.0))
    commands = coverage + [rng.choice(coverage) for _ in range(slot_count - len(coverage))]
    return [PwmSegment(0, 200), *(PwmSegment(pwm, 20) for pwm in commands), PwmSegment(0, 300)]


def motion_smoke_sequence(pulse_ms: int = 20) -> list[PwmSegment]:
    """Minimal attended direction/safety check before any identification campaign."""
    if pulse_ms not in (20, 40):
        raise ValueError("motion smoke pulse must be 20 or 40 ms")
    return [
        PwmSegment(0, 500),
        PwmSegment(220, pulse_ms),
        PwmSegment(0, 700),
        PwmSegment(-200, pulse_ms),
        PwmSegment(0, 700),
    ]


def build_sequence(
    kind: str,
    seed: int = 0,
    duration_s: float = 8.0,
    motion_smoke_pulse_ms: int = 20,
    max_abs_pwm: int | None = None,
) -> list[PwmSegment]:
    if kind == "deadzone":
        sequence = deadzone_sequence()
    elif kind == "reversal":
        sequence = reversal_sequence()
    elif kind == "coast":
        sequence = coast_sequence()
    elif kind == "random":
        sequence = random_sequence(seed=seed, duration_s=duration_s)
    elif kind == "policy50":
        sequence = policy50_sequence(seed=seed, duration_s=duration_s)
    elif kind == "motion-smoke":
        sequence = motion_smoke_sequence(motion_smoke_pulse_ms)
    else:
        raise ValueError(f"Unknown sequence kind: {kind}")
    if max_abs_pwm is None:
        return sequence
    if not 1 <= max_abs_pwm <= 910:
        raise ValueError("max_abs_pwm must be in 1..910")
    return [
        PwmSegment(max(-max_abs_pwm, min(max_abs_pwm, segment.pwm)), segment.duration_ms)
        for segment in sequence
    ]
