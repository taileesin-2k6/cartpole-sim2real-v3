#!/usr/bin/env python3
"""Collect bounded cart encoder data for offline low-pass tuning.

The cart is tared once at the physical rail center. After every excitation run,
the host returns it to that same encoder zero before starting the next run.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import glob
import json
from pathlib import Path
import queue
import random
import threading
import time

from pwm_test_sequences import PwmSegment
from collect_direct_pwm import EXPECTED_METADATA, validate_firmware_metadata


CART_LOW_PASS_SEGMENTS = (
    PwmSegment(0, 500),
    PwmSegment(310, 150),
    PwmSegment(0, 500),
    PwmSegment(-290, 150),
    PwmSegment(0, 500),
    PwmSegment(410, 100),
    PwmSegment(0, 400),
    PwmSegment(-390, 100),
    PwmSegment(0, 400),
)

MULTILEVEL_PWM = ((220, -200, 250), (260, -240, 200), (310, -290, 150),
                  (410, -390, 100), (510, -490, 80))
EXTENDED_VALIDATION_PWM = (
    (220, -200, (270, 300)), (310, -290, (170, 200)),
    (410, -390, (120, 150)), (510, -490, (100, 130)),
    (610, -590, (90, 120)), (710, -690, (80, 110)),
)
ADAPTIVE_DEADZONE_PWM = (
    (140, -120), (170, -150), (185, -160), (190, -165),
    (195, -168), (198, -170), (202, -172), (205, -175),
    (210, -180), (220, -200), (260, -240),
)
EXPANDED_DEADZONE_BANDS = (
    ("verylow", 8, (1, 118), (1, 101)),
    ("middle", 5, (119, 177), (102, 149)),
    ("near", 2, (178, 197), (150, 169)),
    ("above", 2, (198, 220), (170, 192)),
)

BALANCED_RANDOM_LOW_PAIRS = (
    (50, -50), (100, -100), (140, -120), (170, -150),
    (185, -160), (190, -165), (195, -168), (198, -170),
    (202, -172), (205, -175), (210, -180), (220, -200),
    (260, -240), (310, -290),
)
BALANCED_RANDOM_BANDS = (
    ("low", 5, 4_000, (20, 40, 60, 100), None),
    ("medium", 5, 4_000, (20, 40, 60), ((260, 310), (311, 360), (361, 410), (411, 460), (461, 510))),
    ("high", 3, 4_000, (20, 40), ((460, 510), (511, 560), (561, 610), (611, 660), (661, 710))),
    ("very_high", 4, 2_000, (20,), ((660, 710), (711, 760), (761, 810), (811, 860), (861, 910))),
)

CONTROLLED_REVERSAL_SAME = (
    ("same_low", 220, -200, 400, 120),
    ("same_low_strong", 310, -290, 350, 120),
    ("same_medium", 410, -390, 250, 100),
    ("same_medium_strong", 510, -490, 150, 80),
    ("same_high", 710, -690, 100, 60),
    ("same_extreme", 910, -910, 50, 50),
)
CONTROLLED_REVERSAL_CROSS = (
    ("cross_low_to_medium_strong", 220, -490, -200, 510, 400, 80),
    ("cross_medium_strong_to_low", 510, -200, -490, 220, 150, 120),
    ("cross_low_strong_to_high", 310, -690, -290, 710, 350, 60),
    ("cross_high_to_low_strong", 710, -290, -690, 310, 100, 120),
    ("cross_medium_strong_to_extreme", 510, -910, -490, 910, 150, 50),
)
RANDOM_REVERSAL_PWM_BANDS = {
    "deadzone": ((170, 197), (150, 169)),
    "low": ((198, 360), (170, 340)),
    "medium": ((361, 600), (341, 590)),
    "high": ((601, 910), (591, 910)),
}
RANDOM_REVERSAL_SOURCE_DURATIONS_MS = {
    "low": (300, 400, 500),
    "medium": (160, 220, 300),
    "high": (80, 120, 160),
}
RANDOM_REVERSAL_TARGET_DURATIONS_MS = {
    "deadzone": (160, 220, 300),
    "low": (120, 160, 200),
    "medium": (80, 120, 160),
    "high": (40, 80, 120),
}
CONTROLLED_COAST_LEVELS = (
    ("coast_low", 220, -200, 400),
    ("coast_low_strong", 310, -290, 350),
    ("coast_medium", 410, -390, 250),
    ("coast_medium_strong", 510, -490, 150),
    ("coast_high", 710, -690, 100),
    ("coast_extreme", 910, -910, 50),
)
EXPANDED_COAST_BANDS = {
    "low": ((198, 360), (170, 340), tuple(range(300, 501, 20))),
    "medium": ((361, 600), (341, 590), tuple(range(140, 301, 20))),
    "high": ((601, 910), (591, 910), tuple(range(60, 161, 20))),
}
COAST_MAX_OBSERVATION_MS = 1_200
POLICY50_LEVELS = (
    0,
    50, -50,
    100, -100,
    150, -130,
    180, -160,
    198, -170,
    220, -200,
    310, -290,
    510, -490,
    710, -690,
    910, -910,
)
EXPANDED_POLICY50_STATES = {
    "zero": (0, 0),
    "subdead_right": (1, 169),
    "subdead_left": (-149, -1),
    "deadzone_right": (170, 197),
    "deadzone_left": (-169, -150),
    "low_right": (198, 360),
    "low_left": (-340, -170),
    "medium_right": (361, 600),
    "medium_left": (-590, -341),
    "high_right": (601, 910),
    "high_left": (-910, -591),
}

STABLE_PORT_GLOBS = ("/dev/serial/by-id/*", "/dev/ttyUSB*", "/dev/ttyACM*")
MOTION_ARM_COMMANDS = ("ACTUATOR_TEST,1", "CLEAR_FAULT", "ENABLE")


@dataclass(frozen=True)
class StateSample:
    sample_us: int
    sequence_id: int
    cart_count: int
    cart_pos_m: float
    cart_vel_m_s: float
    pole_angle_rad: float
    pole_vel_rad_s: float
    pwm_applied: int
    enabled: int
    hard_fault: int


class RecenterController:
    """Small bounded controller that returns to the original TARE zero."""

    def __init__(
        self,
        tolerance_counts: int = 120,
        velocity_tolerance_m_s: float = 0.01,
        stable_samples_required: int = 10,
        positive_pwm: int = 220,
        negative_pwm: int = -200,
        abort_counts: int = 10800,
    ) -> None:
        self.tolerance_counts = tolerance_counts
        self.velocity_tolerance_m_s = velocity_tolerance_m_s
        self.stable_samples_required = stable_samples_required
        self.positive_pwm = positive_pwm
        self.negative_pwm = negative_pwm
        self.abort_counts = abort_counts
        self._stable_samples = 0

    @property
    def settled(self) -> bool:
        return self._stable_samples >= self.stable_samples_required

    def command(self, sample: StateSample) -> int:
        if sample.hard_fault:
            raise RuntimeError("ESP32 hard fault during recenter")
        if abs(sample.cart_count) > self.abort_counts:
            raise RuntimeError(f"unsafe recenter position: {sample.cart_count} counts")
        inside = abs(sample.cart_count) <= self.tolerance_counts
        slow = abs(sample.cart_vel_m_s) <= self.velocity_tolerance_m_s
        if inside and slow:
            self._stable_samples += 1
            return 0
        self._stable_samples = 0
        if inside:
            return 0
        return self.negative_pwm if sample.cart_count > 0 else self.positive_pwm


def parse_state(line: str) -> StateSample | None:
    if not line.startswith("STATE,"):
        return None
    try:
        fields = next(csv.reader([line]))
        if len(fields) != 11:
            return None
        return StateSample(
            sample_us=int(fields[1]),
            sequence_id=int(fields[2]),
            cart_count=int(fields[3]),
            cart_pos_m=float(fields[4]),
            cart_vel_m_s=float(fields[5]),
            pole_angle_rad=float(fields[6]),
            pole_vel_rad_s=float(fields[7]),
            pwm_applied=int(fields[8]),
            enabled=int(fields[9]),
            hard_fault=int(fields[10]),
        )
    except (ValueError, csv.Error):
        return None


def resolve_port(requested: str) -> str:
    if requested != "auto":
        return requested
    for pattern in STABLE_PORT_GLOBS:
        candidates = sorted(glob.glob(pattern))
        if candidates:
            return candidates[0]
    raise RuntimeError("no ESP32 serial device found")


def send(device: serial.Serial, command: str) -> None:
    device.write((command + "\n").encode("ascii"))
    device.flush()


def print_plan(
    runs: int,
    stationary_s: float,
    *,
    adaptive_deadzone: bool = False,
    expanded_deadzone: bool = False,
    balanced_random: bool = False,
    random_reversal_matrix: bool = False,
    controlled_reversal: bool = False,
    controlled_coast: bool = False,
    controlled_policy50: bool = False,
) -> None:
    print("Cart low-pass acquisition plan")
    print(f"  stationary: PWM 0 for {stationary_s * 1000:.0f} ms (motor disabled)")
    if not adaptive_deadzone and not expanded_deadzone and not balanced_random and not random_reversal_matrix and not controlled_reversal and not controlled_coast and not controlled_policy50:
        for index, segment in enumerate(CART_LOW_PASS_SEGMENTS, start=1):
            print(f"  segment {index}: PWM {segment.pwm:+d} for {segment.duration_ms} ms")
        print(f"  motion duration: {sum(s.duration_ms for s in CART_LOW_PASS_SEGMENTS)} ms/run")
    print(f"  motion runs: {runs}; feedback recenter to original zero when needed")
    tolerance = 600 if (expanded_deadzone or balanced_random or random_reversal_matrix or controlled_reversal or controlled_coast or controlled_policy50) else 120
    print(f"  recenter: +220 when left of zero, -200 when right; target tolerance +/-120 counts; trigger {tolerance} counts")


def multilevel_campaign(repeats: int) -> list[tuple[str, tuple[PwmSegment, ...]]]:
    plans: list[tuple[str, tuple[PwmSegment, ...]]] = []
    for right, left, drive_ms in MULTILEVEL_PWM:
        segments = (
            PwmSegment(0, 400), PwmSegment(right, drive_ms), PwmSegment(0, 500),
            PwmSegment(left, drive_ms), PwmSegment(0, 500), PwmSegment(right, drive_ms),
            PwmSegment(0, 400), PwmSegment(left, drive_ms), PwmSegment(0, 400),
        )
        for repeat in range(1, repeats + 1):
            plans.append((f"pwm_{right}_{abs(left)}_repeat_{repeat}", segments))
    return plans


def extended_validation_campaign(repeats: int) -> list[tuple[str, tuple[PwmSegment, ...]]]:
    plans: list[tuple[str, tuple[PwmSegment, ...]]] = []
    for right, left, durations in EXTENDED_VALIDATION_PWM:
        for drive_ms in durations:
            segments = (
                PwmSegment(0, 400), PwmSegment(right, drive_ms), PwmSegment(0, 500),
                PwmSegment(left, drive_ms), PwmSegment(0, 500), PwmSegment(right, drive_ms),
                PwmSegment(0, 400), PwmSegment(left, drive_ms), PwmSegment(0, 400),
            )
            for repeat in range(1, repeats + 1):
                plans.append((f"pwm_{right}_{abs(left)}_ms_{drive_ms}_repeat_{repeat}", segments))
    return plans


def adaptive_deadzone_campaign(*, strongest_only: bool = False) -> list[tuple[str, tuple[PwmSegment, ...]]]:
    """Return one independently checked trial per signed PWM command."""
    plans: list[tuple[str, tuple[PwmSegment, ...]]] = []
    for right, left in ADAPTIVE_DEADZONE_PWM:
        for pwm in (right, left):
            direction = "right" if pwm > 0 else "left"
            plans.append(
                (
                    f"deadzone_{direction}_{abs(pwm)}",
                    (
                        PwmSegment(0, 300),
                        PwmSegment(pwm, 500),
                        PwmSegment(0, 300),
                    ),
                )
            )
    return plans[-2:] if strongest_only else plans


def _inclusive_step_values(low: int, high: int, step: int) -> list[int]:
    """Return an ascending fixed grid and always retain the band's upper edge."""
    if high < low or step <= 0:
        raise ValueError("fixed sweep requires a non-empty band and positive step")
    values = list(range(low, high + 1, step))
    if values[-1] != high:
        values.append(high)
    return values


def expanded_deadzone_campaign(seed: int) -> list[tuple[str, tuple[PwmSegment, ...]]]:
    """Build direction-paired fixed sweeps across and just above static deadzone."""
    del seed  # Kept in the public CLI contract; fixed sweeps are intentionally seed-independent.
    plans: list[tuple[str, tuple[PwmSegment, ...]]] = []
    for band, step, right_range, left_magnitude_range in EXPANDED_DEADZONE_BANDS:
        right_values = _inclusive_step_values(*right_range, step)
        left_values = [-value for value in _inclusive_step_values(*left_magnitude_range, step)]
        for level_index in range(max(len(right_values), len(left_values))):
            for direction, values in (("right", right_values), ("left", left_values)):
                if level_index >= len(values):
                    continue
                pwm = values[level_index]
                plans.append(
                    (
                        f"deadzone_expanded_{band}_{direction}_{level_index + 1:02d}_pwm_{abs(pwm):03d}",
                        (PwmSegment(0, 200), PwmSegment(pwm, 500), PwmSegment(0, 500)),
                    )
                )
    return plans


def _paired_left_pwm(right_pwm: int) -> int:
    """Map right PWM to comparable authority using the measured directional deadzones."""
    if right_pwm <= 198:
        raise ValueError("continuous authority mapping is only valid above the right deadzone")
    fraction = (right_pwm - 198) / (910 - 198)
    return -round(170 + fraction * (910 - 170))


def balanced_random_campaign(seed: int) -> list[tuple[str, tuple[PwmSegment, ...]]]:
    """Build deterministic shuffled bags with equal signed command exposure."""
    rng = random.Random(seed)
    plans: list[tuple[str, tuple[PwmSegment, ...]]] = []
    for band, block_count, active_ms, dwell_options, bins in BALANCED_RANDOM_BANDS:
        for block_index in range(1, block_count + 1):
            segments: list[PwmSegment] = [PwmSegment(0, 200)]
            remaining_ms = active_ms
            source_index = 0
            sources = list(BALANCED_RANDOM_LOW_PAIRS if bins is None else bins)
            rng.shuffle(sources)
            pair_count = 0
            while remaining_ms:
                allowed = [duration for duration in dwell_options if 2 * duration <= remaining_ms]
                duration_ms = rng.choice(allowed)
                source = sources[source_index]
                source_index += 1
                if source_index == len(sources):
                    source_index = 0
                    rng.shuffle(sources)
                if bins is None:
                    right_pwm, left_pwm = source
                else:
                    right_pwm = rng.randint(source[0], source[1])
                    left_pwm = _paired_left_pwm(right_pwm)
                pair = [PwmSegment(right_pwm, duration_ms), PwmSegment(left_pwm, duration_ms)]
                if rng.getrandbits(1):
                    pair.reverse()
                segments.extend(pair)
                remaining_ms -= 2 * duration_ms
                pair_count += 1
                if pair_count % 5 == 0 and remaining_ms:
                    segments.append(PwmSegment(0, rng.choice((20, 40, 60))))
            segments.append(PwmSegment(0, 300))
            plans.append((f"{band}_block_{block_index}", tuple(segments)))
    return plans


def controlled_reversal_campaign(seed: int) -> list[tuple[str, tuple[PwmSegment, ...]]]:
    """Build mirrored direct-reversal tickets and shuffle ticket order only."""
    plans: list[tuple[str, tuple[PwmSegment, ...]]] = []
    for name, right, left, prep_ms, observation_ms in CONTROLLED_REVERSAL_SAME:
        plans.append(
            (
                name,
                (
                    PwmSegment(0, 120),
                    PwmSegment(right, prep_ms),
                    PwmSegment(left, observation_ms),
                    PwmSegment(0, 200),
                    PwmSegment(left, prep_ms),
                    PwmSegment(right, observation_ms),
                    PwmSegment(0, 200),
                ),
            )
        )
    for name, right_source, left_target, left_source, right_target, prep_ms, observation_ms in CONTROLLED_REVERSAL_CROSS:
        plans.append(
            (
                name,
                (
                    PwmSegment(0, 120),
                    PwmSegment(right_source, prep_ms),
                    PwmSegment(left_target, observation_ms),
                    PwmSegment(0, 200),
                    PwmSegment(left_source, prep_ms),
                    PwmSegment(right_target, observation_ms),
                    PwmSegment(0, 200),
                ),
            )
        )
    random.Random(seed).shuffle(plans)
    return plans


def random_reversal_matrix_campaign(
    seed: int, *, active_ms_per_mapping: int = 15_000, parts_per_mapping: int = 3
) -> list[tuple[str, tuple[PwmSegment, ...]]]:
    """Build the approved 3x4 reversal matrix as separately guarded mini-blocks."""
    if active_ms_per_mapping < 1_000 or active_ms_per_mapping % 20:
        raise ValueError("active_ms_per_mapping must be at least 1000 ms and divisible by 20 ms")
    if parts_per_mapping < 1 or active_ms_per_mapping % parts_per_mapping:
        raise ValueError("parts_per_mapping must divide active_ms_per_mapping")

    def paired_pwm(
        right_range: tuple[int, int], left_range: tuple[int, int]
    ) -> tuple[int, int]:
        """Sample both directions at the same relative strength in their bands."""
        fraction = rng.random()
        right = round(right_range[0] + fraction * (right_range[1] - right_range[0]))
        left = round(left_range[0] + fraction * (left_range[1] - left_range[0]))
        return right, -left

    rng = random.Random(seed)
    plans: list[tuple[str, tuple[PwmSegment, ...]]] = []
    active_ms_per_part = active_ms_per_mapping // parts_per_mapping
    for source_band in ("low", "medium", "high"):
        for target_band in ("deadzone", "low", "medium", "high"):
            right_source_range, left_source_range = RANDOM_REVERSAL_PWM_BANDS[source_band]
            right_target_range, left_target_range = RANDOM_REVERSAL_PWM_BANDS[target_band]
            for part in range(1, parts_per_mapping + 1):
                segments: list[PwmSegment] = [PwmSegment(0, 200)]
                active_ms = 0
                while active_ms < active_ms_per_part:
                    source_ms = rng.choice(RANDOM_REVERSAL_SOURCE_DURATIONS_MS[source_band])
                    target_ms = rng.choice(RANDOM_REVERSAL_TARGET_DURATIONS_MS[target_band])
                    right_source, left_source = paired_pwm(right_source_range, left_source_range)
                    right_target, left_target = paired_pwm(right_target_range, left_target_range)
                    segments.extend(
                        (
                            PwmSegment(right_source, source_ms),
                            PwmSegment(left_target, target_ms),
                            PwmSegment(0, 200),
                            PwmSegment(left_source, source_ms),
                            PwmSegment(right_target, target_ms),
                            PwmSegment(0, 200),
                        )
                    )
                    active_ms += 2 * (source_ms + target_ms)
                segments.append(PwmSegment(0, 300))
                plans.append(
                    (f"{source_band}_to_{target_band}_part_{part}", tuple(segments))
                )
    rng.shuffle(plans)
    return plans


def controlled_coast_campaign(seed: int) -> list[tuple[str, tuple[PwmSegment, ...]]]:
    """Build six mirrored coast tickets with shuffled levels and alternating lead sign."""
    levels = list(CONTROLLED_COAST_LEVELS)
    random.Random(seed).shuffle(levels)
    plans: list[tuple[str, tuple[PwmSegment, ...]]] = []
    for index, (name, right, left, drive_ms) in enumerate(levels):
        first, second = (right, left) if index % 2 == 0 else (left, right)
        plans.append(
            (
                name,
                (
                    PwmSegment(0, 200),
                    PwmSegment(first, drive_ms),
                    PwmSegment(0, COAST_MAX_OBSERVATION_MS),
                    PwmSegment(0, 200),
                    PwmSegment(second, drive_ms),
                    PwmSegment(0, COAST_MAX_OBSERVATION_MS),
                    PwmSegment(0, 200),
                ),
            )
        )
    return plans


def expanded_coast_campaign(seed: int) -> list[tuple[str, tuple[PwmSegment, ...]]]:
    """Build 36 separately guarded PWM-to-zero coast events across three bands."""
    rng = random.Random(seed)
    plans: list[tuple[str, tuple[PwmSegment, ...]]] = []
    for band, (right_range, left_range, durations_ms) in EXPANDED_COAST_BANDS.items():
        for direction, pwm_range, sign in (
            ("right", right_range, 1),
            ("left", left_range, -1),
        ):
            for repeat in range(1, 7):
                drive_pwm = sign * rng.randint(*pwm_range)
                drive_ms = rng.choice(durations_ms)
                plans.append(
                    (
                        f"coast_expanded_{band}_{direction}_{repeat:02d}",
                        (
                            PwmSegment(0, 200),
                            PwmSegment(drive_pwm, drive_ms),
                            PwmSegment(0, COAST_MAX_OBSERVATION_MS),
                            PwmSegment(0, 200),
                        ),
                    )
                )
    rng.shuffle(plans)
    return plans


def controlled_policy50_campaign(
    seed: int, *, block_count: int = 6
) -> list[tuple[str, tuple[PwmSegment, ...]]]:
    """Build balanced 50 Hz command bags with identical coverage across seeds."""
    rng = random.Random(seed)
    plans: list[tuple[str, tuple[PwmSegment, ...]]] = []
    for block_index in range(1, block_count + 1):
        slots: list[PwmSegment] = []
        for _ in range(4):
            bag = list(POLICY50_LEVELS)
            rng.shuffle(bag)
            slots.extend(PwmSegment(pwm, 20) for pwm in bag)
        plans.append(
            (
                f"policy50_block_{block_index}",
                (PwmSegment(0, 200), *slots, PwmSegment(0, 300)),
            )
        )
    return plans


def expanded_policy50_campaign(
    seed: int, *, repeats_per_transition: int = 8
) -> list[tuple[str, tuple[PwmSegment, ...]]]:
    """Cover every ordered pair of 11 signed command states at exactly 50 Hz."""
    if repeats_per_transition < 1:
        raise ValueError("repeats_per_transition must be positive")
    rng = random.Random(seed)
    state_names = tuple(EXPANDED_POLICY50_STATES)
    plans: list[tuple[str, tuple[PwmSegment, ...]]] = []

    def sample_pwm(state_name: str) -> int:
        return rng.randint(*EXPANDED_POLICY50_STATES[state_name])

    for repeat in range(1, repeats_per_transition + 1):
        adjacency = {source: list(state_names) for source in state_names}
        for targets in adjacency.values():
            rng.shuffle(targets)
        stack = ["zero"]
        reverse_circuit: list[str] = []
        while stack:
            source = stack[-1]
            if adjacency[source]:
                stack.append(adjacency[source].pop())
            else:
                reverse_circuit.append(stack.pop())
        circuit = list(reversed(reverse_circuit))
        if len(circuit) != len(state_names) ** 2 + 1 or circuit[0] != circuit[-1]:
            raise RuntimeError("failed to construct expanded policy50 Euler circuit")

        # Duplicate the boundary state so both guarded halves retain every
        # intended transition while allowing recenter between short blocks.
        for part, nodes in enumerate((circuit[:61], circuit[60:]), start=1):
            slots = tuple(PwmSegment(sample_pwm(node), 20) for node in nodes)
            plans.append(
                (
                    f"expanded_policy50_repeat_{repeat:02d}_part_{part}",
                    (PwmSegment(0, 200), *slots, PwmSegment(0, 300)),
                )
            )
    return plans


def deadzone_recenter_required(
    sample: StateSample,
    *,
    tolerance_counts: int = 120,
    abort_counts: int = 10_800,
) -> bool:
    """Return whether a completed deadzone trial moved outside the center band."""
    if sample.hard_fault:
        raise RuntimeError("ESP32 hard fault after deadzone trial")
    if abs(sample.cart_count) > abort_counts:
        raise RuntimeError(f"unsafe deadzone position: {sample.cart_count} counts")
    return abs(sample.cart_count) > tolerance_counts


def balanced_random_recenter_required(
    sample: StateSample,
    *,
    tolerance_counts: int = 600,
    abort_counts: int = 8_400,
) -> bool:
    """Return whether a Run 2 mini-block ended more than 1 cm from tare zero."""
    if sample.hard_fault:
        raise RuntimeError("ESP32 hard fault after balanced-random block")
    if abs(sample.cart_count) > abort_counts:
        raise RuntimeError(f"unsafe balanced-random position: {sample.cart_count} counts")
    return abs(sample.cart_count) > tolerance_counts


def balanced_random_motion_limit_reached(
    sample: StateSample,
    *,
    stop_counts: int = 6_000,
    abort_counts: int = 8_400,
) -> bool:
    """Stop Run 2 at 10 cm and abort if state has already reached 14 cm."""
    if sample.hard_fault:
        raise RuntimeError("ESP32 hard fault during balanced-random block")
    if abs(sample.cart_count) > abort_counts:
        raise RuntimeError(f"balanced-random campaign abort: {sample.cart_count} counts")
    return abs(sample.cart_count) >= stop_counts


def controlled_reversal_motion_limit_reached(
    *,
    start_count: int,
    sample: StateSample,
    max_displacement_counts: int = 2_400,
    stop_counts: int = 6_000,
    abort_counts: int = 8_400,
) -> bool:
    """Guard Run 3 by both segment travel and absolute rail position."""
    if sample.hard_fault:
        raise RuntimeError("ESP32 hard fault during controlled-reversal ticket")
    if abs(sample.cart_count) > abort_counts:
        raise RuntimeError(f"controlled-reversal campaign abort: {sample.cart_count} counts")
    return (
        abs(sample.cart_count - start_count) >= max_displacement_counts
        or abs(sample.cart_count) >= stop_counts
    )


def controlled_coast_motion_limit_reached(
    *,
    start_count: int,
    sample: StateSample,
    max_displacement_counts: int = 3_600,
    stop_counts: int = 6_000,
    abort_counts: int = 8_400,
) -> bool:
    """End a coast trace at 6 cm travel or the common 10 cm absolute guard."""
    if sample.hard_fault:
        raise RuntimeError("ESP32 hard fault during controlled coast")
    if abs(sample.cart_count) > abort_counts:
        raise RuntimeError(f"controlled-coast campaign abort: {sample.cart_count} counts")
    return (
        abs(sample.cart_count - start_count) >= max_displacement_counts
        or abs(sample.cart_count) >= stop_counts
    )


def controlled_coast_drive_limit_reason(
    *,
    start_count: int,
    sample: StateSample,
    max_displacement_counts: int = 2_400,
    stop_counts: int = 6_000,
    abort_counts: int = 8_400,
) -> str | None:
    """Tell the coast collector whether to begin PWM-zero coast or reject safely."""
    if sample.hard_fault:
        raise RuntimeError("ESP32 hard fault during coast drive")
    if abs(sample.cart_count) > abort_counts:
        raise RuntimeError(f"coast-drive campaign abort: {sample.cart_count} counts")
    if abs(sample.cart_count) >= stop_counts:
        return "safety_stop"
    if abs(sample.cart_count - start_count) >= max_displacement_counts:
        return "begin_coast"
    return None


def recenter_samples_belong_in_training_log(
    *, balanced_random: bool, controlled_reversal: bool = False,
    controlled_coast: bool = False, controlled_policy50: bool = False
) -> bool:
    """Exclude corrective motion from balanced excitation datasets."""
    return not (balanced_random or controlled_reversal or controlled_coast or controlled_policy50)


def deadzone_motion_limit_reached(
    *,
    start_count: int,
    sample: StateSample,
    max_displacement_counts: int = 120,
    abort_counts: int = 10_800,
) -> bool:
    """Stop a long deadzone pulse once it has produced measurable travel."""
    if sample.hard_fault:
        raise RuntimeError("ESP32 hard fault during deadzone pulse")
    if abs(sample.cart_count) > abort_counts:
        raise RuntimeError(f"unsafe deadzone position: {sample.cart_count} counts")
    return abs(sample.cart_count - start_count) >= max_displacement_counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--stationary-s", type=float, default=30.0)
    parser.add_argument("--multilevel", action="store_true")
    parser.add_argument("--extended-validation", action="store_true")
    parser.add_argument("--adaptive-deadzone", action="store_true")
    parser.add_argument("--expanded-deadzone", action="store_true")
    parser.add_argument("--balanced-random", action="store_true")
    parser.add_argument("--random-reversal-matrix", action="store_true")
    parser.add_argument("--controlled-reversal", action="store_true")
    parser.add_argument("--controlled-coast", action="store_true")
    parser.add_argument("--expanded-coast", action="store_true")
    parser.add_argument("--controlled-policy50", action="store_true")
    parser.add_argument("--expanded-policy50", action="store_true")
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--only-plan", help="run one exact generated plan name (guarded patch acquisition)")
    parser.add_argument("--only-plan-prefix", help="run generated plans whose names start with this prefix")
    parser.add_argument("--only-plans", help="comma-separated exact generated plan names")
    parser.add_argument("--reversal-active-ms", type=int, default=15_000)
    parser.add_argument("--reversal-parts", type=int, default=3)
    parser.add_argument("--deadzone-strongest-only", action="store_true")
    parser.add_argument("--deadzone-stop-counts", type=int, default=120)
    parser.add_argument("--balanced-stop-counts", type=int, default=6_000)
    parser.add_argument("--balanced-recenter-counts", type=int, default=600)
    parser.add_argument("--reversal-displacement-counts", type=int, default=2_400)
    parser.add_argument("--coast-displacement-counts", type=int, default=3_600)
    parser.add_argument("--coast-min-ms", type=int, default=600)
    parser.add_argument("--coast-max-ms", type=int, default=1_200)
    parser.add_argument("--coast-settle-velocity-m-s", type=float, default=0.01)
    parser.add_argument("--coast-settle-ms", type=int, default=100)
    parser.add_argument("--abort-counts", type=int, default=10_800)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--recenter-timeout-s", type=float, default=10.0)
    parser.add_argument("--settle-after-recenter-s", type=float, default=3.0)
    parser.add_argument("--run-id-base", type=int, default=0)
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--hardware-ready", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    coast_mode = args.controlled_coast or args.expanded_coast
    policy50_mode = args.controlled_policy50 or args.expanded_policy50
    if args.expanded_deadzone:
        plans = expanded_deadzone_campaign(seed=args.seed)
    elif args.adaptive_deadzone:
        plans = adaptive_deadzone_campaign(strongest_only=args.deadzone_strongest_only)
    elif args.balanced_random:
        plans = balanced_random_campaign(seed=args.seed)
    elif args.random_reversal_matrix:
        plans = random_reversal_matrix_campaign(
            seed=args.seed,
            active_ms_per_mapping=args.reversal_active_ms,
            parts_per_mapping=args.reversal_parts,
        )
    elif args.controlled_reversal:
        plans = controlled_reversal_campaign(seed=args.seed)
    elif args.controlled_coast:
        plans = controlled_coast_campaign(seed=args.seed)
    elif args.expanded_coast:
        plans = expanded_coast_campaign(seed=args.seed)
    elif args.controlled_policy50:
        plans = controlled_policy50_campaign(seed=args.seed)
    elif args.expanded_policy50:
        plans = expanded_policy50_campaign(seed=args.seed)
    elif args.extended_validation:
        plans = extended_validation_campaign(args.repeats)
    elif args.multilevel:
        plans = multilevel_campaign(args.repeats)
    else:
        plans = [(f"default_repeat_{index}", CART_LOW_PASS_SEGMENTS) for index in range(1, args.runs + 1)]
    if sum(value is not None for value in (args.only_plan, args.only_plan_prefix, args.only_plans)) > 1:
        raise SystemExit("use only one of --only-plan, --only-plan-prefix, and --only-plans")
    if args.only_plan:
        plans = [(name, segments) for name, segments in plans if name == args.only_plan]
        if not plans:
            raise SystemExit(f"unknown --only-plan name: {args.only_plan}")
    if args.only_plan_prefix:
        plans = [(name, segments) for name, segments in plans if name.startswith(args.only_plan_prefix)]
        if not plans:
            raise SystemExit(f"no plan starts with --only-plan-prefix: {args.only_plan_prefix}")
    if args.only_plans:
        requested_names = {name.strip() for name in args.only_plans.split(",") if name.strip()}
        plans = [(name, segments) for name, segments in plans if name in requested_names]
        observed_names = {name for name, _ in plans}
        if observed_names != requested_names:
            raise SystemExit(f"unknown --only-plans names: {sorted(requested_names - observed_names)}")
    print_plan(
        len(plans),
        args.stationary_s,
        adaptive_deadzone=args.adaptive_deadzone,
        expanded_deadzone=args.expanded_deadzone,
        balanced_random=args.balanced_random,
        random_reversal_matrix=args.random_reversal_matrix,
        controlled_reversal=args.controlled_reversal,
        controlled_coast=coast_mode,
        controlled_policy50=policy50_mode,
    )
    if args.adaptive_deadzone:
        print(
            f"  active pulse stop: {args.deadzone_stop_counts} counts; "
            f"campaign abort: {args.abort_counts} counts"
        )
    if args.expanded_deadzone:
        print("  expanded deadzone fixed sweep: 52 right + 48 left full-length blocks")
        print("  steps: very low 8 PWM, middle 5 PWM, near 2 PWM, above 2 PWM")
        print("  block timing: PWM 0 200 ms, test PWM 500 ms, PWM 0 500 ms")
        print("  no 1 cm pulse cutoff; recenter only after the completed block")
        print("  active motion stop: 6000 counts (10 cm); campaign abort: 8400 counts (14 cm)")
    if args.balanced_random:
        print("  recenter after block when |cart| > 600 counts (1 cm)")
        print("  active motion stop: 6000 counts (10 cm); campaign abort: 8400 counts (14 cm)")
    if args.random_reversal_matrix:
        print("  12 directed mappings x 3 guarded parts; >=15.0 s active PWM/mapping")
        print("  continuous random PWM; paired left/right relative band strength")
        print("  recenter after block when |cart| > 600 counts (1 cm)")
        print("  active motion stop: 6000 counts (10 cm); campaign abort: 8400 counts (14 cm)")
    if args.controlled_reversal:
        print("  per-segment displacement stop: 2400 counts (4 cm)")
        print("  recenter after ticket when |cart| > 600 counts (1 cm)")
        print("  active motion stop: 6000 counts (10 cm); campaign abort: 8400 counts (14 cm)")
    if coast_mode:
        if args.expanded_coast:
            print("  expanded coast: 12 low + 12 medium + 12 high events")
            print("  balanced: 6 right + 6 left per band; continuous random PWM")
        print(
            f"  adaptive coast: {args.coast_min_ms}..{args.coast_max_ms} ms; "
            f"settled below {args.coast_settle_velocity_m_s:.3f} m/s for {args.coast_settle_ms} ms"
        )
        print("  drive displacement stop: 2400 counts (4 cm)")
        print("  coast displacement stop: 3600 counts (6 cm)")
        print("  active motion stop: 6000 counts (10 cm); campaign abort: 8400 counts (14 cm)")
    if policy50_mode:
        if args.expanded_policy50:
            print("  expanded policy50: all 121 directed state transitions x 8")
        print("  policy slot: exactly 20 ms (50 Hz)")
        if args.controlled_policy50:
            print("  balance: 40 positive, 40 negative, 4 zero slots/block")
        print("  recenter after block when |cart| > 600 counts (1 cm)")
        print("  active motion stop: 6000 counts (10 cm); campaign abort: 8400 counts (14 cm)")
    if args.multilevel or args.extended_validation or args.adaptive_deadzone or args.expanded_deadzone or args.random_reversal_matrix or args.controlled_reversal or coast_mode or policy50_mode:
        for name, segments in plans:
            print(f"  {name}: {sum(segment.duration_ms for segment in segments)} ms")
    if args.plan_only:
        return 0
    try:
        import serial
    except ModuleNotFoundError as exc:
        raise SystemExit("pyserial is required for hardware acquisition: install package 'pyserial'") from exc
    if not args.hardware_ready:
        raise SystemExit(
            "Refusing motion: confirm locked pole, centered cart, clear rail, power and E-stop, "
            "then pass --hardware-ready"
        )
    if not 1 <= args.runs <= 10:
        raise SystemExit("--runs must be in 1..10")
    if (args.adaptive_deadzone or args.expanded_deadzone or args.balanced_random or args.random_reversal_matrix or args.controlled_reversal or coast_mode or policy50_mode) and args.settle_after_recenter_s < 3.0:
        raise SystemExit("--settle-after-recenter-s must be at least 3.0 for guarded campaigns")
    if args.deadzone_stop_counts < 120:
        raise SystemExit("--deadzone-stop-counts must be at least 120")
    if args.abort_counts <= args.deadzone_stop_counts:
        raise SystemExit("--abort-counts must exceed --deadzone-stop-counts")
    if args.expanded_deadzone or args.balanced_random or args.random_reversal_matrix or args.controlled_reversal or coast_mode or policy50_mode:
        if args.balanced_recenter_counts != 600:
            raise SystemExit("guarded campaign requires --balanced-recenter-counts 600 (1 cm)")
        if args.balanced_stop_counts != 6_000:
            raise SystemExit("guarded campaign requires --balanced-stop-counts 6000 (10 cm)")
        if args.abort_counts > 8_400:
            raise SystemExit("guarded campaign requires --abort-counts no greater than 8400 (14 cm)")
    if args.controlled_reversal and args.reversal_displacement_counts != 2_400:
        raise SystemExit("Run 3 contract requires --reversal-displacement-counts 2400 (4 cm)")
    if coast_mode:
        if args.reversal_displacement_counts != 2_400:
            raise SystemExit("coast contract requires --reversal-displacement-counts 2400 (4 cm)")
        if args.coast_displacement_counts != 3_600:
            raise SystemExit("coast contract requires --coast-displacement-counts 3600 (6 cm)")
        if (args.coast_min_ms, args.coast_max_ms, args.coast_settle_ms) != (600, 1_200, 100):
            raise SystemExit("coast contract requires 600..1200 ms observation and 100 ms settling")
        if args.coast_settle_velocity_m_s != 0.01:
            raise SystemExit("coast contract requires --coast-settle-velocity-m-s 0.01")

    port_name = resolve_port(args.port)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    transcript = args.output_dir / "serial.log"
    latest_state: queue.Queue[StateSample] = queue.Queue(maxsize=1)
    latest_state_snapshot: list[tuple[StateSample, float] | None] = [None]
    metadata_lines: list[str] = []
    stop_reader = threading.Event()
    run_summaries: list[dict[str, object]] = []

    with serial.Serial(port_name, args.baud, timeout=0.05) as device, transcript.open("w", encoding="utf-8") as log:
        # CP2102 open can reset the ESP32; commands issued during boot are lost.
        time.sleep(2.0)
        device.reset_input_buffer()

        def reader() -> None:
            while not stop_reader.is_set():
                raw = device.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                log.write(line + "\n")
                if line.startswith("V3_META,"):
                    metadata_lines.append(line)
                sample = parse_state(line)
                if sample is not None:
                    latest_state_snapshot[0] = (sample, time.monotonic())
                    try:
                        latest_state.get_nowait()
                    except queue.Empty:
                        pass
                    latest_state.put_nowait(sample)

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        sequence_id = 0

        def set_pwm(pwm: int) -> None:
            nonlocal sequence_id
            sequence_id += 1
            send(device, f"PWM,{sequence_id},{pwm}")

        def hold_pwm(pwm: int, duration_ms: int) -> None:
            deadline = time.monotonic() + duration_ms / 1000.0
            while time.monotonic() < deadline:
                set_pwm(pwm)
                time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))

        def recenter() -> int:
            controller = RecenterController(abort_counts=args.abort_counts)
            deadline = time.monotonic() + args.recenter_timeout_s
            last_count = 0
            while time.monotonic() < deadline:
                try:
                    sample = latest_state.get(timeout=0.12)
                except queue.Empty as exc:
                    raise RuntimeError("STATE telemetry lost during recenter") from exc
                last_count = sample.cart_count
                set_pwm(controller.command(sample))
                if controller.settled:
                    hold_pwm(0, 300)
                    return last_count
            raise RuntimeError(f"recenter timeout at {last_count} counts")

        def newest_state(timeout_s: float = 0.25) -> StateSample:
            try:
                return latest_state.get(timeout=timeout_s)
            except queue.Empty as exc:
                raise RuntimeError("STATE telemetry lost") from exc

        def newest_cached_state(max_age_s: float = 0.12) -> StateSample:
            snapshot = latest_state_snapshot[0]
            if snapshot is None or time.monotonic() - snapshot[1] > max_age_s:
                raise RuntimeError("fresh STATE telemetry unavailable during policy50")
            return snapshot[0]

        def hold_deadzone_pwm(pwm: int, duration_ms: int) -> tuple[float, bool]:
            start_sample = newest_state()
            start_count = start_sample.cart_count
            started = time.monotonic()
            deadline = started + duration_ms / 1000.0
            stopped_early = False
            while time.monotonic() < deadline:
                set_pwm(pwm)
                time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
                sample = newest_state(timeout_s=0.08)
                if deadzone_motion_limit_reached(
                    start_count=start_count,
                    sample=sample,
                    max_displacement_counts=args.deadzone_stop_counts,
                    abort_counts=args.abort_counts,
                ):
                    set_pwm(0)
                    stopped_early = True
                    break
            return (time.monotonic() - started) * 1000.0, stopped_early

        def hold_balanced_pwm(pwm: int, duration_ms: int) -> tuple[float, bool]:
            started = time.monotonic()
            deadline = started + duration_ms / 1000.0
            stopped_early = False
            while time.monotonic() < deadline:
                set_pwm(pwm)
                time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
                sample = newest_state(timeout_s=0.08)
                if balanced_random_motion_limit_reached(
                    sample,
                    stop_counts=args.balanced_stop_counts,
                    abort_counts=args.abort_counts,
                ):
                    set_pwm(0)
                    stopped_early = True
                    break
            return (time.monotonic() - started) * 1000.0, stopped_early

        def hold_controlled_reversal_pwm(pwm: int, duration_ms: int) -> tuple[float, bool]:
            start_count = newest_state().cart_count
            started = time.monotonic()
            deadline = started + duration_ms / 1000.0
            stopped_early = False
            while time.monotonic() < deadline:
                set_pwm(pwm)
                time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
                sample = newest_state(timeout_s=0.08)
                if controlled_reversal_motion_limit_reached(
                    start_count=start_count,
                    sample=sample,
                    max_displacement_counts=args.reversal_displacement_counts,
                    stop_counts=args.balanced_stop_counts,
                    abort_counts=args.abort_counts,
                ):
                    set_pwm(0)
                    stopped_early = True
                    break
            return (time.monotonic() - started) * 1000.0, stopped_early

        def hold_coast_drive_pwm(pwm: int, duration_ms: int) -> tuple[float, str | None]:
            start_count = newest_state().cart_count
            started = time.monotonic()
            deadline = started + duration_ms / 1000.0
            limit_reason: str | None = None
            while time.monotonic() < deadline:
                set_pwm(pwm)
                time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
                sample = newest_state(timeout_s=0.08)
                limit_reason = controlled_coast_drive_limit_reason(
                    start_count=start_count,
                    sample=sample,
                    max_displacement_counts=args.reversal_displacement_counts,
                    stop_counts=args.balanced_stop_counts,
                    abort_counts=args.abort_counts,
                )
                if limit_reason is not None:
                    set_pwm(0)
                    break
            return (time.monotonic() - started) * 1000.0, limit_reason

        def hold_controlled_coast() -> tuple[float, bool, bool]:
            start_count = newest_state().cart_count
            started = time.monotonic()
            minimum_deadline = started + args.coast_min_ms / 1000.0
            deadline = started + args.coast_max_ms / 1000.0
            stable_started: float | None = None
            settled = False
            safety_stopped = False
            while time.monotonic() < deadline:
                set_pwm(0)
                time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
                sample = newest_state(timeout_s=0.08)
                if controlled_coast_motion_limit_reached(
                    start_count=start_count,
                    sample=sample,
                    max_displacement_counts=args.coast_displacement_counts,
                    stop_counts=args.balanced_stop_counts,
                    abort_counts=args.abort_counts,
                ):
                    safety_stopped = True
                    break
                now = time.monotonic()
                if abs(sample.cart_vel_m_s) < args.coast_settle_velocity_m_s:
                    stable_started = stable_started or now
                else:
                    stable_started = None
                if (
                    now >= minimum_deadline
                    and stable_started is not None
                    and (now - stable_started) * 1000.0 >= args.coast_settle_ms
                ):
                    settled = True
                    break
            set_pwm(0)
            return (time.monotonic() - started) * 1000.0, settled, safety_stopped

        def hold_policy50_slots(
            slots: tuple[PwmSegment, ...]
        ) -> tuple[float, bool, list[float]]:
            started = time.monotonic()
            next_deadline = started
            issue_times: list[float] = []
            stopped_early = False
            for slot in slots:
                if slot.duration_ms != 20:
                    raise RuntimeError("policy50 slot is not exactly 20 ms")
                issue_times.append(time.monotonic())
                set_pwm(slot.pwm)
                next_deadline += 0.020
                remaining = next_deadline - time.monotonic()
                if remaining > 0.0:
                    time.sleep(remaining)
                sample = newest_cached_state()
                if balanced_random_motion_limit_reached(
                    sample,
                    stop_counts=args.balanced_stop_counts,
                    abort_counts=args.abort_counts,
                ):
                    set_pwm(0)
                    stopped_early = True
                    break
            intervals_ms = [
                (later - earlier) * 1000.0
                for earlier, later in zip(issue_times, issue_times[1:])
            ]
            return (time.monotonic() - started) * 1000.0, stopped_early, intervals_ms

        def wait_for_state(predicate, description: str, timeout_s: float = 2.0) -> StateSample:
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                try:
                    sample = latest_state.get(timeout=min(0.12, deadline - time.monotonic()))
                except queue.Empty:
                    continue
                if predicate(sample):
                    return sample
            raise RuntimeError(f"timed out waiting for {description}")

        def arm_motion() -> None:
            send(device, MOTION_ARM_COMMANDS[0])
            send(device, MOTION_ARM_COMMANDS[1])
            wait_for_state(lambda sample: sample.hard_fault == 0, "hard_fault=0")
            send(device, MOTION_ARM_COMMANDS[2])
            wait_for_state(lambda sample: sample.enabled == 1 and sample.hard_fault == 0, "enabled=1")

        try:
            send(device, "STOP")
            send(device, "RAW_LOG,0")
            send(device, "TELEMETRY,1")
            send(device, "META")
            metadata_deadline = time.monotonic() + 1.0
            while time.monotonic() < metadata_deadline:
                if all(any(f"{key}=" in line for line in metadata_lines) for key in EXPECTED_METADATA):
                    break
                time.sleep(0.01)
            validate_firmware_metadata(metadata_lines)
            send(device, "TARE")
            send(device, f"RUN,{args.run_id_base}")
            time.sleep(0.25)

            # Stationary noise must never enable the motor.
            if args.stationary_s > 0.0:
                send(device, "RAW_LOG,1")
                time.sleep(args.stationary_s)
                send(device, "RAW_LOG,0")

            # With the pole locked downward, the normal pole-angle guard latches
            # at boot. Bypass is explicitly enabled before clearing that latch.
            arm_motion()
            for run_index, (plan_name, segments) in enumerate(plans, start=1):
                run_id = args.run_id_base + run_index
                send(device, f"RUN,{run_id}")
                send(device, "RAW_LOG,1")
                started = time.monotonic()
                actual_test_ms: float | None = None
                stopped_early = False
                test_pwm = 0
                coast_results: list[dict[str, object]] = []
                policy50_host_intervals_ms: list[float] = []
                policy50_actual_ms: float | None = None
                if policy50_mode:
                    hold_pwm(segments[0].pwm, segments[0].duration_ms)
                    policy50_actual_ms, stopped_early, policy50_host_intervals_ms = hold_policy50_slots(
                        segments[1:-1]
                    )
                    if not stopped_early:
                        hold_pwm(segments[-1].pwm, segments[-1].duration_ms)
                else:
                    for segment in segments:
                        if args.adaptive_deadzone and segment.pwm != 0:
                            test_pwm = segment.pwm
                            actual_test_ms, stopped_early = hold_deadzone_pwm(segment.pwm, segment.duration_ms)
                        elif args.expanded_deadzone:
                            actual_segment_ms, segment_stopped = hold_balanced_pwm(
                                segment.pwm, segment.duration_ms
                            )
                            if segment.pwm != 0:
                                test_pwm = segment.pwm
                                actual_test_ms = actual_segment_ms
                            if segment_stopped:
                                stopped_early = True
                                break
                        elif args.balanced_random or args.random_reversal_matrix:
                            _actual_segment_ms, segment_stopped = hold_balanced_pwm(segment.pwm, segment.duration_ms)
                            if segment_stopped:
                                stopped_early = True
                                break
                        elif args.controlled_reversal:
                            _actual_segment_ms, segment_stopped = hold_controlled_reversal_pwm(
                                segment.pwm, segment.duration_ms
                            )
                            if segment_stopped:
                                stopped_early = True
                                break
                        elif coast_mode and segment.pwm != 0:
                            _actual_segment_ms, coast_drive_reason = hold_coast_drive_pwm(
                                segment.pwm, segment.duration_ms
                            )
                            if coast_drive_reason == "safety_stop":
                                stopped_early = True
                                break
                        elif coast_mode and segment.duration_ms == COAST_MAX_OBSERVATION_MS:
                            coast_ms, coast_settled, coast_safety_stopped = hold_controlled_coast()
                            coast_results.append(
                                {
                                    "actual_ms": coast_ms,
                                    "settled": coast_settled,
                                    "safety_stopped": coast_safety_stopped,
                                }
                            )
                            if coast_safety_stopped:
                                stopped_early = True
                                break
                        else:
                            hold_pwm(segment.pwm, segment.duration_ms)
                if not args.adaptive_deadzone and not args.balanced_random and not args.random_reversal_matrix and not args.controlled_reversal and not coast_mode and not policy50_mode:
                    hold_pwm(0, 200)
                recentered = False
                trial_end = newest_state()
                if args.expanded_deadzone or args.balanced_random or args.random_reversal_matrix or args.controlled_reversal or coast_mode or policy50_mode:
                    should_recenter = balanced_random_recenter_required(
                        trial_end,
                        tolerance_counts=args.balanced_recenter_counts,
                        abort_counts=args.abort_counts,
                    )
                elif args.adaptive_deadzone:
                    should_recenter = deadzone_recenter_required(trial_end, abort_counts=args.abort_counts)
                else:
                    should_recenter = True
                if should_recenter:
                    if not recenter_samples_belong_in_training_log(
                        balanced_random=(
                            args.expanded_deadzone
                            or args.balanced_random
                            or args.random_reversal_matrix
                        ),
                        controlled_reversal=args.controlled_reversal,
                        controlled_coast=coast_mode,
                        controlled_policy50=policy50_mode,
                    ):
                        send(device, "RAW_LOG,0")
                    centered_count = recenter()
                    recentered = True
                else:
                    centered_count = trial_end.cart_count
                send(device, "RAW_LOG,0")
                pause_after_ticket = coast_mode or (
                    (
                        args.adaptive_deadzone
                        or args.expanded_deadzone
                        or args.balanced_random
                        or args.random_reversal_matrix
                        or args.controlled_reversal
                        or policy50_mode
                    )
                    and recentered
                )
                if pause_after_ticket:
                    send(device, "STOP")
                    wait_for_state(lambda sample: sample.enabled == 0, "enabled=0 after recenter")
                    print(
                        f"SETTLE run_id={run_id}; recentered={recentered}; motor STOP; "
                        f"settle pole downward for {args.settle_after_recenter_s:.1f} s",
                        flush=True,
                    )
                    time.sleep(args.settle_after_recenter_s)
                    if run_index < len(plans):
                        arm_motion()
                run_summaries.append(
                    {"run_id": run_id, "plan": plan_name,
                     "motion_ms": sum(segment.duration_ms for segment in segments),
                     "test_pwm": test_pwm,
                     "planned_test_ms": 500 if (args.adaptive_deadzone or args.expanded_deadzone) else None,
                     "actual_test_ms": actual_test_ms,
                     "stopped_early": stopped_early,
                     "complete": not stopped_early,
                     "coasts": coast_results,
                     "coast_settled_all": bool(coast_results) and all(
                         bool(result["settled"]) for result in coast_results
                     ),
                     "policy50_actual_ms": policy50_actual_ms,
                     "policy50_host_interval_min_ms": min(policy50_host_intervals_ms, default=None),
                     "policy50_host_interval_max_ms": max(policy50_host_intervals_ms, default=None),
                     "recentered_count": centered_count,
                     "recentered": recentered,
                     "elapsed_s": time.monotonic() - started}
                )
        finally:
            try:
                send(device, "STOP")
                send(device, "RAW_LOG,0")
                send(device, "ACTUATOR_TEST,0")
            finally:
                stop_reader.set()
                thread.join(timeout=1.0)
                log.flush()

    summary = {
        "port": port_name,
        "stationary_s": args.stationary_s,
        "adaptive_deadzone": args.adaptive_deadzone,
        "expanded_deadzone": args.expanded_deadzone,
        "balanced_random": args.balanced_random,
        "random_reversal_matrix": args.random_reversal_matrix,
        "controlled_reversal": args.controlled_reversal,
        "controlled_coast": args.controlled_coast,
        "expanded_coast": args.expanded_coast,
        "controlled_policy50": args.controlled_policy50,
        "expanded_policy50": args.expanded_policy50,
        "seed": args.seed,
        "only_plan": args.only_plan,
        "only_plan_prefix": args.only_plan_prefix,
        "only_plans": args.only_plans,
        "reversal_active_ms": args.reversal_active_ms,
        "reversal_parts": args.reversal_parts,
        "settle_after_recenter_s": args.settle_after_recenter_s,
        "run_id_base": args.run_id_base,
        "deadzone_stop_counts": args.deadzone_stop_counts,
        "abort_counts": args.abort_counts,
        "balanced_recenter_counts": args.balanced_recenter_counts,
        "balanced_stop_counts": args.balanced_stop_counts,
        "reversal_displacement_counts": args.reversal_displacement_counts,
        "coast_displacement_counts": args.coast_displacement_counts,
        "coast_min_ms": args.coast_min_ms,
        "coast_max_ms": args.coast_max_ms,
        "coast_settle_velocity_m_s": args.coast_settle_velocity_m_s,
        "coast_settle_ms": args.coast_settle_ms,
        "deadzone_strongest_only": args.deadzone_strongest_only,
        "runs": run_summaries,
        "plans": [{"name": name, "segments": [{"pwm": s.pwm, "duration_ms": s.duration_ms} for s in segments]}
                  for name, segments in plans],
    }
    (args.output_dir / "campaign_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
