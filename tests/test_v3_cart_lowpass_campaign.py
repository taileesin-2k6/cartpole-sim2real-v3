from __future__ import annotations

import sys
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "v3"))

from collect_cart_lowpass import (  # noqa: E402
    CART_LOW_PASS_SEGMENTS,
    MOTION_ARM_COMMANDS,
    RecenterController,
    PwmSegment,
    StateSample,
    parse_state,
    multilevel_campaign,
    extended_validation_campaign,
    adaptive_deadzone_campaign,
    expanded_deadzone_campaign,
    balanced_random_campaign,
    balanced_random_recenter_required,
    balanced_random_motion_limit_reached,
    controlled_reversal_campaign,
    random_reversal_matrix_campaign,
    controlled_reversal_motion_limit_reached,
    controlled_coast_campaign,
    expanded_coast_campaign,
    controlled_coast_motion_limit_reached,
    controlled_coast_drive_limit_reason,
    controlled_policy50_campaign,
    expanded_policy50_campaign,
    recenter_samples_belong_in_training_log,
    deadzone_motion_limit_reached,
    deadzone_recenter_required,
)


def test_random_reversal_matrix_splits_each_mapping_into_three_guarded_parts() -> None:
    plans = random_reversal_matrix_campaign(seed=20260713)

    assert len(plans) == 36
    assert plans == random_reversal_matrix_campaign(seed=20260713)
    assert plans != random_reversal_matrix_campaign(seed=20260714)
    assert {name for name, _ in plans} == {
        f"{source}_to_{target}_part_{part}"
        for source in ("low", "medium", "high")
        for target in ("deadzone", "low", "medium", "high")
        for part in (1, 2, 3)
    }
    active_by_mapping: dict[str, int] = {}
    for _, segments in plans:
        assert segments[0].pwm == 0 and segments[-1].pwm == 0
        assert all(segment.duration_ms % 20 == 0 for segment in segments)
        nonzero = [segment for segment in segments if segment.pwm]
        positive_ms = sum(segment.duration_ms for segment in nonzero if segment.pwm > 0)
        negative_ms = sum(segment.duration_ms for segment in nonzero if segment.pwm < 0)
        assert positive_ms == negative_ms
        assert positive_ms + negative_ms >= 5_000
        direct_reversals = sum(
            left.pwm * right.pwm < 0
            for left, right in zip(segments, segments[1:])
        )
        assert direct_reversals >= 4
    for name, segments in plans:
        mapping = name.rsplit("_part_", 1)[0]
        active_by_mapping[mapping] = active_by_mapping.get(mapping, 0) + sum(
            segment.duration_ms for segment in segments if segment.pwm
        )
    assert len(active_by_mapping) == 12
    assert all(active_ms >= 15_000 for active_ms in active_by_mapping.values())


def test_random_reversal_matrix_is_available_through_guarded_plan_only_cli(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "v3" / "collect_cart_lowpass.py"),
            "--output-dir", str(tmp_path / "reversal_matrix"),
            "--random-reversal-matrix",
            "--seed", "20260713",
            "--stationary-s", "0",
            "--plan-only",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "motion runs: 36" in completed.stdout
    assert "12 directed mappings x 3 guarded parts; >=15.0 s active PWM/mapping" in completed.stdout
    assert "active motion stop: 6000 counts (10 cm)" in completed.stdout


def test_random_reversal_matrix_cli_can_rerun_one_named_guarded_part(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "v3" / "collect_cart_lowpass.py"),
            "--output-dir", str(tmp_path / "reversal_patch"),
            "--random-reversal-matrix",
            "--seed", "20260714",
            "--only-plan", "high_to_high_part_1",
            "--stationary-s", "0",
            "--plan-only",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "motion runs: 1" in completed.stdout
    assert "high_to_high_part_1:" in completed.stdout
    assert "high_to_high_part_2:" not in completed.stdout


def test_random_reversal_matrix_cli_can_make_two_short_high_high_patch_parts(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "v3" / "collect_cart_lowpass.py"),
            "--output-dir", str(tmp_path / "reversal_short_patch"),
            "--random-reversal-matrix",
            "--seed", "20260715",
            "--reversal-active-ms", "5000",
            "--reversal-parts", "2",
            "--only-plan-prefix", "high_to_high_",
            "--stationary-s", "0",
            "--plan-only",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "motion runs: 2" in completed.stdout
    assert "high_to_high_part_1:" in completed.stdout
    assert "high_to_high_part_2:" in completed.stdout
    assert "high_to_high_part_3:" not in completed.stdout


def test_random_reversal_matrix_samples_only_the_named_continuous_pwm_bands() -> None:
    ranges = {
        "deadzone": {1: (170, 197), -1: (150, 169)},
        "low": {1: (198, 360), -1: (170, 340)},
        "medium": {1: (361, 600), -1: (341, 590)},
        "high": {1: (601, 910), -1: (591, 910)},
    }
    for name, segments in random_reversal_matrix_campaign(seed=11):
        mapping = name.rsplit("_part_", 1)[0]
        source_band, target_band = mapping.split("_to_")
        for source, target in zip(segments, segments[1:]):
            if not source.pwm or not target.pwm or source.pwm * target.pwm >= 0:
                continue
            source_sign = 1 if source.pwm > 0 else -1
            target_sign = 1 if target.pwm > 0 else -1
            assert ranges[source_band][source_sign][0] <= abs(source.pwm) <= ranges[source_band][source_sign][1]
            assert ranges[target_band][target_sign][0] <= abs(target.pwm) <= ranges[target_band][target_sign][1]


def test_random_reversal_matrix_pairs_left_and_right_by_relative_band_strength() -> None:
    ranges = {
        "deadzone": {1: (170, 197), -1: (150, 169)},
        "low": {1: (198, 360), -1: (170, 340)},
        "medium": {1: (361, 600), -1: (341, 590)},
        "high": {1: (601, 910), -1: (591, 910)},
    }
    for name, segments in random_reversal_matrix_campaign(seed=11):
        mapping = name.rsplit("_part_", 1)[0]
        source_band, target_band = mapping.split("_to_")
        nonzero = [segment for segment in segments if segment.pwm]
        for first, second, third, fourth in zip(
            nonzero[0::4], nonzero[1::4], nonzero[2::4], nonzero[3::4]
        ):
            assert first.pwm > 0 and second.pwm < 0
            assert third.pwm < 0 and fourth.pwm > 0
            for positive, negative, band in (
                (first.pwm, third.pwm, source_band),
                (fourth.pwm, second.pwm, target_band),
            ):
                right_lo, right_hi = ranges[band][1]
                left_lo, left_hi = ranges[band][-1]
                right_fraction = (positive - right_lo) / (right_hi - right_lo)
                left_fraction = (abs(negative) - left_lo) / (left_hi - left_lo)
                assert abs(right_fraction - left_fraction) <= 0.06


def test_controlled_policy50_has_six_balanced_blocks_at_exact_twenty_ms() -> None:
    plans = controlled_policy50_campaign(seed=20260713)

    assert len(plans) == 6
    assert plans == controlled_policy50_campaign(seed=20260713)
    assert plans != controlled_policy50_campaign(seed=20260714)
    expected_levels = {
        0, 50, -50, 100, -100, 150, -130, 180, -160, 198, -170,
        220, -200, 310, -290, 510, -490, 710, -690, 910, -910,
    }
    for _, segments in plans:
        slots = segments[1:-1]
        assert len(slots) == 84
        assert all(segment.duration_ms == 20 for segment in slots)
        assert set(segment.pwm for segment in slots) == expected_levels
        assert sum(segment.duration_ms for segment in slots if segment.pwm > 0) == 800
        assert sum(segment.duration_ms for segment in slots if segment.pwm < 0) == 800
        assert sum(segment.duration_ms for segment in slots if segment.pwm == 0) == 80


def test_expanded_policy50_balances_every_directed_state_transition_eight_times() -> None:
    plans = expanded_policy50_campaign(seed=20260714)

    assert len(plans) == 16
    assert plans == expanded_policy50_campaign(seed=20260714)
    assert plans != expanded_policy50_campaign(seed=20260715)

    def state_name(pwm: int) -> str:
        if pwm == 0:
            return "zero"
        magnitude = abs(pwm)
        direction = "right" if pwm > 0 else "left"
        if magnitude <= (169 if pwm > 0 else 149):
            band = "subdead"
        elif magnitude <= (197 if pwm > 0 else 169):
            band = "deadzone"
        elif magnitude <= (360 if pwm > 0 else 340):
            band = "low"
        elif magnitude <= (600 if pwm > 0 else 590):
            band = "medium"
        else:
            band = "high"
        return f"{band}_{direction}"

    transitions: dict[tuple[str, str], int] = {}
    observed_states: set[str] = set()
    for _, segments in plans:
        assert segments[0] == PwmSegment(0, 200)
        assert segments[-1] == PwmSegment(0, 300)
        slots = segments[1:-1]
        assert len(slots) in (61, 62)
        assert all(slot.duration_ms == 20 for slot in slots)
        states = [state_name(slot.pwm) for slot in slots]
        observed_states.update(states)
        for source, target in zip(states, states[1:]):
            transitions[(source, target)] = transitions.get((source, target), 0) + 1

    assert len(observed_states) == 11
    assert len(transitions) == 121
    assert set(transitions.values()) == {8}


def test_controlled_policy50_is_available_through_plan_only_cli(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "v3" / "collect_cart_lowpass.py"),
            "--output-dir", str(tmp_path / "policy50"),
            "--controlled-policy50",
            "--seed", "20260713",
            "--stationary-s", "0",
            "--plan-only",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "motion runs: 6" in completed.stdout
    assert "policy slot: exactly 20 ms (50 Hz)" in completed.stdout
    assert "40 positive, 40 negative, 4 zero slots/block" in completed.stdout


def test_expanded_policy50_is_available_through_guarded_plan_only_cli(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "v3" / "collect_cart_lowpass.py"),
            "--output-dir", str(tmp_path / "expanded_policy50"),
            "--expanded-policy50",
            "--seed", "20260714",
            "--stationary-s", "0",
            "--plan-only",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "motion runs: 16" in completed.stdout
    assert "expanded policy50: all 121 directed state transitions x 8" in completed.stdout
    assert "policy slot: exactly 20 ms (50 Hz)" in completed.stdout
    assert "active motion stop: 6000 counts (10 cm)" in completed.stdout


def test_controlled_coast_run4_has_six_balanced_shuffled_tickets() -> None:
    plans = controlled_coast_campaign(seed=20260713)

    assert len(plans) == 6
    assert plans == controlled_coast_campaign(seed=20260713)
    assert plans != controlled_coast_campaign(seed=20260714)
    assert {name for name, _ in plans} == {
        "coast_low", "coast_low_strong", "coast_medium",
        "coast_medium_strong", "coast_high", "coast_extreme",
    }
    assert max(segment.pwm for _, segments in plans for segment in segments) == 910
    assert min(segment.pwm for _, segments in plans for segment in segments) == -910
    for _, segments in plans:
        positive_ms = sum(segment.duration_ms for segment in segments if segment.pwm > 0)
        negative_ms = sum(segment.duration_ms for segment in segments if segment.pwm < 0)
        assert positive_ms == negative_ms
        assert [(segment.pwm, segment.duration_ms) for segment in segments if segment.pwm == 0] == [
            (0, 200), (0, 1200), (0, 200), (0, 1200), (0, 200),
        ]


def test_expanded_coast_has_36_balanced_continuous_band_events() -> None:
    plans = expanded_coast_campaign(seed=20260714)

    assert len(plans) == 36
    assert plans == expanded_coast_campaign(seed=20260714)
    assert plans != expanded_coast_campaign(seed=20260715)
    ranges = {
        "low": {1: (198, 360), -1: (170, 340), "duration": (300, 500)},
        "medium": {1: (361, 600), -1: (341, 590), "duration": (140, 300)},
        "high": {1: (601, 910), -1: (591, 910), "duration": (60, 160)},
    }
    counts: dict[tuple[str, int], int] = {}
    for name, segments in plans:
        assert len(segments) == 4
        assert [(segments[0].pwm, segments[0].duration_ms),
                (segments[2].pwm, segments[2].duration_ms),
                (segments[3].pwm, segments[3].duration_ms)] == [
            (0, 200), (0, 1200), (0, 200)
        ]
        drive = segments[1]
        band = name.split("_")[2]
        sign = 1 if drive.pwm > 0 else -1
        counts[(band, sign)] = counts.get((band, sign), 0) + 1
        lo, hi = ranges[band][sign]
        duration_lo, duration_hi = ranges[band]["duration"]
        assert lo <= abs(drive.pwm) <= hi
        assert duration_lo <= drive.duration_ms <= duration_hi
        assert drive.duration_ms % 20 == 0
    assert counts == {
        (band, sign): 6 for band in ("low", "medium", "high") for sign in (1, -1)
    }


def test_expanded_coast_is_available_through_guarded_plan_only_cli(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "v3" / "collect_cart_lowpass.py"),
            "--output-dir", str(tmp_path / "expanded_coast"),
            "--expanded-coast",
            "--seed", "20260714",
            "--stationary-s", "0",
            "--plan-only",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "motion runs: 36" in completed.stdout
    assert "expanded coast: 12 low + 12 medium + 12 high events" in completed.stdout
    assert "balanced: 6 right + 6 left per band" in completed.stdout
    assert "coast displacement stop: 3600 counts (6 cm)" in completed.stdout


def test_expanded_coast_cli_can_patch_multiple_exact_event_names(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "v3" / "collect_cart_lowpass.py"),
            "--output-dir", str(tmp_path / "expanded_coast_patch"),
            "--expanded-coast",
            "--seed", "20260714",
            "--only-plans", "coast_expanded_medium_right_01,coast_expanded_high_left_05",
            "--stationary-s", "0",
            "--plan-only",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "motion runs: 2" in completed.stdout
    assert "coast_expanded_medium_right_01:" in completed.stdout
    assert "coast_expanded_high_left_05:" in completed.stdout


def test_controlled_coast_stops_after_six_centimeters_or_absolute_guard() -> None:
    assert controlled_coast_motion_limit_reached(start_count=500, sample=state(4_099)) is False
    assert controlled_coast_motion_limit_reached(start_count=500, sample=state(4_100)) is True
    assert controlled_coast_motion_limit_reached(start_count=-500, sample=state(-4_100)) is True
    assert controlled_coast_motion_limit_reached(start_count=5_900, sample=state(5_999)) is False
    assert controlled_coast_motion_limit_reached(start_count=5_900, sample=state(6_000)) is True

    for unsafe in (state(0, fault=1), state(8_401)):
        try:
            controlled_coast_motion_limit_reached(start_count=0, sample=unsafe)
        except RuntimeError:
            pass
        else:
            raise AssertionError("unsafe coast state must abort")


def test_coast_drive_at_four_centimeters_transitions_to_zero_instead_of_rejecting_run() -> None:
    assert controlled_coast_drive_limit_reason(start_count=500, sample=state(2_899)) is None
    assert controlled_coast_drive_limit_reason(start_count=500, sample=state(2_900)) == "begin_coast"
    assert controlled_coast_drive_limit_reason(start_count=5_900, sample=state(6_000)) == "safety_stop"

    for unsafe in (state(0, fault=1), state(8_401)):
        try:
            controlled_coast_drive_limit_reason(start_count=0, sample=unsafe)
        except RuntimeError:
            pass
        else:
            raise AssertionError("unsafe coast drive state must abort campaign")


def test_controlled_coast_run4_is_available_through_plan_only_cli(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "v3" / "collect_cart_lowpass.py"),
            "--output-dir", str(tmp_path / "run4"),
            "--controlled-coast",
            "--seed", "20260713",
            "--stationary-s", "0",
            "--plan-only",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "motion runs: 6" in completed.stdout
    assert "adaptive coast: 600..1200 ms" in completed.stdout
    assert "coast displacement stop: 3600 counts (6 cm)" in completed.stdout


def test_controlled_reversal_run3_has_eleven_balanced_shuffled_tickets() -> None:
    plans = controlled_reversal_campaign(seed=20260713)

    assert len(plans) == 11
    assert plans == controlled_reversal_campaign(seed=20260713)
    assert plans != controlled_reversal_campaign(seed=20260714)
    assert max(segment.pwm for _, segments in plans for segment in segments) == 910
    assert min(segment.pwm for _, segments in plans for segment in segments) == -910
    for _, segments in plans:
        positive_ms = sum(segment.duration_ms for segment in segments if segment.pwm > 0)
        negative_ms = sum(segment.duration_ms for segment in segments if segment.pwm < 0)
        assert positive_ms == negative_ms
        nonzero = [segment.pwm for segment in segments if segment.pwm]
        assert any(left * right < 0 for left, right in zip(nonzero, nonzero[1:]))


def test_controlled_reversal_run3_uses_approved_prep_and_observation_times() -> None:
    plans = dict(controlled_reversal_campaign(seed=20260713))

    expected = {
        "same_low": (220, -200, 400, 120),
        "same_low_strong": (310, -290, 350, 120),
        "same_medium": (410, -390, 250, 100),
        "same_medium_strong": (510, -490, 150, 80),
        "same_high": (710, -690, 100, 60),
        "same_extreme": (910, -910, 50, 50),
    }
    for name, (right, left, prep_ms, observation_ms) in expected.items():
        assert [(segment.pwm, segment.duration_ms) for segment in plans[name]] == [
            (0, 120),
            (right, prep_ms),
            (left, observation_ms),
            (0, 200),
            (left, prep_ms),
            (right, observation_ms),
            (0, 200),
        ]


def test_controlled_reversal_stops_at_four_centimeters_or_absolute_guard() -> None:
    assert controlled_reversal_motion_limit_reached(start_count=500, sample=state(2_899)) is False
    assert controlled_reversal_motion_limit_reached(start_count=500, sample=state(2_900)) is True
    assert controlled_reversal_motion_limit_reached(start_count=-500, sample=state(-2_900)) is True
    assert controlled_reversal_motion_limit_reached(start_count=0, sample=state(5_999)) is True

    for unsafe in (state(0, fault=1), state(8_401)):
        try:
            controlled_reversal_motion_limit_reached(start_count=0, sample=unsafe)
        except RuntimeError:
            pass
        else:
            raise AssertionError("unsafe Run 3 state must abort")


def test_controlled_reversal_run3_is_available_through_plan_only_cli(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "v3" / "collect_cart_lowpass.py"),
            "--output-dir", str(tmp_path / "run3"),
            "--controlled-reversal",
            "--seed", "20260713",
            "--stationary-s", "0",
            "--plan-only",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "motion runs: 11" in completed.stdout
    assert "per-segment displacement stop: 2400 counts (4 cm)" in completed.stdout
    assert "active motion stop: 6000 counts (10 cm)" in completed.stdout


def test_balanced_random_run2_has_requested_band_time_and_equal_direction_exposure() -> None:
    plans = balanced_random_campaign(seed=20260713)

    active_ms_by_band: dict[str, int] = {}
    for name, segments in plans:
        band = name.split("_block_", 1)[0]
        positive_ms = sum(segment.duration_ms for segment in segments if segment.pwm > 0)
        negative_ms = sum(segment.duration_ms for segment in segments if segment.pwm < 0)
        assert positive_ms == negative_ms
        active_ms_by_band[band] = active_ms_by_band.get(band, 0) + positive_ms + negative_ms

    assert active_ms_by_band == {
        "low": 20_000,
        "medium": 20_000,
        "high": 12_000,
        "very_high": 8_000,
    }
    assert len(plans) == 17
    assert plans == balanced_random_campaign(seed=20260713)
    assert plans != balanced_random_campaign(seed=20260714)


def test_balanced_random_recenters_only_after_one_centimeter() -> None:
    assert balanced_random_recenter_required(state(600)) is False
    assert balanced_random_recenter_required(state(-600)) is False
    assert balanced_random_recenter_required(state(601)) is True
    assert balanced_random_recenter_required(state(-601)) is True


def test_balanced_random_stops_active_block_at_ten_centimeters() -> None:
    assert balanced_random_motion_limit_reached(state(5_999)) is False
    assert balanced_random_motion_limit_reached(state(-5_999)) is False
    assert balanced_random_motion_limit_reached(state(6_000)) is True
    assert balanced_random_motion_limit_reached(state(-6_000)) is True

    for unsafe in (state(0, fault=1), state(8_401)):
        try:
            balanced_random_motion_limit_reached(unsafe)
        except RuntimeError:
            pass
        else:
            raise AssertionError("unsafe Run 2 state must abort")


def test_balanced_random_run2_is_available_through_plan_only_cli(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "v3" / "collect_cart_lowpass.py"),
            "--output-dir", str(tmp_path / "run2"),
            "--balanced-random",
            "--seed", "20260713",
            "--stationary-s", "0",
            "--plan-only",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "motion runs: 17" in completed.stdout
    assert "recenter after block when |cart| > 600 counts" in completed.stdout


def test_balanced_random_excludes_recenter_motion_from_training_log() -> None:
    assert recenter_samples_belong_in_training_log(balanced_random=True) is False
    assert recenter_samples_belong_in_training_log(balanced_random=False) is True


def test_cart_lowpass_run_has_exact_bounded_excitation_plan() -> None:
    assert [(segment.pwm, segment.duration_ms) for segment in CART_LOW_PASS_SEGMENTS] == [
        (0, 500),
        (310, 150),
        (0, 500),
        (-290, 150),
        (0, 500),
        (410, 100),
        (0, 400),
        (-390, 100),
        (0, 400),
    ]
    assert sum(segment.duration_ms for segment in CART_LOW_PASS_SEGMENTS) == 2800


def state(count: int, velocity: float = 0.0, fault: int = 0) -> StateSample:
    return StateSample(
        sample_us=1,
        sequence_id=1,
        cart_count=count,
        cart_pos_m=count / 60000.0,
        cart_vel_m_s=velocity,
        pole_angle_rad=3.14,
        pole_vel_rad_s=0.0,
        pwm_applied=0,
        enabled=1,
        hard_fault=fault,
    )


def test_recenter_drives_toward_original_tare_zero_and_settles() -> None:
    controller = RecenterController()
    assert controller.command(state(3000)) == -200
    assert controller.command(state(-3000)) == 220
    assert controller.command(state(100, velocity=0.03)) == 0
    for _ in range(10):
        assert controller.command(state(100, velocity=0.005)) == 0
    assert controller.settled


def test_recenter_rejects_fault_or_unsafe_position() -> None:
    controller = RecenterController()
    for sample in (state(1, fault=1), state(10801)):
        try:
            controller.command(sample)
        except RuntimeError:
            pass
        else:
            raise AssertionError("unsafe recenter state must abort")


def test_state_parser_accepts_v3_firmware_schema_and_rejects_noise() -> None:
    sample = parse_state("STATE,123,7,-600,-0.0100000,-0.0200000,3.1400000,0.1,-200,1,0")
    assert sample is not None
    assert sample.cart_count == -600
    assert sample.pwm_applied == -200
    assert parse_state("V3_ACK,enabled=1") is None
    assert parse_state("STATE,too,few,fields") is None


def test_locked_pole_motion_clears_boot_latch_only_after_test_mode() -> None:
    assert MOTION_ARM_COMMANDS == ("ACTUATOR_TEST,1", "CLEAR_FAULT", "ENABLE")


def test_multilevel_campaign_has_five_levels_and_three_recentered_runs_each() -> None:
    plans = multilevel_campaign(repeats=3)
    assert len(plans) == 15
    assert [max(segment.pwm for segment in plans[index][1]) for index in (0, 3, 6, 9, 12)] == [220, 260, 310, 410, 510]
    assert all(plan[-1].pwm == 0 for _, plan in plans)


def test_extended_validation_has_24_low_to_high_bounded_runs() -> None:
    plans = extended_validation_campaign(repeats=2)
    assert len(plans) == 24
    assert plans[0][0] == "pwm_220_200_ms_270_repeat_1"
    assert plans[-1][0] == "pwm_710_690_ms_110_repeat_2"
    assert all(-690 <= segment.pwm <= 710 for _, plan in plans for segment in plan)
    assert all(plan[-1].pwm == 0 for _, plan in plans)


def test_adaptive_deadzone_campaign_checks_each_direction_separately_and_ends_at_zero() -> None:
    plans = adaptive_deadzone_campaign()

    assert len(plans) == 22
    assert [next(segment.pwm for segment in segments if segment.pwm) for _, segments in plans] == [
        140, -120, 170, -150, 185, -160, 190, -165,
        195, -168, 198, -170, 202, -172, 205, -175,
        210, -180, 220, -200, 260, -240,
    ]
    assert all(segments[-1].pwm == 0 for _, segments in plans)
    assert all(max(abs(segment.pwm) for segment in segments) <= 260 for _, segments in plans)
    assert all(
        next(segment.duration_ms for segment in segments if segment.pwm) == 500
        for _, segments in plans
    )

    strongest = adaptive_deadzone_campaign(strongest_only=True)
    assert [next(segment.pwm for segment in segments if segment.pwm) for _, segments in strongest] == [260, -240]


def test_expanded_deadzone_campaign_uses_fixed_step_sweeps_with_full_length_blocks() -> None:
    plans = expanded_deadzone_campaign(seed=20260714)

    assert len(plans) == 100
    assert plans == expanded_deadzone_campaign(seed=20260714)
    assert plans == expanded_deadzone_campaign(seed=20260715)
    active_by_band_direction: dict[tuple[str, str], list[int]] = {}
    for name, segments in plans:
        _, _, band, direction, *_ = name.split("_")
        active_by_band_direction.setdefault((band, direction), []).append(segments[1].pwm)
        assert [(segment.duration_ms) for segment in segments] == [200, 500, 500]
        assert segments[0].pwm == 0
        assert segments[2].pwm == 0
        assert segments[1].pwm > 0 if direction == "right" else segments[1].pwm < 0

    assert active_by_band_direction == {
        ("verylow", "right"): [*range(1, 119, 8), 118],
        ("verylow", "left"): [-value for value in [*range(1, 102, 8), 101]],
        ("middle", "right"): [*range(119, 178, 5), 177],
        ("middle", "left"): [-value for value in [*range(102, 150, 5), 149]],
        ("near", "right"): [*range(178, 198, 2), 197],
        ("near", "left"): [-value for value in [*range(150, 170, 2), 169]],
        ("above", "right"): list(range(198, 221, 2)),
        ("above", "left"): [-value for value in range(170, 193, 2)],
    }


def test_expanded_deadzone_is_available_as_guarded_plan_only_cli(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "v3" / "collect_cart_lowpass.py"),
            "--output-dir", str(tmp_path / "expanded_deadzone"),
            "--expanded-deadzone",
            "--stationary-s", "0",
            "--plan-only",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "expanded deadzone fixed sweep: 52 right + 48 left full-length blocks" in completed.stdout
    assert "steps: very low 8 PWM, middle 5 PWM, near 2 PWM, above 2 PWM" in completed.stdout
    assert "block timing: PWM 0 200 ms, test PWM 500 ms, PWM 0 500 ms" in completed.stdout
    assert "no 1 cm pulse cutoff; recenter only after the completed block" in completed.stdout
    assert "active motion stop: 6000 counts (10 cm)" in completed.stdout


def test_deadzone_only_recenters_after_cart_leaves_center_tolerance() -> None:
    assert deadzone_recenter_required(state(120)) is False
    assert deadzone_recenter_required(state(-120)) is False
    assert deadzone_recenter_required(state(121)) is True
    assert deadzone_recenter_required(state(-121)) is True

    for unsafe in (state(0, fault=1), state(10801)):
        try:
            deadzone_recenter_required(unsafe)
        except RuntimeError:
            pass
        else:
            raise AssertionError("unsafe state must abort before recenter")


def test_deadzone_500ms_pulse_stops_early_after_two_millimeters() -> None:
    assert deadzone_motion_limit_reached(start_count=500, sample=state(619)) is False
    assert deadzone_motion_limit_reached(start_count=500, sample=state(620)) is True
    assert deadzone_motion_limit_reached(start_count=-500, sample=state(-620)) is True

    for unsafe in (state(0, fault=1), state(10801)):
        try:
            deadzone_motion_limit_reached(start_count=0, sample=unsafe)
        except RuntimeError:
            pass
        else:
            raise AssertionError("unsafe state must abort the active pulse")
