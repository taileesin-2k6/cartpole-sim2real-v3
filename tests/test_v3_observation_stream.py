import pytest

from scripts.v3.observation_stream import (
    PassiveSafetyError,
    StreamContinuityError,
    StreamContinuityGuard,
    parse_raw_line,
    require_passive_sample,
)


def test_parser_accepts_current_v3_raw_schema() -> None:
    line = "RAW,7,1002000,0,0,1001900,0,0,0,6,0.0001000,0.0333333,800,3.1415927,0.0000000,0,0,1,501,0"

    sample = parse_raw_line(line)

    assert sample.run_id == 7
    assert sample.sample_us == 1_002_000
    assert sample.cart_count == 6
    assert sample.pole_count == 800
    assert sample.enabled is False
    assert sample.pwm_applied == 0
    assert sample.cart_vel_m_s == pytest.approx(0.0333333)


def test_passive_capture_rejects_nonzero_motor_output() -> None:
    sample = parse_raw_line(
        "RAW,7,1002000,0,0,1001900,0,25,25,6,0.0001000,0.0,800,3.1415927,0.0,0,0,1,501,0"
    )

    with pytest.raises(PassiveSafetyError, match="pwm_applied=25"):
        require_passive_sample(sample)


def test_continuity_guard_aborts_instead_of_integrating_across_a_gap() -> None:
    first = parse_raw_line(
        "RAW,7,1000000,0,0,0,0,0,0,0,0.0,0.0,800,3.1415927,0.0,0,0,1,500,0"
    )
    gap = parse_raw_line(
        "RAW,7,1004000,0,0,0,0,0,0,12,0.0002,0.0,800,3.1415927,0.0,0,0,1,502,1"
    )
    guard = StreamContinuityGuard()
    guard.accept(first)

    with pytest.raises(StreamContinuityError, match="loop_count"):
        guard.accept(gap)
