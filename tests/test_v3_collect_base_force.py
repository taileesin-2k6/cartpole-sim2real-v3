from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "v3"))

from collect_base_force import COMMISSION_PULSES, FORCE_LIMIT_PULSES, FULL_PULSES, parse_state, pulse_plan  # noqa: E402


def test_campaign_bounds_and_commissioning_requested_durations() -> None:
    assert COMMISSION_PULSES == ((350, 500), (-350, 500), (910, 150), (-910, 150))
    assert all(-910 <= pwm <= 910 and 20 <= duration <= 120 for pwm, duration in FULL_PULSES)
    assert pulse_plan("full", 2) == list(FULL_PULSES) * 2


def test_force_limit_campaign_alternates_five_trials_per_direction() -> None:
    plan = pulse_plan("force-limit", 5)
    assert FORCE_LIMIT_PULSES == ((910, 150), (-910, 150))
    assert plan == [(910, 150), (-910, 150)] * 5


def test_parse_v3_state() -> None:
    state = parse_state("STATE,100,3,12,0.0002,0.001,3.1415,0.02,0,1,0")
    assert state is not None
    assert state.cart_count == 12
    assert state.pole_angle_rad == 3.1415
    assert state.hard_fault == 0
