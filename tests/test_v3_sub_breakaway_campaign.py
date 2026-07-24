from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "v3"))

from collect_sub_breakaway import (  # noqa: E402
    LEFT_TEST_PWM,
    RIGHT_TEST_PWM,
    campaign,
)


def test_sub_breakaway_levels_match_approved_campaign() -> None:
    assert RIGHT_TEST_PWM == (100, 150, 180)
    assert LEFT_TEST_PWM == (-80, -130, -160)


def test_each_test_level_is_paired_with_coast_for_three_repeats() -> None:
    trials = campaign(3)
    assert len(trials) == 36
    for direction, levels in (("right", RIGHT_TEST_PWM), ("left", LEFT_TEST_PWM)):
        selected = [(pwm, repeat) for trial_direction, pwm, repeat in trials if trial_direction == direction]
        for repeat in range(1, 4):
            repeat_pwm = [pwm for pwm, item_repeat in selected if item_repeat == repeat]
            assert repeat_pwm.count(0) == 3
            assert sorted(pwm for pwm in repeat_pwm if pwm != 0) == sorted(levels)


def test_even_repeat_reverses_level_order_to_reduce_time_bias() -> None:
    trials = campaign(2)
    right_nonzero = [pwm for direction, pwm, repeat in trials if direction == "right" and repeat == 2 and pwm]
    left_nonzero = [pwm for direction, pwm, repeat in trials if direction == "left" and repeat == 2 and pwm]
    assert right_nonzero == [180, 150, 100]
    assert left_nonzero == [-160, -130, -80]
