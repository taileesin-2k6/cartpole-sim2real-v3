from __future__ import annotations

import numpy as np

from scripts.v3.actuator_training_weights import (
    high_to_low_reversal_multipliers,
    reversal_transition_multipliers,
)


def test_reversal_transition_weight_is_local_to_the_reversal_and_run() -> None:
    regime = np.asarray([4] * 8 + [4] * 4, dtype=np.uint8)
    run_id = np.asarray([1] * 8 + [2] * 4)
    sample_index = np.asarray(list(range(8)) + list(range(4)))
    duty = np.asarray([0.4, 0.4, 0.4, -0.4, -0.4, -0.4, -0.4, -0.4] + [0.3] * 4)

    weights = reversal_transition_multipliers(
        regime,
        run_id,
        sample_index,
        duty,
        transition_weight=5.0,
        before_steps=1,
        after_steps=2,
    )

    np.testing.assert_array_equal(
        weights,
        np.asarray([1, 1, 5, 5, 5, 5, 1, 1] + [1] * 4, dtype=np.float32),
    )


def test_non_reversal_regime_is_never_upweighted() -> None:
    weights = reversal_transition_multipliers(
        np.asarray([3, 3, 3]),
        np.asarray([1, 1, 1]),
        np.asarray([0, 1, 2]),
        np.asarray([0.5, -0.5, -0.5]),
        transition_weight=5.0,
    )

    np.testing.assert_array_equal(weights, np.ones(3, dtype=np.float32))


def test_high_to_low_weight_targets_only_moving_high_to_opposite_low() -> None:
    # Run 1 qualifies: +710 -> -290 while moving right. Run 2 has the same
    # commands but moves against the incoming command and must stay unweighted.
    regime = np.asarray([4] * 10, dtype=np.uint8)
    run_id = np.asarray([1] * 5 + [2] * 5)
    sample_index = np.asarray([0, 1, 2, 3, 4] * 2)
    duty = np.asarray([710, 710, -290, -290, -290] * 2, dtype=np.float64) / 1023.0
    velocity = np.asarray([0.10, 0.08, 0.04, 0.00, -0.03] + [-0.10] * 5)

    weights = high_to_low_reversal_multipliers(
        regime,
        run_id,
        sample_index,
        duty,
        velocity,
        transition_weight=1.5,
        before_steps=1,
        after_steps=2,
    )

    np.testing.assert_array_equal(
        weights,
        np.asarray([1.0, 1.5, 1.5, 1.5, 1.5] + [1.0] * 5, dtype=np.float32),
    )


def test_high_to_low_weight_rejects_low_to_high_and_below_deadzone_targets() -> None:
    regime = np.asarray([4] * 8, dtype=np.uint8)
    run_id = np.ones(8, dtype=np.int64)
    sample_index = np.arange(8)
    duty = np.asarray([310, 310, -690, -690, 710, 710, -150, -150], dtype=np.float64) / 1023.0
    velocity = np.asarray([0.1, 0.1, 0.1, -0.1, 0.1, 0.1, 0.1, 0.1])

    weights = high_to_low_reversal_multipliers(
        regime,
        run_id,
        sample_index,
        duty,
        velocity,
        transition_weight=1.5,
    )

    np.testing.assert_array_equal(weights, np.ones(8, dtype=np.float32))
