from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "v3"))

from analyze_lowpass_sweep import causal_lowpass  # noqa: E402


def test_causal_lowpass_replays_esp32_equation_with_variable_dt() -> None:
    raw = np.array([0.0, 10.0, 10.0])
    dt = np.array([0.002, 0.002, 0.004])
    actual = causal_lowpass(raw, dt, tau_s=0.006)
    # alpha: 0.25 then 0.40; initial state follows firmware reset at zero.
    np.testing.assert_allclose(actual, [0.0, 2.5, 5.5])


def test_zero_tau_is_unfiltered_raw_velocity() -> None:
    raw = np.array([0.0, 1.0, -2.0, 3.0])
    np.testing.assert_array_equal(causal_lowpass(raw, np.full(4, 0.002), 0.0), raw)
