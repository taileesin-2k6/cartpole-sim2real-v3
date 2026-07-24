from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/v3"))

from train_actuator_residual import stratified_mass_by_run, validation_mass_grid  # noqa: E402


def test_mass_sampler_keeps_one_value_for_every_complete_run() -> None:
    run_ids = np.repeat(np.arange(8), 5)
    sampled = stratified_mass_by_run(
        run_ids,
        minimum_kg=0.325,
        maximum_kg=0.360,
        bins=5,
        seed=7,
        epoch=2,
    ).reshape(-1)

    assert sampled.min() >= 0.325
    assert sampled.max() <= 0.360
    for run_id in np.unique(run_ids):
        assert np.unique(sampled[run_ids == run_id]).size == 1


def test_mass_sampler_balances_runs_across_four_bins() -> None:
    run_ids = np.arange(50)
    sampled = stratified_mass_by_run(
        run_ids,
        minimum_kg=0.325,
        maximum_kg=0.360,
        bins=5,
        seed=11,
        epoch=0,
    ).reshape(-1)
    bin_ids = np.minimum(((sampled - 0.325) / 0.007).astype(int), 4)

    assert np.bincount(bin_ids, minlength=5).tolist() == [10, 10, 10, 10, 10]


def test_mass_sampler_is_deterministic_per_seed_and_epoch() -> None:
    run_ids = np.arange(12)
    kwargs = dict(minimum_kg=0.325, maximum_kg=0.360, bins=5, seed=17)
    first = stratified_mass_by_run(run_ids, epoch=3, **kwargs)
    again = stratified_mass_by_run(run_ids, epoch=3, **kwargs)
    next_epoch = stratified_mass_by_run(run_ids, epoch=4, **kwargs)

    assert first == pytest.approx(again)
    assert not np.allclose(first, next_epoch)


def test_validation_grid_contains_five_bin_boundaries_and_rough_nominal() -> None:
    assert validation_mass_grid(0.325, 0.348, 0.360, 5) == pytest.approx(
        (0.325, 0.332, 0.339, 0.346, 0.348, 0.353, 0.360)
    )
