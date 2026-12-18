import numpy as np
import pytest
from benchmarks.per_point import save_per_point
from benchmarks.scripts.bootstrap_ci import bca_interval
from benchmarks.scripts.bootstrap_ci import bootstrap_across_datasets
from benchmarks.scripts.bootstrap_ci import bootstrap_within_dataset
from benchmarks.scripts.bootstrap_ci import dataset_units
from benchmarks.scripts.bootstrap_ci import paired_folds
from benchmarks.scripts.bootstrap_ci import statistics
from scipy.stats import bootstrap


def _write_cell(eval_dir, dataset, space, folds):
    """Persist {fold: (crps, test_idx)} the way an evaluation run would."""
    save_per_point(
        eval_dir / "per_point" / f"{dataset}__{space}.npz",
        {fold: {"crps": crps, "pit": crps.reshape(-1, 1), "test_idx": idx} for fold, (crps, idx) in folds.items()},
    )


def test_bca_matches_scipy_for_a_sample_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(size=40)
    n_boot = 100_000

    draws = rng.integers(0, x.size, size=(n_boot, x.size))
    mine = bca_interval(
        float(x.mean()),
        x[draws].mean(axis=1),
        (x.sum() - x) / (x.size - 1),
        0.05,
    )
    reference = bootstrap(
        (x,),
        np.mean,
        method="BCa",
        n_resamples=n_boot,
        random_state=np.random.default_rng(1),
    )

    low, high = reference.confidence_interval
    tolerance = 0.02 * (high - low)
    assert mine["ci_low"] == pytest.approx(low, abs=tolerance)
    assert mine["ci_high"] == pytest.approx(high, abs=tolerance)


def test_bca_falls_back_to_percentile_when_the_sample_is_constant():
    replicates = np.full(1000, 2.0)
    result = bca_interval(2.0, replicates, np.full(20, 2.0), 0.05)

    assert result["acceleration"] == 0.0
    assert result["ci_low"] == pytest.approx(2.0)
    assert result["ci_high"] == pytest.approx(2.0)


def test_aggregate_relative_statistic_is_scale_free():
    # Two datasets improving by 10% each, on scales three orders apart. Averaging
    # ratios gives -10%; pooling CRPS first would report the large scale alone.
    level_a = np.array([0.9, 900.0])
    level_b = np.array([1.0, 1000.0])

    units = dataset_units(level_a, level_b)

    assert units["relative"] == pytest.approx([-0.1, -0.1])
    assert float(units["relative"].mean()) == pytest.approx(-0.1)


def test_aggregate_interval_brackets_the_point_estimate():
    rng = np.random.default_rng(3)
    level_b = rng.uniform(0.5, 30.0, size=10)
    level_a = level_b * rng.uniform(0.80, 0.95, size=10)

    result = bootstrap_across_datasets(level_a, level_b, 5000, 0.05, rng)

    for name in ("absolute", "relative"):
        assert result[name]["ci_low"] <= result[name]["point"] <= result[name]["ci_high"]
    assert result["relative"]["ci_high"] < 0.0


def test_within_dataset_point_estimate_matches_the_fold_average():
    rng = np.random.default_rng(4)
    folds = [(rng.uniform(1.0, 2.0, size=n), rng.uniform(1.5, 3.0, size=n)) for n in (60, 55, 70)]

    result = bootstrap_within_dataset(folds, 400, 0.05, rng, chunk=128)

    expected = statistics(
        np.array([[a.mean()] for a, _ in folds]),
        np.array([[b.mean()] for _, b in folds]),
    )
    assert result["absolute"]["point"] == pytest.approx(float(expected["absolute"][0]))
    assert result["relative"]["point"] == pytest.approx(float(expected["relative"][0]))
    assert result["absolute"]["ci_low"] < result["absolute"]["ci_high"]


def test_paired_folds_aligns_arms_by_test_index(tmp_path):
    crps_a = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    crps_b = np.array([1.3, 1.1, 1.2], dtype=np.float32)
    _write_cell(tmp_path, "toy", "arm_a", {1: (crps_a, np.array([7, 8, 9], dtype=np.int32))})
    # Same points, recorded in a different order.
    _write_cell(tmp_path, "toy", "arm_b", {1: (crps_b, np.array([9, 7, 8], dtype=np.int32))})

    ((aligned_a, aligned_b),) = paired_folds(tmp_path, "toy", "arm_a", "arm_b")

    assert aligned_a == pytest.approx([0.1, 0.2, 0.3])
    assert aligned_b == pytest.approx([1.1, 1.2, 1.3])


def test_paired_folds_rejects_arms_scored_on_different_points(tmp_path):
    crps = np.array([0.1, 0.2], dtype=np.float32)
    _write_cell(tmp_path, "toy", "arm_a", {1: (crps, np.array([1, 2], dtype=np.int32))})
    _write_cell(tmp_path, "toy", "arm_b", {1: (crps, np.array([1, 3], dtype=np.int32))})

    with pytest.raises(RuntimeError, match="different"):
        paired_folds(tmp_path, "toy", "arm_a", "arm_b")
