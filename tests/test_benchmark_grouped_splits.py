"""Tests for group-aware K-fold splitting.

The load-bearing property is negative: under a grouped split, no group may appear
in two folds, because that is the leakage the case study exists to remove. The
second load-bearing property is that turning the feature on changes nothing when
it is off -- every tuned artifact on disk was produced by the random path and must
stay reproducible.
"""

from __future__ import annotations

import numpy as np
import pytest
from benchmarks.tuning.splits import SPLIT_POLICY_GROUPED
from benchmarks.tuning.splits import SPLIT_POLICY_RANDOM
from benchmarks.tuning.splits import build_splits


def _legacy_assignment(n: int, master_seed: int, n_folds: int) -> np.ndarray:
    """The pre-group implementation, inlined as the back-compat oracle."""
    rng = np.random.default_rng(master_seed)
    perm = rng.permutation(n)
    fold_assignment = np.empty(n, dtype=np.int64)
    fold_assignment[perm] = np.arange(n) % n_folds
    return fold_assignment


def _grouped(n_groups: int = 40, rows_per_group: int = 25, seed: int = 0, n_folds: int = 6):
    groups = np.repeat(np.arange(n_groups), rows_per_group)
    n = groups.size
    rng = np.random.default_rng(123)
    X = rng.normal(size=(n, 4))
    y = rng.normal(size=(n, 1))
    return build_splits(
        X, y, master_seed=seed, n_folds=n_folds, name="t", groups=groups, split_policy=SPLIT_POLICY_GROUPED
    )


@pytest.mark.parametrize("n", [60, 457, 8611])
@pytest.mark.parametrize("seed", [0, 7])
@pytest.mark.parametrize("n_folds", [3, 6])
def test_random_policy_matches_legacy_exactly(n: int, seed: int, n_folds: int) -> None:
    X, y = np.zeros((n, 2)), np.zeros((n, 1))
    splits = build_splits(X, y, master_seed=seed, n_folds=n_folds, name="t")
    assert np.array_equal(splits.fold_assignment, _legacy_assignment(n, seed, n_folds))
    assert splits.split_policy == SPLIT_POLICY_RANDOM
    assert splits.groups is None


def test_passing_groups_without_grouped_policy_does_not_change_assignment() -> None:
    """Carrying a group vector is not the same as splitting on it."""
    groups = np.repeat(np.arange(10), 10)
    X, y = np.zeros((100, 2)), np.zeros((100, 1))
    with_groups = build_splits(X, y, master_seed=0, n_folds=6, name="t", groups=groups)
    without = build_splits(X, y, master_seed=0, n_folds=6, name="t")
    assert np.array_equal(with_groups.fold_assignment, without.fold_assignment)


def test_grouped_split_keeps_every_group_in_one_fold() -> None:
    splits = _grouped()
    assert splits.crossing_groups().size == 0
    for group in np.unique(splits.groups):
        assert np.unique(splits.fold_assignment[splits.groups == group]).size == 1


def test_grouped_split_has_no_leaked_test_rows() -> None:
    splits = _grouped()
    leaked = splits.leaked_test_fraction()
    assert set(leaked) == {1, 2, 3, 4, 5}
    assert all(value == 0.0 for value in leaked.values())


def test_random_split_on_grouped_data_leaks_almost_everything() -> None:
    """The motivation for the whole feature, asserted rather than assumed."""
    groups = np.repeat(np.arange(40), 25)
    X, y = np.zeros((1000, 2)), np.zeros((1000, 1))
    splits = build_splits(X, y, master_seed=0, n_folds=6, name="t", groups=groups)
    leaked = splits.leaked_test_fraction()
    assert all(value > 0.99 for value in leaked.values())


def test_grouped_folds_are_reasonably_balanced() -> None:
    splits = _grouped(n_groups=74, rows_per_group=20)
    sizes = np.array([(splits.fold_assignment == k).sum() for k in range(splits.n_folds)])
    assert sizes.max() - sizes.min() <= 20  # one group's worth


def test_grouped_split_is_deterministic_in_the_seed() -> None:
    a, b = _grouped(seed=3), _grouped(seed=3)
    assert np.array_equal(a.fold_assignment, b.fold_assignment)
    assert not np.array_equal(_grouped(seed=3).fold_assignment, _grouped(seed=4).fold_assignment)


def test_uneven_group_sizes_stay_balanced() -> None:
    """Greedy largest-first is here for this case; round-robin would skew badly."""
    rng = np.random.default_rng(0)
    sizes = rng.integers(5, 400, size=60)
    groups = np.repeat(np.arange(60), sizes)
    n = groups.size
    X, y = np.zeros((n, 2)), np.zeros((n, 1))
    splits = build_splits(X, y, master_seed=0, n_folds=6, name="t", groups=groups, split_policy=SPLIT_POLICY_GROUPED)
    assert splits.crossing_groups().size == 0
    counts = np.array([(splits.fold_assignment == k).sum() for k in range(6)])
    assert counts.max() / counts.min() < 1.25


def test_grouped_policy_requires_groups() -> None:
    X, y = np.zeros((100, 2)), np.zeros((100, 1))
    with pytest.raises(ValueError, match="needs a group vector"):
        build_splits(X, y, master_seed=0, n_folds=6, name="t", split_policy=SPLIT_POLICY_GROUPED)


def test_too_few_groups_for_k_raises() -> None:
    groups = np.repeat(np.arange(4), 25)
    X, y = np.zeros((100, 2)), np.zeros((100, 1))
    with pytest.raises(ValueError, match="at least 6 groups"):
        build_splits(X, y, master_seed=0, n_folds=6, name="t", groups=groups, split_policy=SPLIT_POLICY_GROUPED)


def test_mismatched_group_length_raises() -> None:
    X, y = np.zeros((100, 2)), np.zeros((100, 1))
    with pytest.raises(ValueError, match="groups has 50 rows"):
        build_splits(X, y, master_seed=0, n_folds=6, name="t", groups=np.arange(50))


def test_unknown_policy_raises() -> None:
    X, y = np.zeros((100, 2)), np.zeros((100, 1))
    with pytest.raises(ValueError, match="Unknown split policy"):
        build_splits(X, y, master_seed=0, n_folds=6, name="t", split_policy="stratified")
