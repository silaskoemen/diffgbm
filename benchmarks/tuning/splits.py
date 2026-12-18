from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Float

DEFAULT_N_FOLDS = 6
TUNING_FOLD = 0

SPLIT_POLICY_RANDOM = "random"
SPLIT_POLICY_GROUPED = "grouped"
SPLIT_POLICIES = (SPLIT_POLICY_RANDOM, SPLIT_POLICY_GROUPED)


@dataclass(frozen=True)
class FoldSplit:
    train_idx: np.ndarray
    test_idx: np.ndarray


@dataclass(frozen=True)
class TuningSplit:
    train_idx: np.ndarray
    val_idx: np.ndarray


@dataclass(frozen=True)
class DatasetSplits:
    name: str
    master_seed: int
    n_folds: int
    fold_assignment: np.ndarray
    X: Float[np.ndarray, "n x_dim"]
    y: Float[np.ndarray, "n y_dim"]
    groups: np.ndarray | None = None
    split_policy: str = SPLIT_POLICY_RANDOM

    @property
    def tuning(self) -> TuningSplit:
        val_idx = np.flatnonzero(self.fold_assignment == TUNING_FOLD)
        train_idx = np.flatnonzero(self.fold_assignment != TUNING_FOLD)
        return TuningSplit(train_idx=train_idx, val_idx=val_idx)

    @property
    def eval_folds(self) -> list[FoldSplit]:
        """One FoldSplit per non-tuning fold.

        Each eval fold tests on itself and trains on every other fold including the
        tuning fold. No leakage: the tuning objective only ever scored fold 0, so
        every test fold here was unseen during hyperparameter selection.
        """
        return [
            FoldSplit(
                train_idx=np.flatnonzero(self.fold_assignment != i),
                test_idx=np.flatnonzero(self.fold_assignment == i),
            )
            for i in range(self.n_folds)
            if i != TUNING_FOLD
        ]

    def slice(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.X[idx], self.y[idx]

    def crossing_groups(self) -> np.ndarray:
        """Groups appearing in more than one fold. Empty under a grouped split.

        This is the check the grouped split exists to pass, so it is cheap to call
        and worth asserting on wherever a grouped result is produced.
        """
        if self.groups is None:
            return np.empty(0)
        crossing = [g for g in np.unique(self.groups) if np.unique(self.fold_assignment[self.groups == g]).size > 1]
        return np.asarray(crossing)

    def leaked_test_fraction(self) -> dict[int, float]:
        """Per eval fold, the fraction of test rows whose group also appears in train.

        Under a grouped split this is 0.0 everywhere by construction. Under a random
        split on grouped data it quantifies how much of the test set is being scored
        against near-duplicates of its own training rows.
        """
        if self.groups is None:
            return {}
        out: dict[int, float] = {}
        for fold in self.eval_folds:
            train_groups = set(self.groups[fold.train_idx].tolist())
            test_groups = self.groups[fold.test_idx]
            leaked = np.fromiter((g in train_groups for g in test_groups.tolist()), dtype=bool)
            fold_id = int(self.fold_assignment[fold.test_idx][0])
            out[fold_id] = float(leaked.mean()) if leaked.size else 0.0
        return out


def _assign_random(n: int, n_folds: int, rng: np.random.Generator) -> np.ndarray:
    """Balanced round-robin assignment over a random permutation of rows."""
    perm = rng.permutation(n)
    fold_assignment = np.empty(n, dtype=np.int64)
    fold_assignment[perm] = np.arange(n) % n_folds
    return fold_assignment


def _assign_grouped(groups: np.ndarray, n_folds: int, rng: np.random.Generator) -> np.ndarray:
    """Assign whole groups to folds, keeping fold row counts as even as possible.

    Groups are shuffled once from the master seed, then placed largest-first into
    whichever fold currently holds the fewest rows. Greedy largest-first keeps the
    folds balanced even when group sizes are very uneven, which they are here: the
    per-patient slice count varies several-fold. Ties break on the lowest fold index
    so the result is a deterministic function of the seed alone.
    """
    unique, counts = np.unique(groups, return_counts=True)
    if unique.size < n_folds:
        raise ValueError(f"Need at least {n_folds} groups for K={n_folds} grouped folds, got {unique.size}")
    shuffled = rng.permutation(unique.size)
    unique, counts = unique[shuffled], counts[shuffled]
    order = np.argsort(-counts, kind="stable")

    fold_rows = np.zeros(n_folds, dtype=np.int64)
    group_to_fold: dict[object, int] = {}
    for position in order:
        fold = int(np.argmin(fold_rows))
        group_to_fold[unique[position].item()] = fold
        fold_rows[fold] += int(counts[position])

    fold_assignment = np.empty(groups.shape[0], dtype=np.int64)
    for group, fold in group_to_fold.items():
        fold_assignment[groups == group] = fold
    return fold_assignment


def build_splits(
    X: Float[np.ndarray, "n x_dim"],
    y: Float[np.ndarray, "n y_dim"],
    master_seed: int,
    n_folds: int = DEFAULT_N_FOLDS,
    name: str = "",
    groups: np.ndarray | None = None,
    split_policy: str = SPLIT_POLICY_RANDOM,
) -> DatasetSplits:
    """Deterministic K-fold assignment from a single master_seed.

    Fold 0 is the tuning fold; folds 1..n_folds-1 are eval folds. Each eval fold
    trains on all other folds (including fold 0) and tests on itself.

    Under `split_policy="grouped"` whole groups are kept within one fold, so no
    group spans the train/test boundary of any fold. The random policy is the
    default and its assignment is byte-identical to the pre-group implementation,
    so every existing artifact stays reproducible.
    """
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X and y row counts differ: {X.shape[0]} vs {y.shape[0]}")
    if n_folds < 3:
        raise ValueError(f"Need at least 3 folds (1 tuning + 2 eval), got {n_folds}")
    n = X.shape[0]
    if n < n_folds * 2:
        raise ValueError(f"Need at least {n_folds * 2} samples for K={n_folds}, got {n}")

    if split_policy not in SPLIT_POLICIES:
        raise ValueError(f"Unknown split policy {split_policy!r}. One of: {list(SPLIT_POLICIES)}")
    if split_policy == SPLIT_POLICY_GROUPED and groups is None:
        raise ValueError(f"Dataset {name!r}: split_policy='grouped' needs a group vector.")
    if groups is not None and groups.shape[0] != n:
        raise ValueError(f"Dataset {name!r}: groups has {groups.shape[0]} rows, X has {n}.")

    rng = np.random.default_rng(master_seed)
    if split_policy == SPLIT_POLICY_GROUPED:
        assert groups is not None  # narrowed by the guard above
        fold_assignment = _assign_grouped(groups, n_folds, rng)
    else:
        fold_assignment = _assign_random(n, n_folds, rng)

    splits = DatasetSplits(
        name=name,
        master_seed=master_seed,
        n_folds=n_folds,
        fold_assignment=fold_assignment,
        X=X,
        y=y,
        groups=groups,
        split_policy=split_policy,
    )
    if split_policy == SPLIT_POLICY_GROUPED and splits.crossing_groups().size:
        raise RuntimeError(f"Dataset {name!r}: grouped split left groups spanning folds.")
    return splits
