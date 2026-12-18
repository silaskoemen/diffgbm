"""Patient-grouped `ct_slices` case study: tune on grouped fold 0, then evaluate.

`ct_slices` rows are CT slices, and consecutive slices from one patient are near
duplicates. A split that assigns slices at random puts the same patient on both
sides of the train/test boundary, so it measures within-patient interpolation
rather than generalization to an unseen patient. This driver rebuilds the dataset
under `split_policy="grouped"`, where whole patients live in one fold.

The case study feeds no aggregate. It only has to support a matched-protocol
ranking claim across four rows, so it runs at a reduced trial budget and a capped
row count -- a best-achievable number is not the goal and would cost far more.

Every row here shares one protocol, so the comparison is internally matched. The
numbers are not comparable to the random-split `ct_slices` rows under
`benchmarks/results/tuning/`, which is the entire point of running this.

Usage:
    python -m benchmarks.scripts.run_ct_slices_case_study --dry-run
    python -m benchmarks.scripts.run_ct_slices_case_study
    python -m benchmarks.scripts.run_ct_slices_case_study --stage eval
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from benchmarks.datasets import make_dataset
from benchmarks.suite import CASE_STUDY_DATASET
from benchmarks.suite import FM
from benchmarks.suite import PUBLISHED
from benchmarks.suite import SCORE_FLEX_SDE
from benchmarks.tuning.evaluate import evaluate_tuned_yaml
from benchmarks.tuning.splits import SPLIT_POLICY_GROUPED
from benchmarks.tuning.splits import build_splits
from benchmarks.tuning.study import run_study

REPO_ROOT = Path(__file__).resolve().parents[2]
CASE_STUDY_ROOT = REPO_ROOT / "benchmarks/results/ct_slices_case_study"
STUDIES_DIR = CASE_STUDY_ROOT
CONFIGS_DIR = CASE_STUDY_ROOT / "best_params"
EVAL_DIR = CASE_STUDY_ROOT / "eval"
STATUS_PATH = CASE_STUDY_ROOT / "status.jsonl"

# Must match `CASE_STUDY_SPACES` in summarize_robustness.py.
SPACES = [PUBLISHED, SCORE_FLEX_SDE, FM, "deep_ensemble"]

# The full protocol uses 41157/4573. Capping to 24000 total leaves ~20k training
# rows per fold at K=6, which is the cap the case study is scoped to.
N_TRAIN = 21_600
N_TEST = 2_400
N_TRIALS = 15
N_FOLDS = 6
MASTER_SEED = 0

# A distinct protocol version keeps grouped trials in their own Optuna studies.
# `split_policy` already forces a different protocol fingerprint; naming it too
# means the difference is legible in the YAML without decoding a hash.
PROTOCOL_VERSION = "tune-fold0-eval-folds1-5-grouped-v1"


def grouped_splits() -> Any:
    """Build the grouped splits once, for reporting and for the preflight check."""
    bundle = make_dataset(name=CASE_STUDY_DATASET, n_train=N_TRAIN, n_test=N_TEST, seed=MASTER_SEED)
    if bundle.groups is None:
        raise RuntimeError(
            f"{CASE_STUDY_DATASET} carries no group vector, so no grouped split can be "
            "built. This is a data-source limitation, not a loader bug: OpenML "
            "data_id=46300 ships 384 `value*` columns and the target, with no "
            "`patientId` column to group on. This case study is PARKED pending a "
            "source that retains the identifier; the contamination argument it was "
            "meant to support is computed instead by "
            "`python -m benchmarks.scripts.ct_slices_leakage`."
        )
    X = np.concatenate([bundle.X_train, bundle.X_test], axis=0)
    y = np.concatenate([bundle.y_train, bundle.y_test], axis=0)
    return build_splits(
        X,
        y,
        master_seed=MASTER_SEED,
        n_folds=N_FOLDS,
        name=CASE_STUDY_DATASET,
        groups=bundle.groups,
        split_policy=SPLIT_POLICY_GROUPED,
    )


def describe_splits(splits: Any) -> dict[str, Any]:
    """Fold sizes, patient counts and the leakage check, for the log and status file."""
    fold_sizes = {int(k): int((splits.fold_assignment == k).sum()) for k in range(splits.n_folds)}
    patients_per_fold = {
        int(k): int(np.unique(splits.groups[splits.fold_assignment == k]).size) for k in range(splits.n_folds)
    }
    crossing = splits.crossing_groups()
    return {
        "n_rows": int(splits.X.shape[0]),
        "n_patients": int(np.unique(splits.groups).size),
        "fold_sizes": fold_sizes,
        "patients_per_fold": patients_per_fold,
        "n_groups_crossing_folds": int(crossing.size),
        "leaked_test_fraction": splits.leaked_test_fraction(),
    }


def append_status(record: dict[str, Any]) -> None:
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with STATUS_PATH.open("a") as fh:
        fh.write(json.dumps(record, sort_keys=True, default=str))
        fh.write("\n")


def tune_one(space: str, bound: Any, n_trials: int) -> Path:
    """Tune one row on grouped fold 0. Resumes an existing study if present."""
    started = time.perf_counter()
    run_study(
        dataset_name=CASE_STUDY_DATASET,
        n_train=N_TRAIN,
        n_test=N_TEST,
        space_name=space,
        master_seed=MASTER_SEED,
        n_folds=N_FOLDS,
        n_trials=n_trials,
        protocol_version=PROTOCOL_VERSION,
        results_dir=STUDIES_DIR,
        configs_dir=CONFIGS_DIR,
        split_policy=SPLIT_POLICY_GROUPED,
    )
    tuned = CONFIGS_DIR / f"{CASE_STUDY_DATASET}__{space}.yaml"
    if not tuned.exists():
        raise RuntimeError(f"Tuning reported success but {tuned} is missing.")
    bound.success("Tuned {} in {:.0f}s -> {}", space, time.perf_counter() - started, tuned)
    return tuned


def evaluate_one(space: str, bound: Any) -> Path:
    tuned = CONFIGS_DIR / f"{CASE_STUDY_DATASET}__{space}.yaml"
    if not tuned.exists():
        raise FileNotFoundError(f"No tuned YAML for {space} at {tuned}; run the tune stage first.")
    started = time.perf_counter()
    out = evaluate_tuned_yaml(tuned, results_dir=EVAL_DIR)
    bound.success("Evaluated {} in {:.0f}s -> {}", space, time.perf_counter() - started, out)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "tune", "eval"],
        help="Run tuning, evaluation, or both (default).",
    )
    parser.add_argument(
        "--spaces",
        nargs="+",
        default=SPACES,
        help=f"Subset of rows to run. Default: {SPACES}",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build the grouped splits, print the split report, and exit without fitting.",
    )
    parser.add_argument("--n-trials", type=int, default=N_TRIALS)
    args = parser.parse_args(argv)

    _setup_logging()
    bound = logger.bind(study="ct_slices_case_study")

    unknown = [s for s in args.spaces if s not in SPACES]
    if unknown:
        raise SystemExit(f"Unknown rows {unknown}; the case study reports {SPACES}.")

    bound.info("Building grouped splits (n_train={}, n_test={})", N_TRAIN, N_TEST)
    splits = grouped_splits()
    report = describe_splits(splits)
    bound.info(
        "Grouped splits: {} rows, {} patients, folds {}, patients/fold {}",
        report["n_rows"],
        report["n_patients"],
        report["fold_sizes"],
        report["patients_per_fold"],
    )
    if report["n_groups_crossing_folds"]:
        raise RuntimeError("Grouped split left patients spanning folds; refusing to run.")
    bound.success("No patient spans a fold; leaked test fraction is 0 on every eval fold.")

    if args.dry_run:
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
        return

    append_status(
        {
            "ts": datetime.now(tz=timezone.utc).isoformat(),
            "event": "start",
            "stage": args.stage,
            "spaces": args.spaces,
            "n_trials": args.n_trials,
            "split_report": report,
        }
    )

    for space in args.spaces:
        row = logger.bind(space=space)
        try:
            if args.stage in ("all", "tune"):
                tune_one(space, row, args.n_trials)
            if args.stage in ("all", "eval"):
                evaluate_one(space, row)
            append_status(
                {
                    "ts": datetime.now(tz=timezone.utc).isoformat(),
                    "event": "ok",
                    "space": space,
                    "stage": args.stage,
                }
            )
        except Exception as exc:  # one failed row must not lose the others
            row.exception("Row {} failed: {}", space, exc)
            append_status(
                {
                    "ts": datetime.now(tz=timezone.utc).isoformat(),
                    "event": "failed",
                    "space": space,
                    "stage": args.stage,
                    "error": repr(exc),
                }
            )

    bound.success("Case study finished. Status log: {}", STATUS_PATH)


def _setup_logging() -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO",
        format=("<green>{time:HH:mm:ss}</green> <level>{level: <7}</level> <cyan>[{extra}]</cyan> {message}"),
    )


if __name__ == "__main__":
    main()
