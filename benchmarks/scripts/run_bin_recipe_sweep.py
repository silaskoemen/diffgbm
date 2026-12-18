"""Controlled `max_bin` x score-parameterization sweep on the fold-0 tuning split.

Proposition 1 predicts that histogram resolution substitutes for input
preconditioning: with enough bins, a shared binning resolves the per-noise-level
marginals well enough that EDM's rescaling stops paying. That is an *interaction*
claim, and it cannot be read off the tuned studies.

Why not: cells extracted from the 40-trial studies are best-of-k within an
adaptive search. Cell occupancy correlates with apparent quality at
Spearman -0.70 (p = 5e-10), and TPE allocated 32/8 toward EDM on most datasets
while inverting to 14/26 on `yacht` -- the one dataset where noise prediction
appears to win. Any interaction estimated from those cells measures search
allocation, not mechanism.

This sweep removes that confound by construction. Every cell receives exactly the
same number of fits, all non-varying axes are pinned to one shared surface, and
each cell is repeated across seeds so the interaction can be read against
within-cell noise rather than assumed larger than it.

What is deliberately NOT measured: the best achievable CRPS. Capacity is held
fixed and shared, so absolute numbers are worse than the tuned rows. This is the
same ceteris-paribus design as the mechanism ablation, for the same reason -- the
question is whether a difference moves with bin count, not how low it can go.

Usage:
    python -m benchmarks.scripts.run_bin_recipe_sweep --dry-run
    python -m benchmarks.scripts.run_bin_recipe_sweep
    python -m benchmarks.scripts.run_bin_recipe_sweep --datasets yacht concrete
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
from benchmarks.metrics import evaluate_samples
from benchmarks.tuning.objective import _sample_kwargs
from benchmarks.tuning.search_spaces import SPACES
from benchmarks.tuning.splits import build_splits
from benchmarks.variants import Variant

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "benchmarks/results/bin_recipe_sweep"
OUTPUT_JSONL = OUTPUT_DIR / "sweep.jsonl"

SPACE_NAME = "treeffuser_score_flex_sde"

# The two arms of the contrast, and the resolutions the tuned studies actually
# selected among. Everything else is pinned below.
PARAMETERIZATIONS = ["edm", "noise"]
MAX_BINS = [255, 1023, 4095]
SEEDS = [0, 1, 2]

# Datasets ordered by cost. The interaction is a within-dataset contrast, so a
# partial sweep over the cheap end is still interpretable -- it just covers fewer
# datasets. `yacht` leads because it is the one reversal in the suite and the
# case most likely to be an allocation artifact.
SWEEP_DATASETS = [
    ("yacht", 277, 31),
    ("concrete", 927, 103),
    ("energy", 691, 77),
    ("diabetes", 400, 42),
    ("wine", 5847, 650),
    ("kin8nm", 7372, 820),
    ("power_plant", 8611, 957),
]

# One shared LightGBM surface for every cell. These are mid-range values, not a
# tuned optimum for any dataset and not copied from either arm's selected config:
# taking the score-flex optimum would favour EDM (selected on 9/10), taking the
# published optimum would favour noise prediction.
SHARED_CAPACITY: dict[str, Any] = {
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "min_child_samples": 20,
    "subsample": 0.8,
}

# Axes pinned so the only things varying are parameterization and max_bin.
# Residualization is off throughout: it would require a fitted mean model, and it
# is a separate recipe axis whose interaction is not what this sweep measures.
PINNED_RECIPE: dict[str, Any] = {
    "noise_features": "raw_time_log_std",
    "t_sampling": "uniform",
    "loss_weighting": "uniform",
    "residualize": "off",
}

N_SAMPLES = 100
N_FOLDS = 6
MASTER_SEED = 0


def cells(datasets: list[tuple[str, int, int]], seeds: list[int]) -> list[dict[str, Any]]:
    """Every (dataset, parameterization, max_bin, seed) combination, in run order."""
    out = []
    for name, n_train, n_test in datasets:
        for parameterization in PARAMETERIZATIONS:
            for max_bin in MAX_BINS:
                for seed in seeds:
                    out.append(
                        {
                            "dataset": name,
                            "n_train": n_train,
                            "n_test": n_test,
                            "score_parameterization": parameterization,
                            "max_bin": max_bin,
                            "seed": seed,
                        }
                    )
    return out


def done_keys(path: Path) -> set[tuple]:
    """Cells already written, so a re-run resumes instead of repeating work."""
    if not path.exists():
        return set()
    seen = set()
    with path.open() as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                seen.add((row["dataset"], row["score_parameterization"], row["max_bin"], row["seed"]))
    return seen


def run_cell(cell: dict[str, Any], splits: Any, space: Any, bound: Any) -> dict[str, Any]:
    """Fit on the fold-0 train split and score CRPS on the fold-0 val split."""
    params = {
        **space.fixed,
        **SHARED_CAPACITY,
        **PINNED_RECIPE,
        "score_parameterization": cell["score_parameterization"],
        "max_bin": cell["max_bin"],
    }
    variant = Variant(name=SPACE_NAME, params=params, model=space.model)

    X_train, y_train = splits.slice(splits.tuning.train_idx)
    X_val, y_val = splits.slice(splits.tuning.val_idx)

    # Seeds shift both fit and sampling so repeats capture the whole pipeline's
    # noise, not just the sampler's.
    t0 = time.perf_counter()
    model = variant.make_model(seed=MASTER_SEED + 10_000 + cell["seed"])
    model.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    y_samples = model.sample(X_val, **_sample_kwargs(space.sampler, N_SAMPLES, MASTER_SEED + 20_000 + cell["seed"]))
    sample_time = time.perf_counter() - t0

    metrics = evaluate_samples(y_samples=y_samples, y_true=y_val, X_test=X_val)
    row = {
        **cell,
        "ts": datetime.now(tz=timezone.utc).isoformat(),
        "crps": float(metrics["crps"]),
        "fit_time": fit_time,
        "sample_time": sample_time,
        "n_train_fold": int(X_train.shape[0]),
        "n_val_fold": int(X_val.shape[0]),
        "params": {k: v for k, v in params.items() if k != "verbose"},
    }
    bound.success("CRPS={:.4f}  (fit {:.0f}s, sample {:.0f}s)", row["crps"], fit_time, sample_time)
    return row


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help=f"Subset to run. Default: {[d[0] for d in SWEEP_DATASETS]}",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--output", type=Path, default=OUTPUT_JSONL)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the cell grid and what remains to run, then exit.",
    )
    args = parser.parse_args(argv)

    _setup_logging()
    bound = logger.bind(sweep="bin_recipe")

    selected = SWEEP_DATASETS
    if args.datasets:
        known = {d[0] for d in SWEEP_DATASETS}
        unknown = [d for d in args.datasets if d not in known]
        if unknown:
            raise SystemExit(f"Unknown datasets {unknown}; known: {sorted(known)}")
        selected = [d for d in SWEEP_DATASETS if d[0] in set(args.datasets)]
    seeds = args.seeds if args.seeds is not None else SEEDS

    grid = cells(selected, seeds)
    already = done_keys(args.output)
    todo = [c for c in grid if (c["dataset"], c["score_parameterization"], c["max_bin"], c["seed"]) not in already]

    bound.info(
        "Grid: {} cells over {} datasets x {} params x {} bins x {} seeds; {} already done, {} to run",
        len(grid),
        len(selected),
        len(PARAMETERIZATIONS),
        len(MAX_BINS),
        len(seeds),
        len(grid) - len(todo),
        len(todo),
    )
    if args.dry_run:
        for name, _, _ in selected:
            n = sum(1 for c in todo if c["dataset"] == name)
            print(f"  {name:20s} {n:3d} cells to run")
        print(f"\nEvery cell gets exactly {len(seeds)} fits; allocation is equal by construction.")
        print(f"Shared capacity: {SHARED_CAPACITY}")
        print(f"Pinned recipe:   {PINNED_RECIPE}")
        return

    space = SPACES[SPACE_NAME]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    splits_cache: dict[str, Any] = {}
    completed = failed = 0
    with args.output.open("a") as fh:
        for cell in todo:
            name = cell["dataset"]
            if name not in splits_cache:
                bundle = make_dataset(name=name, n_train=cell["n_train"], n_test=cell["n_test"], seed=MASTER_SEED)
                X = np.concatenate([bundle.X_train, bundle.X_test], axis=0)
                y = np.concatenate([bundle.y_train, bundle.y_test], axis=0)
                splits_cache[name] = build_splits(X, y, master_seed=MASTER_SEED, n_folds=N_FOLDS, name=name)
            row_bound = logger.bind(
                dataset=name,
                param=cell["score_parameterization"],
                max_bin=cell["max_bin"],
                seed=cell["seed"],
            )
            try:
                row = run_cell(cell, splits_cache[name], space, row_bound)
            except Exception as exc:  # one bad cell must not lose the sweep
                row_bound.exception("Cell failed: {}", exc)
                row = {**cell, "ts": datetime.now(tz=timezone.utc).isoformat(), "error": repr(exc)}
                failed += 1
            else:
                completed += 1
            fh.write(json.dumps(row, sort_keys=True, default=str))
            fh.write("\n")
            fh.flush()

    bound.success("Sweep finished: {} cells written, {} failed -> {}", completed, failed, args.output)


def _setup_logging() -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO",
        format=("<green>{time:HH:mm:ss}</green> <level>{level: <7}</level> <cyan>[{extra}]</cyan> {message}"),
    )


if __name__ == "__main__":
    main()
