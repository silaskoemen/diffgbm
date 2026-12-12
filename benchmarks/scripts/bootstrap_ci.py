"""Paired BCa bootstrap confidence intervals for the tuned evaluation artifacts.

Two levels of uncertainty, both paired and both read from
`benchmarks/results/tuning/eval`:

*Aggregate.* The resampling unit is the dataset. For a pair of arms the
statistic is the mean over datasets of the CRPS difference, reported in absolute
units and as a fraction of the reference arm's CRPS. With ten datasets a BCa
interval is indicative rather than exact -- it is reported alongside the signed
rank test, not in place of it.

*Per dataset.* The resampling unit is the test point, stratified by evaluation
fold and paired across arms through the `test_idx` vectors written by
`benchmarks.per_point`. Points are dropped from both arms together, so the
interval covers the difference rather than the two CRPS levels separately.

Also emits the per-fold CRPS standard deviation for every dataset/space cell,
which is what the per-dataset table needs.

Usage:
    python -m benchmarks.scripts.bootstrap_ci
    python -m benchmarks.scripts.bootstrap_ci --pairs treeffuser_fm:treeffuser_published
"""

import argparse
import json
from collections import defaultdict
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

from benchmarks.per_point import per_point_path
from benchmarks.suite import COMPETITOR_SPACES
from benchmarks.suite import FM
from benchmarks.suite import PUBLISHED
from benchmarks.suite import SCORE_FLEX_SDE
from benchmarks.suite import SUITE
from benchmarks.suite import label

REPO_ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = REPO_ROOT / "benchmarks/results/tuning/eval"
OUTPUT_MD = REPO_ROOT / "benchmarks/results/selected/bootstrap_ci.md"
OUTPUT_JSON = REPO_ROOT / "benchmarks/results/selected/bootstrap_ci.json"

DEFAULT_PAIRS = [
    (SCORE_FLEX_SDE, PUBLISHED),
    (FM, PUBLISHED),
    (SCORE_FLEX_SDE, FM),
    *[(SCORE_FLEX_SDE, competitor) for competitor in COMPETITOR_SPACES],
]


def stem(dataset: str, space: str) -> str:
    return f"{dataset}__{space}"


def load_fold_rows(input_dir: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Return {(dataset, space): [fold rows]} from the evaluation JSONLs."""
    rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(input_dir.glob("*.jsonl")):
        with path.open() as file:
            for line in file:
                if line.strip():
                    row = json.loads(line)
                    rows[(row["dataset"], row["space"])].append(row)
    return rows


def load_per_point(input_dir: Path, dataset: str, space: str) -> dict[int, dict[str, np.ndarray]]:
    """Return {eval_fold: {"crps", "test_idx"}} for one dataset/space cell."""
    path = per_point_path(input_dir, stem(dataset, space))
    if not path.exists():
        raise FileNotFoundError(
            f"No per-point arrays for {dataset}/{space} at {display_path(path)}; "
            "the cell predates per-point persistence and must be re-evaluated."
        )
    folds: dict[int, dict[str, np.ndarray]] = {}
    with np.load(path) as payload:
        for key in payload.files:
            prefix, _, field = key.partition("_")
            if field == "crps" or field == "test_idx":
                folds.setdefault(int(prefix.removeprefix("fold")), {})[field] = payload[key]
    return folds


def paired_folds(input_dir: Path, dataset: str, space_a: str, space_b: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return per-fold (crps_a, crps_b) aligned point-by-point through `test_idx`."""
    a = load_per_point(input_dir, dataset, space_a)
    b = load_per_point(input_dir, dataset, space_b)
    if sorted(a) != sorted(b):
        raise RuntimeError(
            f"{dataset}: fold sets differ between {space_a} ({sorted(a)}) and " f"{space_b} ({sorted(b)})"
        )

    aligned: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in sorted(a):
        idx_a, idx_b = a[fold]["test_idx"], b[fold]["test_idx"]
        order_a, order_b = np.argsort(idx_a), np.argsort(idx_b)
        if not np.array_equal(idx_a[order_a], idx_b[order_b]):
            raise RuntimeError(
                f"{dataset} fold {fold}: {space_a} and {space_b} were scored on different "
                "test points, so the difference cannot be paired"
            )
        aligned.append(
            (
                a[fold]["crps"][order_a].astype(np.float64),
                b[fold]["crps"][order_b].astype(np.float64),
            )
        )
    return aligned


def statistics(mean_a: np.ndarray, mean_b: np.ndarray) -> dict[str, np.ndarray]:
    """Absolute and relative CRPS difference from per-fold means.

    Both inputs carry the resampling axis last, so this evaluates a whole
    bootstrap or jackknife sample at once. Folds within a dataset share a scale,
    so pooling them before the ratio is what the dataset-level number means.
    """
    level_a, level_b = mean_a.mean(axis=0), mean_b.mean(axis=0)
    difference = level_a - level_b
    return {"absolute": difference, "relative": difference / level_b}


def dataset_units(level_a: np.ndarray, level_b: np.ndarray) -> dict[str, np.ndarray]:
    """Per-dataset contributions whose mean is the aggregate statistic.

    Datasets do not share a scale -- CRPS runs from 0.4 on `yacht` to 36 on
    `diabetes` -- so the relative statistic averages per-dataset ratios rather
    than taking a ratio of pooled CRPS, which would weight by scale.
    """
    difference = level_a - level_b
    return {"absolute": difference, "relative": difference / level_b}


def bca_interval(theta: float, replicates: np.ndarray, jackknife: np.ndarray, alpha: float) -> dict[str, float]:
    """Bias-corrected and accelerated interval at level `1 - alpha`."""
    n_boot = replicates.size
    below = np.count_nonzero(replicates < theta) + 0.5 * np.count_nonzero(replicates == theta)
    # Clamp so an all-below or all-above bootstrap distribution stays finite.
    proportion = np.clip(below / n_boot, 0.5 / n_boot, 1 - 0.5 / n_boot)
    bias = float(norm.ppf(proportion))

    centered = jackknife.mean() - jackknife
    spread = float(np.sum(centered**2))
    acceleration = float(np.sum(centered**3) / (6.0 * spread**1.5)) if spread > 0 else 0.0

    z = norm.ppf([alpha / 2, 1 - alpha / 2])
    scale = 1.0 - acceleration * (bias + z)
    if np.any(scale <= 0):
        # The acceleration adjustment has left the unit interval; fall back to the
        # bias-corrected percentile, which is the a=0 special case.
        acceleration = 0.0
        scale = np.ones_like(z)
    adjusted = norm.cdf(bias + (bias + z) / scale)
    low, high = np.percentile(replicates, 100.0 * adjusted)

    return {
        "point": theta,
        "ci_low": float(low),
        "ci_high": float(high),
        "bias_correction": bias,
        "acceleration": acceleration,
    }


def bootstrap_across_datasets(
    per_dataset_a: np.ndarray,
    per_dataset_b: np.ndarray,
    n_boot: int,
    alpha: float,
    rng: np.random.Generator,
) -> dict[str, dict[str, float]]:
    """BCa over datasets: a dataset enters or leaves carrying both arms with it."""
    units = dataset_units(per_dataset_a, per_dataset_b)
    n_datasets = per_dataset_a.size
    draws = rng.integers(0, n_datasets, size=(n_boot, n_datasets))

    return {
        name: bca_interval(
            float(values.mean()),
            values[draws].mean(axis=1),
            (values.sum() - values) / (n_datasets - 1),
            alpha,
        )
        for name, values in units.items()
    }


def bootstrap_within_dataset(
    folds: list[tuple[np.ndarray, np.ndarray]],
    n_boot: int,
    alpha: float,
    rng: np.random.Generator,
    chunk: int,
) -> dict[str, dict[str, float]]:
    """BCa over test points, stratified by evaluation fold and paired across arms."""
    n_folds = len(folds)
    fold_mean_a = np.array([a.mean() for a, _ in folds])
    fold_mean_b = np.array([b.mean() for _, b in folds])

    replicate_a = np.empty((n_folds, n_boot))
    replicate_b = np.empty((n_folds, n_boot))
    for k, (a, b) in enumerate(folds):
        n_points = a.size
        for start in range(0, n_boot, chunk):
            stop = min(start + chunk, n_boot)
            draws = rng.integers(0, n_points, size=(stop - start, n_points), dtype=np.int32)
            replicate_a[k, start:stop] = a[draws].mean(axis=1)
            replicate_b[k, start:stop] = b[draws].mean(axis=1)

    # Dropping one test point shifts only its own fold's mean, and shifts it in
    # both arms, so the leave-one-out sample has a closed form.
    jackknife_a, jackknife_b = [], []
    for k, (a, b) in enumerate(folds):
        loo_a = (a.sum() - a) / (a.size - 1)
        loo_b = (b.sum() - b) / (b.size - 1)
        block_a = np.repeat(fold_mean_a[:, None], a.size, axis=1)
        block_b = np.repeat(fold_mean_b[:, None], b.size, axis=1)
        block_a[k], block_b[k] = loo_a, loo_b
        jackknife_a.append(block_a)
        jackknife_b.append(block_b)

    replicates = statistics(replicate_a, replicate_b)
    jackknife = statistics(np.concatenate(jackknife_a, axis=1), np.concatenate(jackknife_b, axis=1))
    theta = statistics(fold_mean_a[:, None], fold_mean_b[:, None])

    return {name: bca_interval(float(theta[name][0]), replicates[name], jackknife[name], alpha) for name in theta}


def fold_spread(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Mean, SD and SE of the fold-level CRPS for one dataset/space cell."""
    crps = np.array([row["crps"] for row in rows], dtype=np.float64)
    sd = float(np.std(crps, ddof=1))
    return {
        "n_folds": int(crps.size),
        "crps_mean": float(crps.mean()),
        "crps_fold_sd": sd,
        "crps_fold_se": sd / float(np.sqrt(crps.size)),
    }


def collect(
    input_dir: Path,
    datasets: list[str],
    pairs: list[tuple[str, str]],
    n_boot: int,
    n_boot_per_dataset: int,
    alpha: float,
    seed: int,
    chunk: int,
) -> dict[str, Any]:
    rows = load_fold_rows(input_dir)

    spaces = sorted({space for pair in pairs for space in pair})
    missing = [(d, s) for d in datasets for s in spaces if (d, s) not in rows]
    if missing:
        raise RuntimeError(f"Missing evaluation cells: {missing}")

    per_cell = {(dataset, space): fold_spread(rows[(dataset, space)]) for dataset in datasets for space in spaces}

    aggregate, per_dataset = [], []
    for space_a, space_b in pairs:
        rng = np.random.default_rng(seed)
        level_a = np.array([per_cell[(d, space_a)]["crps_mean"] for d in datasets])
        level_b = np.array([per_cell[(d, space_b)]["crps_mean"] for d in datasets])

        entry = bootstrap_across_datasets(level_a, level_b, n_boot, alpha, rng)
        difference = level_a - level_b
        aggregate.append(
            {
                "pair": f"{space_a} vs {space_b}",
                "space_a": space_a,
                "space_b": space_b,
                "n_datasets": len(datasets),
                "n_wins_a": int(np.count_nonzero(difference < 0)),
                "n_wins_b": int(np.count_nonzero(difference > 0)),
                "absolute": entry["absolute"],
                "relative": entry["relative"],
                "per_dataset_difference": dict(zip(datasets, difference.tolist(), strict=True)),
            }
        )

        for dataset in datasets:
            folds = paired_folds(input_dir, dataset, space_a, space_b)
            within = bootstrap_within_dataset(folds, n_boot_per_dataset, alpha, rng, chunk)
            per_dataset.append(
                {
                    "dataset": dataset,
                    "pair": f"{space_a} vs {space_b}",
                    "space_a": space_a,
                    "space_b": space_b,
                    "n_points": int(sum(a.size for a, _ in folds)),
                    "absolute": within["absolute"],
                    "relative": within["relative"],
                }
            )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "alpha": alpha,
        "n_boot_aggregate": n_boot,
        "n_boot_per_dataset": n_boot_per_dataset,
        "seed": seed,
        "datasets": datasets,
        "aggregate": aggregate,
        "per_dataset": per_dataset,
        "fold_spread": [
            {"dataset": dataset, "space": space, **values} for (dataset, space), values in sorted(per_cell.items())
        ],
    }


def display_path(path: Path) -> str:
    """Repo-relative where possible, so log lines stay short and portable."""
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def render_markdown(report: dict[str, Any]) -> str:
    level = int(round(100 * (1 - report["alpha"])))
    lines = [
        f"# Paired BCa bootstrap intervals ({level}%)\n",
        f"Source: `benchmarks/results/tuning/eval/`. Suite: {len(report['datasets'])} datasets "
        f"({', '.join(report['datasets'])}). Aggregate intervals resample datasets "
        f"(B={report['n_boot_aggregate']}); per-dataset intervals resample test points within "
        f"evaluation fold, paired across arms (B={report['n_boot_per_dataset']}). Lower CRPS is "
        "better, so a negative difference favours the left-hand arm.\n",
        "With ten datasets the aggregate interval is indicative and is reported alongside the "
        "signed rank test rather than in place of it.\n",
        "## Aggregate over datasets\n",
        "| Pair | wins | Δ CRPS | 95% CI | Δ rel. | 95% CI |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for entry in report["aggregate"]:
        absolute, relative = entry["absolute"], entry["relative"]
        lines.append(
            f"| {label(entry['space_a'])} vs {label(entry['space_b'])} "
            f"| {entry['n_wins_a']}/{entry['n_datasets']} "
            f"| {absolute['point']:+.4f} "
            f"| [{absolute['ci_low']:+.4f}, {absolute['ci_high']:+.4f}] "
            f"| {100 * relative['point']:+.2f}% "
            f"| [{100 * relative['ci_low']:+.2f}%, {100 * relative['ci_high']:+.2f}%] |"
        )

    lines += ["", "## Per dataset\n"]
    for entry in report["aggregate"]:
        pair = entry["pair"]
        lines += [
            f"### {label(entry['space_a'])} vs {label(entry['space_b'])}\n",
            "| dataset | n points | Δ CRPS | 95% CI | Δ rel. | 95% CI |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for row in report["per_dataset"]:
            if row["pair"] != pair:
                continue
            absolute, relative = row["absolute"], row["relative"]
            lines.append(
                f"| {row['dataset']} | {row['n_points']} "
                f"| {absolute['point']:+.4f} "
                f"| [{absolute['ci_low']:+.4f}, {absolute['ci_high']:+.4f}] "
                f"| {100 * relative['point']:+.2f}% "
                f"| [{100 * relative['ci_low']:+.2f}%, {100 * relative['ci_high']:+.2f}%] |"
            )
        lines.append("")

    lines += [
        "## Fold-level CRPS spread\n",
        "| dataset | space | folds | CRPS | fold SD | fold SE |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in report["fold_spread"]:
        lines.append(
            f"| {row['dataset']} | {label(row['space'])} | {row['n_folds']} "
            f"| {row['crps_mean']:.4f} | {row['crps_fold_sd']:.4f} | {row['crps_fold_se']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_pair(text: str) -> tuple[str, str]:
    space_a, separator, space_b = text.partition(":")
    if not separator:
        raise argparse.ArgumentTypeError(f"Expected 'space_a:space_b', got {text!r}")
    return space_a, space_b


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-md", type=Path, default=OUTPUT_MD)
    parser.add_argument("--output-json", type=Path, default=OUTPUT_JSON)
    parser.add_argument("--datasets", nargs="+", default=SUITE)
    parser.add_argument(
        "--pairs",
        nargs="+",
        type=parse_pair,
        default=DEFAULT_PAIRS,
        help="Arm pairs as 'space_a:space_b'; the difference is a minus b.",
    )
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--n-boot-per-dataset", type=int, default=2_000)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--chunk",
        type=int,
        default=512,
        help="Bootstrap replicates drawn at once; caps peak memory on large datasets.",
    )
    args = parser.parse_args()

    report = collect(
        input_dir=args.input_dir,
        datasets=list(args.datasets),
        pairs=list(args.pairs),
        n_boot=args.n_boot,
        n_boot_per_dataset=args.n_boot_per_dataset,
        alpha=args.alpha,
        seed=args.seed,
        chunk=args.chunk,
    )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n")
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(render_markdown(report))

    print(f"Wrote {display_path(args.output_md)}")
    print(f"Wrote {display_path(args.output_json)}")
    for entry in report["aggregate"]:
        relative = entry["relative"]
        print(
            f"  {entry['pair']:<52} "
            f"{100 * relative['point']:+7.2f}%  "
            f"[{100 * relative['ci_low']:+7.2f}%, {100 * relative['ci_high']:+7.2f}%]  "
            f"wins={entry['n_wins_a']}/{entry['n_datasets']}"
        )


if __name__ == "__main__":
    main()
