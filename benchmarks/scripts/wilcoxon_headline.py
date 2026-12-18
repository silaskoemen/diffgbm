"""Paired Wilcoxon signed-rank tests on the headline DiffGBM results.

Reads the fold-level CRPS values from `benchmarks/results/tuning/eval/*.jsonl`,
averages over evaluation folds within each (variant, dataset), and runs paired
tests across the benchmark suite.

Two blocks:

*Headline.* The three pre-specified comparisons among the DiffGBM arms. The two
against the published configuration are one-sided; the score-flex/FM comparison
tests a tie and is two-sided.

*Competitors.* Score-flex against each competing family. No direction was
pre-specified for these, so they are two-sided, and Holm-adjusted within the
block because there are seven of them.

The test unit is the dataset, not the fold: evaluation folds tighten per-dataset
means but do not change the degrees of freedom. `ct_slices` is excluded -- see
`benchmarks.suite` -- so the suite is ten datasets.

A signed-rank test over ten datasets sees only the signs and the rank order of
the differences. Effect sizes and their intervals come from
`benchmarks.scripts.bootstrap_ci`, and the two are meant to be read together.

Writes a markdown table to benchmarks/results/selected/wilcoxon_headline.md.

Usage:
    python -m benchmarks.scripts.wilcoxon_headline
"""

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from benchmarks.suite import CASE_STUDY_DATASET
from benchmarks.suite import COMPETITOR_SPACES
from benchmarks.suite import FM
from benchmarks.suite import HEADLINE_SPACES
from benchmarks.suite import PUBLISHED
from benchmarks.suite import SCORE_FLEX_SDE
from benchmarks.suite import SPACES
from benchmarks.suite import SUITE
from benchmarks.suite import label

REPO_ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = REPO_ROOT / "benchmarks/results/tuning/eval"
OUTPUT_PATH = REPO_ROOT / "benchmarks/results/selected/wilcoxon_headline.md"

HEADLINE_PAIRS = [
    (SCORE_FLEX_SDE, PUBLISHED, "less"),
    (FM, PUBLISHED, "less"),
    (SCORE_FLEX_SDE, FM, "two-sided"),
]

COMPETITOR_PAIRS = [(SCORE_FLEX_SDE, competitor, "two-sided") for competitor in COMPETITOR_SPACES]


def load_per_dataset_crps(input_dir: Path) -> dict[str, dict[str, float]]:
    """Return {space: {dataset: mean CRPS over evaluation folds}} for the suite."""
    buckets: dict[str, dict[str, list[float]]] = {space: {} for space in SPACES}
    for path in sorted(input_dir.glob("*.jsonl")):
        with path.open() as file:
            for line in file:
                if not line.strip():
                    continue
                row = json.loads(line)
                space, dataset = row["space"], row["dataset"]
                if space in buckets and dataset in SUITE:
                    buckets[space].setdefault(dataset, []).append(float(row["crps"]))
    return {
        space: {dataset: float(np.mean(values)) for dataset, values in by_dataset.items()}
        for space, by_dataset in buckets.items()
    }


def run_pair(
    space_a: str,
    space_b: str,
    per_dataset: dict[str, dict[str, float]],
    alternative: str,
) -> dict:
    datasets = sorted(set(per_dataset[space_a]) & set(per_dataset[space_b]))
    values_a = np.array([per_dataset[space_a][dataset] for dataset in datasets])
    values_b = np.array([per_dataset[space_b][dataset] for dataset in datasets])
    difference = values_a - values_b  # negative where a has the lower CRPS
    result = wilcoxon(values_a, values_b, alternative=alternative, zero_method="wilcox")
    return {
        "pair": f"{label(space_a)} vs {label(space_b)}",
        "space_a": space_a,
        "space_b": space_b,
        "n": len(datasets),
        "datasets": datasets,
        "difference": difference,
        "median_difference": float(np.median(difference)),
        "n_wins_a": int(np.sum(difference < 0)),
        "n_wins_b": int(np.sum(difference > 0)),
        "n_ties": int(np.sum(difference == 0)),
        "statistic": float(result.statistic),
        "pvalue": float(result.pvalue),
        "alternative": alternative,
    }


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, order preserved."""
    order = np.argsort(pvalues)
    n = len(pvalues)
    adjusted = np.empty(n)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (n - rank) * pvalues[index])
        adjusted[index] = min(running, 1.0)
    return adjusted.tolist()


def fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 1e-3 else f"{p:.3f}"


def render_markdown(
    headline: list[dict],
    competitors: list[dict],
    per_dataset: dict[str, dict[str, float]],
    n_datasets: int,
) -> str:
    lines = [
        "# Paired Wilcoxon signed-rank tests on headline CRPS\n",
        f"Source: `benchmarks/results/tuning/eval/*.jsonl`. Each family's CRPS is averaged "
        f"over 5 evaluation folds per dataset; the paired test runs across the "
        f"{n_datasets}-dataset suite (n={n_datasets}). Lower CRPS is better, so a negative "
        "signed difference favours the left-hand family.\n",
        f"`{CASE_STUDY_DATASET}` is excluded: its rows are patient-grouped, and it is "
        "reported separately as a grouped-split case study.\n",
        "The signed-rank test uses only the signs and rank order of the per-dataset "
        "differences. Effect sizes and confidence intervals for the same comparisons are in "
        "`bootstrap_ci.md`.\n",
        "## Headline comparisons\n",
        "Pre-specified; not multiplicity-adjusted.\n",
        "| Pair | Alt. | n | a-wins | b-wins | ties | median Δ | W | p |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in headline:
        lines.append(
            f"| {row['pair']} | {row['alternative']} | {row['n']} | "
            f"{row['n_wins_a']} | {row['n_wins_b']} | {row['n_ties']} | "
            f"{row['median_difference']:+.4f} | {row['statistic']:.1f} | "
            f"{fmt_p(row['pvalue'])} |"
        )

    lines += [
        "",
        "## Competitor comparisons\n",
        f"Two-sided, Holm-adjusted across the {len(competitors)} comparisons in this block.\n",
        "| Pair | n | a-wins | b-wins | ties | median Δ | W | p | p (Holm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in competitors:
        lines.append(
            f"| {row['pair']} | {row['n']} | {row['n_wins_a']} | {row['n_wins_b']} | "
            f"{row['n_ties']} | {row['median_difference']:+.4f} | {row['statistic']:.1f} | "
            f"{fmt_p(row['pvalue'])} | {fmt_p(row['pvalue_holm'])} |"
        )

    lines += ["", "## Per-dataset mean CRPS (5-fold average)\n"]
    header = ["dataset"] + [label(space) for space in SPACES]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for dataset in SUITE:
        cells = [dataset] + [f"{per_dataset[space][dataset]:.4f}" for space in SPACES]
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## Per-dataset signed differences, headline pairs\n"]
    for row in headline:
        lines += [
            f"### {row['pair']} (alt={row['alternative']})\n",
            "| dataset | Δ CRPS |",
            "|---|---:|",
        ]
        for dataset, difference in zip(row["datasets"], row["difference"], strict=True):
            lines.append(f"| {dataset} | {difference:+.4f} |")
        lines.append("")
    return "\n".join(lines)


def check_complete(per_dataset: dict[str, dict[str, float]]) -> None:
    missing = [(space, dataset) for space in SPACES for dataset in SUITE if dataset not in per_dataset[space]]
    if missing:
        raise RuntimeError(f"Missing evaluation cells for the suite: {missing}")


def summarise(rows: Iterable[dict]) -> None:
    for row in rows:
        adjusted = f"  p_holm={fmt_p(row['pvalue_holm']):<8}" if "pvalue_holm" in row else ""
        print(
            f"  {row['pair']:<46} alt={row['alternative']:<9} "
            f"W={row['statistic']:>6.1f}  p={fmt_p(row['pvalue']):<8}{adjusted}"
            f"  a-wins={row['n_wins_a']}/{row['n']}"
        )


def main() -> None:
    per_dataset = load_per_dataset_crps(INPUT_DIR)
    check_complete(per_dataset)

    headline = [
        run_pair(space_a, space_b, per_dataset, alternative) for space_a, space_b, alternative in HEADLINE_PAIRS
    ]
    competitors = [
        run_pair(space_a, space_b, per_dataset, alternative) for space_a, space_b, alternative in COMPETITOR_PAIRS
    ]
    for row, adjusted in zip(competitors, holm([r["pvalue"] for r in competitors]), strict=True):
        row["pvalue_holm"] = adjusted

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(render_markdown(headline, competitors, per_dataset, len(SUITE)))

    print(f"Wrote {OUTPUT_PATH.relative_to(REPO_ROOT)}")
    print(
        f"Suite: {len(SUITE)} datasets; families: {len(SPACES)} "
        f"({len(HEADLINE_SPACES)} headline, {len(COMPETITOR_SPACES)} competitors)"
    )
    summarise(headline)
    summarise(competitors)


if __name__ == "__main__":
    main()
