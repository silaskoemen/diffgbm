import json

import pytest
from benchmarks.scripts import summarize_robustness
from benchmarks.scripts import wilcoxon_headline
from benchmarks.suite import CASE_STUDY_DATASET
from benchmarks.suite import DISPLAY
from benchmarks.suite import SPACES
from benchmarks.suite import SUITE
from benchmarks.suite import label


def _fold_row(dataset, space, fold, crps):
    return {
        "dataset": dataset,
        "space": space,
        "eval_fold": fold,
        "crps": crps,
        "crps_skill_score": 0.7,
        "sample_time": 1.0,
        "quantile_mace": 0.05,
        "interval_50_abs_coverage_error": 0.02,
        "interval_90_abs_coverage_error": 0.02,
        "interval_95_abs_coverage_error": 0.02,
        "pit_ks_pvalue": 0.5,
        "n_train_fold": 500,
    }


def _suite_rows():
    rows = []
    for dataset_index, dataset in enumerate(SUITE):
        for space_index, space in enumerate(SPACES):
            for fold in range(1, 6):
                crps = 1.0 + 0.1 * space_index + 0.01 * dataset_index + 0.001 * fold
                rows.append(_fold_row(dataset, space, fold, crps))
    return rows


def test_suite_excludes_the_grouped_dataset_and_covers_every_family():
    assert len(SUITE) == 10
    assert CASE_STUDY_DATASET not in SUITE
    assert "quantile_forest" in SPACES
    assert all(space in DISPLAY for space in SPACES)
    assert label("not_a_space") == "not_a_space"


def test_dataset_means_ignores_the_case_study_dataset():
    rows = _suite_rows()
    rows += [_fold_row(CASE_STUDY_DATASET, SPACES[0], fold, 9.0) for fold in range(1, 6)]

    datasets, means = summarize_robustness.dataset_means(rows)

    assert datasets == SUITE
    assert not any(dataset == CASE_STUDY_DATASET for dataset, _ in means)


def test_dataset_means_rejects_an_incomplete_suite():
    rows = [row for row in _suite_rows() if row["dataset"] != SUITE[-1]]

    with pytest.raises(RuntimeError, match="Missing tuned evaluation pairs"):
        summarize_robustness.dataset_means(rows)


def test_case_study_section_says_so_when_the_grouped_run_is_missing():
    lines = summarize_robustness.render_case_study([])

    body = "\n".join(lines)
    assert "Not available" in body
    assert "deliberately not reported" in body


def test_case_study_section_tables_the_rows_it_has():
    rows = [
        _fold_row(CASE_STUDY_DATASET, space, fold, 1.0 + 0.5 * index)
        for index, space in enumerate(summarize_robustness.CASE_STUDY_SPACES[:2])
        for fold in range(1, 4)
    ]

    body = "\n".join(summarize_robustness.render_case_study(rows))

    assert "Patient-grouped splits" in body
    assert "| 3 | 1.0000 |" in body
    # The two rows that have not run are named rather than silently dropped.
    assert "Rows not yet run" in body
    assert DISPLAY["deep_ensemble"] in body


def test_holm_matches_a_worked_example():
    adjusted = wilcoxon_headline.holm([0.01, 0.02, 0.03, 0.04])

    assert adjusted == pytest.approx([0.04, 0.06, 0.06, 0.06])


def test_holm_is_monotone_and_never_shrinks_a_pvalue():
    pvalues = [0.5, 0.001, 0.2, 0.04, 0.9]

    adjusted = wilcoxon_headline.holm(pvalues)

    assert all(a >= p for a, p in zip(adjusted, pvalues, strict=True))
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    ranked = [adjusted[i] for i in order]
    assert ranked == sorted(ranked)


def test_wilcoxon_loader_keeps_the_suite_and_drops_the_case_study(tmp_path):
    rows = _suite_rows()
    rows += [_fold_row(CASE_STUDY_DATASET, SPACES[0], fold, 9.0) for fold in range(1, 6)]
    path = tmp_path / "eval.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")

    per_dataset = wilcoxon_headline.load_per_dataset_crps(tmp_path)

    assert sorted(per_dataset[SPACES[0]]) == sorted(SUITE)
    wilcoxon_headline.check_complete(per_dataset)
