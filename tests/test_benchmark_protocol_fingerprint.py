"""Protocol fingerprints must survive the addition of `split_policy`.

133 tuned YAMLs and their Optuna studies are keyed on a fingerprint computed
before the field existed. If adding it perturbed the hash, every study would
refuse to resume and every artifact would become unreproducible, so the default
is excluded from the payload and that exclusion is pinned here.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from benchmarks.tuning.protocol import Protocol
from benchmarks.tuning.splits import SPLIT_POLICY_GROUPED
from benchmarks.tuning.splits import SPLIT_POLICY_RANDOM

REPO_ROOT = Path(__file__).resolve().parents[1]
BEST_PARAMS = REPO_ROOT / "benchmarks/results/tuning/best_params"


def _protocol(**overrides) -> Protocol:
    base = {
        "dataset": "power_plant",
        "space_name": "treeffuser_published",
        "protocol_version": "tune-fold0-eval-folds1-5-v1",
        "n_train": 8611,
        "n_test": 957,
        "x_dim": 3,
        "master_seed": 0,
        "n_folds": 6,
        "n_samples": 100,
        "space_fingerprint": "924d2d23c5f63d49",
    }
    base.update(overrides)
    return Protocol(**base)


def test_default_split_policy_is_random() -> None:
    assert _protocol().split_policy == SPLIT_POLICY_RANDOM


def test_explicit_random_matches_omitted_field() -> None:
    assert _protocol().fingerprint() == _protocol(split_policy=SPLIT_POLICY_RANDOM).fingerprint()


def test_grouped_policy_changes_the_fingerprint() -> None:
    """A grouped study must never share trials with a random-split one."""
    assert _protocol().fingerprint() != _protocol(split_policy=SPLIT_POLICY_GROUPED).fingerprint()


@pytest.mark.skipif(not BEST_PARAMS.is_dir(), reason="tuned artifacts not present")
def test_every_tuned_yaml_still_fingerprints_to_its_stored_value() -> None:
    checked = 0
    drift = []
    for path in sorted(BEST_PARAMS.glob("*.yaml")):
        payload = yaml.safe_load(path.read_text())
        protocol, stored = payload.get("protocol"), payload.get("protocol_fingerprint")
        if not protocol or not stored:
            continue
        checked += 1
        if Protocol(**protocol).fingerprint() != stored:
            drift.append(path.name)
    assert checked > 0, "no tuned YAMLs found to check"
    assert not drift, f"{len(drift)} of {checked} tuned YAMLs changed fingerprint: {drift[:5]}"
