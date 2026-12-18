"""Study identity, kept free of Optuna so it can be checked without the bench extras."""

import hashlib
import json
from dataclasses import asdict
from dataclasses import dataclass

from benchmarks.tuning.splits import SPLIT_POLICY_RANDOM


@dataclass(frozen=True)
class Protocol:
    """Identity of a (dataset, search space, split policy) study.

    Two studies with different protocols MUST NOT share trials. The fingerprint
    is stored as an Optuna user_attr; mismatches on resume raise.
    """

    dataset: str
    space_name: str
    protocol_version: str
    n_train: int
    n_test: int
    x_dim: int
    master_seed: int
    n_folds: int
    n_samples: int
    space_fingerprint: str
    split_policy: str = SPLIT_POLICY_RANDOM

    def fingerprint(self) -> str:
        payload = asdict(self)
        # `split_policy` post-dates every study on disk. Dropping it from the payload
        # at its default keeps those fingerprints exactly as they were fingerprinted,
        # so existing studies still resume; a non-default policy changes the
        # fingerprint, which is what we want -- a grouped study must never share
        # trials with a random-split one.
        if payload.get("split_policy") == SPLIT_POLICY_RANDOM:
            payload.pop("split_policy")
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
