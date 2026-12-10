"""Episode-level train/val/test splits.

Order matters and is enforced here: **split first, corrupt second**. A
corrupted copy inherits its parent episode's split, so an original and its
variant can never land on opposite sides of the boundary. Clean test episodes
are additionally marked so that threshold tuning can refuse to touch them.

The split is derived from a seeded permutation of the sorted episode list, so
the same (episodes, fractions, seed) always yields the same assignment -- a
re-run never reshuffles an experiment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..config import SplitConfig
from ..io_utils import fingerprint, read_json, write_json

SPLITS = ("train", "val", "test")


@dataclass
class EpisodeSplit:
    """Which parent episode belongs to which split."""

    dataset_id: str
    assignment: dict[int, str]
    seed: int
    fractions: dict[str, float]
    #: Episodes that must never be used for training or threshold tuning.
    protected_test: list[int] = field(default_factory=list)

    def episodes(self, split: str) -> list[int]:
        if split not in SPLITS:
            raise KeyError(f"unknown split {split!r}; expected {list(SPLITS)}")
        return sorted(e for e, s in self.assignment.items() if s == split)

    def split_of(self, episode_index: int) -> str:
        try:
            return self.assignment[int(episode_index)]
        except KeyError as exc:
            raise KeyError(
                f"episode {episode_index} has no split assignment in {self.dataset_id}"
            ) from exc

    def counts(self) -> dict[str, int]:
        return {s: len(self.episodes(s)) for s in SPLITS}

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "seed": self.seed,
            "fractions": self.fractions,
            "counts": self.counts(),
            "assignment": {str(k): v for k, v in sorted(self.assignment.items())},
            "protected_test_episodes": sorted(self.protected_test),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EpisodeSplit":
        return cls(
            dataset_id=data["dataset_id"],
            assignment={int(k): str(v) for k, v in data["assignment"].items()},
            seed=int(data["seed"]),
            fractions=dict(data["fractions"]),
            protected_test=[int(e) for e in data.get("protected_test_episodes", [])],
        )


def make_split(
    episodes: Sequence[int],
    cfg: SplitConfig,
    *,
    dataset_id: str,
) -> EpisodeSplit:
    """Assign whole episodes to splits with a seeded permutation.

    Sizes are allocated largest-remainder style so that no split is empty when
    its fraction is non-zero and enough episodes exist -- a silently empty
    validation set would make threshold tuning impossible to notice.
    """
    cfg.validate()
    eps = sorted({int(e) for e in episodes})
    n = len(eps)
    if n == 0:
        raise ValueError("cannot split an empty episode list")

    fractions = {"train": cfg.train, "val": cfg.val, "test": cfg.test}
    exact = {s: fractions[s] * n for s in SPLITS}
    counts = {s: int(np.floor(exact[s])) for s in SPLITS}
    # Guarantee at least one episode wherever a non-zero fraction was asked for.
    for s in SPLITS:
        if fractions[s] > 0 and counts[s] == 0 and sum(counts.values()) < n:
            counts[s] = 1
    remainder = n - sum(counts.values())
    if remainder > 0:
        order = sorted(SPLITS, key=lambda s: (-(exact[s] - counts[s]), s))
        for i in range(remainder):
            counts[order[i % len(order)]] += 1
    while sum(counts.values()) > n:
        biggest = max(SPLITS, key=lambda s: counts[s])
        counts[biggest] -= 1

    rng = np.random.default_rng(cfg.seed)
    shuffled = list(np.asarray(eps)[rng.permutation(n)])
    assignment: dict[int, str] = {}
    cursor = 0
    for s in SPLITS:
        for e in shuffled[cursor : cursor + counts[s]]:
            assignment[int(e)] = s
        cursor += counts[s]

    test_eps = [e for e, s in assignment.items() if s == "test"]
    return EpisodeSplit(
        dataset_id=dataset_id,
        assignment=assignment,
        seed=cfg.seed,
        fractions=fractions,
        protected_test=sorted(test_eps),
    )


def split_path(root: str | Path, dataset_id: str) -> Path:
    return Path(root) / f"split__{dataset_id}.json"


def save_split(
    split: EpisodeSplit, root: str | Path, *, extra: Mapping[str, Any] | None = None
) -> Path:
    """Write the split with an input fingerprint so re-runs are detectable."""
    payload: dict[str, Any] = {
        "kind": "episode_split",
        "fingerprint": fingerprint(
            {
                "dataset_id": split.dataset_id,
                "seed": split.seed,
                "fractions": split.fractions,
                "episodes": sorted(split.assignment),
            }
        ),
        **split.to_dict(),
    }
    if extra:
        payload["extra"] = dict(extra)
    return write_json(split_path(root, split.dataset_id), payload)


def load_split(root: str | Path, dataset_id: str) -> EpisodeSplit:
    path = split_path(root, dataset_id)
    data = read_json(path)
    if not isinstance(data, dict):
        raise FileNotFoundError(
            f"no split found at {path}. Run `svdt split` for this dataset first."
        )
    return EpisodeSplit.from_dict(data)


# --------------------------------------------------------------------------- #
# leakage checks
# --------------------------------------------------------------------------- #


@dataclass
class LeakageReport:
    ok: bool
    checks: dict[str, Any] = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)

    def raise_if_bad(self) -> "LeakageReport":
        if not self.ok:
            raise AssertionError(
                "episode split leakage detected:\n  " + "\n  ".join(self.violations)
            )
        return self


def check_variant_split_consistency(
    split: EpisodeSplit,
    variants: Mapping[str, Mapping[int, int]],
    *,
    variant_splits: Mapping[str, Mapping[int, str]] | None = None,
) -> LeakageReport:
    """Verify every corrupted copy sits in its parent episode's split.

    ``variants`` maps ``variant_dataset_id -> {variant_episode: parent_episode}``.
    ``variant_splits`` optionally supplies what split each variant episode was
    actually assigned, so a mistake in the generator is caught rather than
    assumed away.
    """
    violations: list[str] = []
    per_variant: dict[str, Any] = {}
    for variant_id, mapping in variants.items():
        mismatches: list[str] = []
        parents_seen: dict[int, list[int]] = {}
        for var_ep, parent_ep in mapping.items():
            try:
                expected = split.split_of(parent_ep)
            except KeyError:
                mismatches.append(
                    f"{variant_id} episode {var_ep} claims parent {parent_ep}, "
                    "which has no split assignment"
                )
                continue
            parents_seen.setdefault(int(parent_ep), []).append(int(var_ep))
            if variant_splits is not None:
                actual = variant_splits.get(variant_id, {}).get(var_ep)
                if actual is not None and actual != expected:
                    mismatches.append(
                        f"{variant_id} episode {var_ep} is in split {actual!r} but its "
                        f"parent episode {parent_ep} is in {expected!r}"
                    )
        per_variant[variant_id] = {
            "episodes": len(mapping),
            "distinct_parents": len(parents_seen),
            "splits": _count_splits(split, mapping.values()),
            "mismatches": len(mismatches),
        }
        violations.extend(mismatches)
    return LeakageReport(
        ok=not violations,
        checks={"variants": per_variant, "parent_counts": split.counts()},
        violations=violations,
    )


def _count_splits(split: EpisodeSplit, parents: Iterable[int]) -> dict[str, int]:
    out = {s: 0 for s in SPLITS}
    for p in parents:
        try:
            out[split.split_of(p)] += 1
        except KeyError:
            continue
    return out


def check_no_parent_overlap(split: EpisodeSplit) -> LeakageReport:
    """Verify no parent episode was assigned to more than one split."""
    seen: dict[int, str] = {}
    violations = []
    for ep, s in split.assignment.items():
        if ep in seen and seen[ep] != s:
            violations.append(f"episode {ep} assigned to both {seen[ep]} and {s}")
        seen[ep] = s
    missing_split = [s for s in SPLITS if split.fractions.get(s, 0) > 0 and not split.episodes(s)]
    for s in missing_split:
        violations.append(f"split {s!r} has a non-zero fraction but no episodes")
    return LeakageReport(
        ok=not violations, checks={"counts": split.counts()}, violations=violations
    )


def training_episodes(
    split: EpisodeSplit, *, include_val: bool = False
) -> list[int]:
    """Episodes usable for gradient updates. Test episodes are never included."""
    eps = split.episodes("train")
    if include_val:
        eps = sorted(eps + split.episodes("val"))
    return eps


def tuning_episodes(split: EpisodeSplit) -> list[int]:
    """Episodes usable for tuning alpha / w_min / thresholds: validation only."""
    return split.episodes("val")
