"""Label-free diagnostics for perception confidence.

There are no manual labels, so calibration metrics (Brier score, ECE,
reliability diagrams) are not computed. What can be checked without labels:

* **coverage** -- how often each entity/camera/condition was scored, counted as
  a detector miss, or unavailable, and why;
* **distribution** of the normalised confidence and of the frame-level q;
* **paired condition shift** -- every corrupted variant transition is paired
  with the clean transition at the same episode/frame, and
  ``delta = q_variant - q_clean`` is summarised per condition. A useful q drops
  under perception corruptions (occlusion, blur, exposure) and stays put under
  action-only ones (action noise/outliers, temporal shift).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

from ..ids import TransitionID
from ..scoring.confidence import PerceptionObservation
from .metrics import distribution_summary


def outcome_counts(rows: Sequence[PerceptionObservation]) -> dict[str, Any]:
    outcomes = Counter(r.outcome or "pending" for r in rows)
    reasons = Counter(r.missing_reason for r in rows if r.missing_reason)
    n = len(rows)
    return {
        "n": n,
        "scored": outcomes.get("scored", 0),
        "failure": outcomes.get("failure", 0),
        "unavailable": outcomes.get("unavailable", 0),
        "scored_fraction": round(outcomes.get("scored", 0) / n, 6) if n else None,
        "reasons": dict(sorted(reasons.items())),
    }


def _condition_of(key: str) -> tuple[str, str]:
    """``(condition, clean_key)`` for a transition key."""
    ident = TransitionID.parse(key)
    base, _, condition = ident.dataset_id.partition("__")
    clean = TransitionID(base, ident.episode_index, ident.frame_index).key
    return (condition or "clean"), clean


def paired_condition_shift(
    q_by_key: Mapping[str, float], *, splits: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Per condition: q of a corrupted transition minus q of its clean twin."""
    deltas: dict[str, list[float]] = defaultdict(list)
    unpaired: Counter[str] = Counter()
    for key, value in q_by_key.items():
        condition, clean_key = _condition_of(key)
        if condition == "clean":
            continue
        if splits is not None and splits.get(key) == "train":
            continue
        clean = q_by_key.get(clean_key)
        if value is None or clean is None or not np.isfinite(value) or not np.isfinite(clean):
            unpaired[condition] += 1
            continue
        deltas[condition].append(float(value) - float(clean))
    out: dict[str, Any] = {}
    for condition in sorted(set(deltas) | set(unpaired)):
        d = np.asarray(deltas.get(condition, []), dtype=np.float64)
        out[condition] = {
            "n_pairs": int(d.size),
            "n_unpaired": int(unpaired.get(condition, 0)),
            "mean_delta": round(float(d.mean()), 6) if d.size else None,
            "median_delta": round(float(np.median(d)), 6) if d.size else None,
            "fraction_lower": round(float(np.mean(d < -1e-9)), 6) if d.size else None,
        }
    return out


def confidence_report(
    observations: Sequence[PerceptionObservation],
    q_by_key: Mapping[str, float],
) -> dict[str, Any]:
    """Coverage, distributions and paired condition shift; no labels used."""
    groups: dict[str, dict[str, list[PerceptionObservation]]] = {
        "by_entity": defaultdict(list),
        "by_camera": defaultdict(list),
        "by_condition": defaultdict(list),
        "by_split": defaultdict(list),
    }
    normalized: dict[str, list[float]] = defaultdict(list)
    split_of_key: dict[str, str] = {}
    for row in observations:
        groups["by_entity"][row.entity_id].append(row)
        groups["by_camera"][row.camera_id or "unspecified"].append(row)
        groups["by_condition"][row.condition_id].append(row)
        groups["by_split"][row.split or "unassigned"].append(row)
        split_of_key[row.key] = row.split
        if row.normalized_confidence is not None:
            normalized[f"{row.entity_id}|{row.condition_id}"].append(row.normalized_confidence)

    q_by_condition: dict[str, list[float]] = defaultdict(list)
    for key, value in q_by_key.items():
        q_by_condition[_condition_of(key)[0]].append(value)

    return {
        "labels_used": False,
        "coverage": {
            "overall": outcome_counts(observations),
            **{
                name: {k: outcome_counts(v) for k, v in sorted(rows.items())}
                for name, rows in groups.items()
            },
        },
        "normalized_confidence": {
            name: distribution_summary(np.asarray(values), name=name)
            for name, values in sorted(normalized.items())
        },
        "q_perception": {
            condition: distribution_summary(np.asarray(values, dtype=np.float64), name=condition)
            for condition, values in sorted(q_by_condition.items())
        },
        "paired_condition_shift_non_train": paired_condition_shift(
            q_by_key, splits=split_of_key
        ),
    }
