"""Task-relevant perception confidence without manual labels.

The project does not hand-label perception outcomes, so raw detector scores are
not calibrated against a success criterion. Each raw score is instead mapped
onto ``[0, 1]`` by a fixed, label-free and declared transform, then aggregated
per transition:

``reference_percentile`` (default)
    ``q = clip(s / P_k(s_ref), 0, 1)``. The reference is the k-th percentile of
    the same model/entity's scores on *clean, non-test* episodes -- the same
    convention as the sharpness reference inside v_t. A score at or above the
    dataset's typical good detection reads as 1.
``identity``
    ``q = clip(s, 0, 1)`` for scores that already live on ``[0, 1]``.

q is therefore a *relative* confidence, not a probability of success. Its
usefulness is judged label-free (:mod:`svdt.eval.confidence`): it should drop
under injected perception corruptions, not under action-only ones, and it has
to improve held-out training results.

Observation outcomes
--------------------
``scored``
    A raw score was available and normalised.
``failure``
    The model ran and found nothing (``missing_reason="not_detected"``). With
    ``miss_policy="failure"`` (default) it counts as confidence 0: the model
    provides none of that entity's information.
``unavailable``
    Nothing is known -- frame not sampled, model not run, no score, or no
    reference to normalise against. Never replaced by a number.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..ids import TransitionID

# Why an observation has no raw score. Only NOT_DETECTED is a model failure;
# every other reason means "unknown".
NOT_DETECTED = "not_detected"
NOT_SAMPLED = "not_sampled"
MODEL_NOT_RUN = "model_not_run"
NO_OFFLINE_MASK = "no_offline_mask"
NO_EVIDENCE = "no_evidence"
SCORE_MISSING = "score_missing"
SCORE_COLUMN_UNAVAILABLE = "score_column_unavailable"
INSUFFICIENT_REFERENCE = "insufficient_reference"
FAILURE_REASONS = frozenset({NOT_DETECTED})

#: What ``evidence=False`` means for each segmentation backend. Only the
#: prompted backend actually ran a model on the frame and came back empty.
ABSENT_EVIDENCE_REASON = {
    "prompted": NOT_DETECTED,
    "mask_track": NO_OFFLINE_MASK,
    "null": MODEL_NOT_RUN,
}

NORMALIZATIONS = ("reference_percentile", "identity")
MISS_POLICIES = ("failure", "unavailable")
CAMERA_AGGREGATIONS = ("maximum", "mean", "minimum")


@dataclass
class PerceptionObservation:
    key: str
    entity_id: str
    entity_role: str
    output_type: str
    camera_id: str
    raw_confidence: float | None
    raw_score_type: str
    model_id: str
    model_version: str
    condition_id: str = "clean"
    severity: str = ""
    available: bool = True
    missing_reason: str = ""
    #: ``scored`` | ``failure`` | ``unavailable``; empty before normalisation.
    outcome: str = ""
    normalized_confidence: float | None = None
    normalizer_id: str = ""
    split: str = ""
    timestamp: float | None = None
    fps: float | None = None
    stride: int | None = None
    timestamp_source: str = ""

    def __post_init__(self) -> None:
        if not self.key or not self.entity_id or not self.output_type:
            raise ValueError("key, entity_id, and output_type are required")
        TransitionID.parse(self.key)
        if self.raw_confidence is not None and not math.isfinite(float(self.raw_confidence)):
            self.raw_confidence = None
        if self.raw_confidence is None:
            self.available = False
            self.missing_reason = self.missing_reason or SCORE_MISSING
            self.normalized_confidence = None

    @property
    def normalization_group(self) -> tuple[str, str, str, str, str]:
        """Scores are only comparable within one model, score type and entity."""
        return (
            self.model_id,
            self.model_version,
            self.output_type,
            self.raw_score_type,
            self.entity_id,
        )


@dataclass
class ScoreNormalizer:
    method: str
    group: tuple[str, ...]
    percentile: float | None
    reference: float | None
    n_reference: int
    normalizer_id: str

    def apply(self, value: float) -> float:
        x = float(value)
        if self.method == "identity":
            return float(np.clip(x, 0.0, 1.0))
        if self.method == "reference_percentile":
            assert self.reference is not None and self.reference > 0
            return float(np.clip(x / self.reference, 0.0, 1.0))
        raise ValueError(f"unknown normalization {self.method!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalizer_id(payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return f"{payload['method']}:{hashlib.sha256(text.encode()).hexdigest()[:16]}"


def fit_normalizers(
    observations: Sequence[PerceptionObservation],
    *,
    reference_episodes: Iterable[int],
    method: str = "reference_percentile",
    percentile: float = 90.0,
    min_reference_samples: int = 20,
) -> dict[tuple[str, ...], ScoreNormalizer]:
    """One label-free normaliser per model/score-type/entity group.

    The reference uses only finite raw scores from ``reference_episodes``
    (train + validation, never test) of the clean recording, so neither test
    data nor injected corruptions move the scale. A group with fewer than
    ``min_reference_samples`` reference scores gets no normaliser; its rows
    become unavailable rather than being scaled by a guess.
    """
    if method not in NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {NORMALIZATIONS}, got {method!r}")
    if not 0.0 < float(percentile) <= 100.0:
        raise ValueError("reference percentile must lie in (0, 100]")
    reference_set = {int(e) for e in reference_episodes}
    groups: dict[tuple[str, ...], list[float]] = {}
    seen: set[tuple[str, ...]] = set()
    for row in observations:
        seen.add(row.normalization_group)
        if row.raw_confidence is None or row.condition_id != "clean":
            continue
        if TransitionID.parse(row.key).episode_index not in reference_set:
            continue
        groups.setdefault(row.normalization_group, []).append(float(row.raw_confidence))

    fitted: dict[tuple[str, ...], ScoreNormalizer] = {}
    for group in sorted(seen):
        values = np.asarray(groups.get(group, []), dtype=np.float64)
        if method == "identity":
            payload = {"method": method, "group": group}
            fitted[group] = ScoreNormalizer(
                method, group, None, None, int(values.size), _normalizer_id(payload)
            )
            continue
        if values.size < max(int(min_reference_samples), 1):
            continue
        reference = float(np.percentile(values, float(percentile)))
        if not math.isfinite(reference) or reference <= 1e-12:
            continue
        payload = {
            "method": method,
            "group": group,
            "percentile": float(percentile),
            "reference": round(reference, 9),
            "n": int(values.size),
        }
        fitted[group] = ScoreNormalizer(
            method, group, float(percentile), reference, int(values.size), _normalizer_id(payload)
        )
    return fitted


def apply_normalizers(
    observations: Sequence[PerceptionObservation],
    normalizers: Mapping[tuple[str, ...], ScoreNormalizer],
    *,
    episode_splits: Mapping[int, str],
    miss_policy: str = "failure",
) -> list[PerceptionObservation]:
    """Set each row's outcome and normalised confidence; never invent a score."""
    if miss_policy not in MISS_POLICIES:
        raise ValueError(f"miss_policy must be one of {MISS_POLICIES}, got {miss_policy!r}")
    out: list[PerceptionObservation] = []
    for row in observations:
        row.split = episode_splits.get(TransitionID.parse(row.key).episode_index, "unassigned")
        row.normalized_confidence = None
        row.normalizer_id = ""
        if row.raw_confidence is not None:
            norm = normalizers.get(row.normalization_group)
            if norm is None:
                row.outcome, row.available = "unavailable", False
                row.missing_reason = INSUFFICIENT_REFERENCE
            else:
                row.outcome, row.available, row.missing_reason = "scored", True, ""
                row.normalized_confidence = norm.apply(row.raw_confidence)
                row.normalizer_id = norm.normalizer_id
        elif row.missing_reason in FAILURE_REASONS and miss_policy == "failure":
            row.outcome, row.available = "failure", True
            row.normalized_confidence = 0.0
            row.normalizer_id = "miss_policy:failure"
        else:
            row.outcome, row.available = "unavailable", False
        out.append(row)
    return out


def _bool(text: str | None, default: bool = True) -> bool:
    if text is None or not str(text).strip():
        return default
    return str(text).strip().lower() not in {"0", "false", "no"}


def load_predictions_csv(path: str | Path) -> list[PerceptionObservation]:
    """Load instance-level model predictions; no labels are read.

    Columns: key, entity_id, entity_role, output_type, camera_id,
    raw_confidence, raw_score_type, model_id, model_version, condition_id,
    severity, available, missing_reason, and optionally timestamp, fps, stride,
    timestamp_source. A missed detection is a row with an empty
    raw_confidence and ``missing_reason=not_detected``.
    """
    with Path(path).open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out: list[PerceptionObservation] = []
    for pred in rows:
        raw_text = (pred.get("raw_confidence") or "").strip()
        available = _bool(pred.get("available"))
        raw = float(raw_text) if raw_text and available else None
        out.append(
            PerceptionObservation(
                key=pred["key"],
                entity_id=pred["entity_id"],
                entity_role=pred.get("entity_role", ""),
                output_type=pred["output_type"],
                camera_id=pred.get("camera_id", ""),
                raw_confidence=raw,
                raw_score_type=pred.get("raw_score_type") or "backend_confidence",
                model_id=pred.get("model_id") or "unknown",
                model_version=pred.get("model_version") or "unknown",
                condition_id=pred.get("condition_id") or "clean",
                severity=pred.get("severity", ""),
                available=available,
                missing_reason=pred.get("missing_reason", ""),
                timestamp=float(pred["timestamp"]) if (pred.get("timestamp") or "").strip() else None,
                fps=float(pred["fps"]) if (pred.get("fps") or "").strip() else None,
                stride=int(pred["stride"]) if (pred.get("stride") or "").strip() else None,
                timestamp_source=pred.get("timestamp_source", ""),
            )
        )
    return out


def _segmentation_meta(sidecar_meta: Mapping[str, Any]) -> Mapping[str, Any]:
    v_meta = sidecar_meta.get("v_meta") or {}
    return v_meta.get("segmentation") or {} if isinstance(v_meta, Mapping) else {}


def observations_from_score_sidecar(
    sidecar: Any,
    *,
    cameras: Sequence[str],
    entities: Sequence[Any] = (),
    model_id: str = "unknown",
    model_version: str = "unknown",
    fps: float | None = None,
    stride: int | None = None,
) -> list[PerceptionObservation]:
    """Build entity/camera rows from the raw backend scores in a score sidecar.

    An entity with a ``prompt`` reads that prompt's score
    (``seg_prompt_score__<role>__<camera>__<i>``); otherwise the role's best
    detection score (``seg_confidence__<role>__<camera>``). The per-camera
    evidence column (-1 not sampled, 0 nothing found, 1 detected) decides why a
    score is absent, so a strided frame, a model that never ran and a model
    that ran and missed are kept apart.
    """
    specs = list(entities) or [
        type("Entity", (), {"entity_id": r, "role": r, "output_type": "detection", "prompt": None})()
        for r in ("object", "gripper")
    ]
    seg_meta = _segmentation_meta(getattr(sidecar, "meta", {}) or {})
    backend = str(seg_meta.get("backend", ""))
    absent_reason = ABSENT_EVIDENCE_REASON.get(backend, NO_EVIDENCE)
    prompts: Mapping[str, Sequence[str]] = seg_meta.get("prompts") or {}

    sources = [(str(s.role), getattr(s, "prompt", None) or None) for s in specs]
    if len(sources) != len(set(sources)):
        raise ValueError(
            "two perception entities read the same role/prompt score; give each "
            "entity its own prompt or supply --predictions with one row per entity"
        )

    keys = [str(k) for k in sidecar.keys]
    identities = [TransitionID.parse(k) for k in keys]
    conditions = [
        (i.dataset_id.split("__", 1)[1] if "__" in i.dataset_id else "clean") for i in identities
    ]
    rows: list[PerceptionObservation] = []
    for spec in specs:
        role = str(spec.role)
        prompt = getattr(spec, "prompt", None) or None
        if prompt is not None:
            role_prompts = list(prompts.get(role, []))
            if prompt not in role_prompts:
                raise ValueError(
                    f"entity {spec.entity_id!r}: prompt {prompt!r} is not among the "
                    f"backend prompts recorded for role {role!r}: {role_prompts}"
                )
            p_index = role_prompts.index(prompt)
        for camera in cameras:
            column = (
                f"seg_prompt_score__{role}__{camera}__{p_index}"
                if prompt is not None
                else f"seg_confidence__{role}__{camera}"
            )
            raw = sidecar.raw.get(column)
            evidence = sidecar.raw.get(f"seg_evidence__{role}__{camera}")
            for index, key in enumerate(keys):
                ev = int(evidence[index]) if evidence is not None else None
                value = float(raw[index]) if raw is not None else float("nan")
                score = value if math.isfinite(value) else None
                if ev == -1:
                    reason = NOT_SAMPLED
                elif raw is None:
                    reason = SCORE_COLUMN_UNAVAILABLE
                elif score is not None:
                    reason = ""
                elif ev == 0:
                    reason = absent_reason
                elif ev == 1 and prompt is not None and backend == "prompted":
                    reason = NOT_DETECTED  # the role was found, this entity was not
                else:
                    reason = SCORE_MISSING
                identity = identities[index]
                rows.append(
                    PerceptionObservation(
                        key=key,
                        entity_id=str(spec.entity_id),
                        entity_role=role,
                        output_type=str(spec.output_type),
                        camera_id=str(camera),
                        raw_confidence=score if ev != -1 else None,
                        raw_score_type="prompt_score" if prompt is not None else "backend_confidence",
                        model_id=model_id,
                        model_version=model_version,
                        condition_id=conditions[index],
                        timestamp=(identity.frame_index / fps if fps and fps > 0 else None),
                        fps=fps,
                        stride=stride,
                        timestamp_source=("frame_index/fps" if fps and fps > 0 else ""),
                        missing_reason=reason,
                    )
                )
    return rows


def write_observations(path: str | Path, observations: Sequence[PerceptionObservation]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        for row in observations:
            f.write(json.dumps(asdict(row), ensure_ascii=False, allow_nan=False) + "\n")


def read_observations(path: str | Path) -> list[PerceptionObservation]:
    out = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(PerceptionObservation(**json.loads(line)))
    return out


def aggregate_by_transition(
    observations: Sequence[PerceptionObservation],
    *,
    entity_weights: Mapping[str, float] | None = None,
    critical_entities: Iterable[str] = (),
    camera_aggregation: str = "maximum",
    expected_entities: Iterable[str] = (),
) -> dict[str, float]:
    """Frame-level q from entity/camera confidences.

    Cameras are combined per entity (default ``maximum``: an entity is
    perceived if any camera perceives it; per-camera values stay in the
    observation file). Entities are combined by an importance-weighted
    geometric mean. An unavailable non-critical entity is left out and the
    weights renormalised; an unavailable critical entity makes the frame
    unavailable, and a critical entity's value caps the frame so another
    entity's high score cannot mask it.
    """
    if camera_aggregation not in CAMERA_AGGREGATIONS:
        raise ValueError(f"camera_aggregation must be one of {CAMERA_AGGREGATIONS}")
    weights = dict(entity_weights or {})
    critical = set(critical_entities)
    expected_configured = set(expected_entities)
    grouped: dict[str, dict[str, list[float]]] = {}
    expected: dict[str, set[str]] = {}
    for row in observations:
        expected.setdefault(row.key, set()).add(row.entity_id)
        if row.available and row.normalized_confidence is not None:
            grouped.setdefault(row.key, {}).setdefault(row.entity_id, []).append(
                float(row.normalized_confidence)
            )

    reduce = {"maximum": np.max, "mean": np.mean, "minimum": np.min}[camera_aggregation]
    output: dict[str, float] = {}
    for key, entities in expected.items():
        entities = entities | expected_configured
        values = {
            entity: float(reduce(np.asarray(cams, dtype=np.float64)))
            for entity, cams in grouped.get(key, {}).items()
        }
        if critical & (entities - set(values)):
            output[key] = float("nan")
            continue
        usable = {k: v for k, v in values.items() if weights.get(k, 1.0) > 0}
        if not usable:
            output[key] = float("nan")
            continue
        w = np.asarray([weights.get(k, 1.0) for k in usable], dtype=np.float64)
        x = np.asarray([usable[k] for k in usable], dtype=np.float64)
        geo = float(np.exp(np.sum(w * np.log(np.clip(x, 1e-12, 1.0))) / w.sum()))
        if critical:
            geo = min(geo, min(values[k] for k in critical if k in values))
        output[key] = geo
    return output


def sampled_keys(observations: Sequence[PerceptionObservation]) -> set[str]:
    """Transitions whose frame the perception model actually looked at."""
    return {row.key for row in observations if row.missing_reason != NOT_SAMPLED}


def align_unsampled(
    keys: Sequence[str],
    scores: Mapping[str, float],
    *,
    sampled: set[str],
    max_frames: int,
) -> tuple[dict[str, float], dict[str, int]]:
    """Give each unsampled transition the score of its nearest sampled frame.

    Frames are matched within the same dataset variant and episode and at most
    ``max_frames`` apart (ties go to the earlier frame). Returns the filled
    scores and, for every borrowed value, the frame it came from, so the
    sidecar can flag aligned values instead of passing them off as measured.
    """
    filled = {k: v for k, v in scores.items()}
    sources: dict[str, int] = {}
    if max_frames <= 0:
        return filled, sources
    by_episode: dict[tuple[str, int], list[tuple[int, str]]] = {}
    for key in sampled:
        if key not in scores:
            continue
        ident = TransitionID.parse(key)
        by_episode.setdefault((ident.dataset_id, ident.episode_index), []).append(
            (ident.frame_index, key)
        )
    index = {
        group: (np.asarray([f for f, _ in sorted(items)]), [k for _, k in sorted(items)])
        for group, items in by_episode.items()
    }
    for key in keys:
        key = str(key)
        if key in sampled:
            continue
        ident = TransitionID.parse(key)
        found = index.get((ident.dataset_id, ident.episode_index))
        if found is None:
            continue
        frames, frame_keys = found
        pos = int(np.searchsorted(frames, ident.frame_index))
        candidates = [p for p in (pos - 1, pos) if 0 <= p < len(frames)]
        best = min(candidates, key=lambda p: (abs(int(frames[p]) - ident.frame_index), frames[p]))
        if abs(int(frames[best]) - ident.frame_index) > max_frames:
            continue
        value = scores.get(frame_keys[best])
        if value is None or not math.isfinite(value):
            continue
        filled[key] = float(value)
        sources[key] = int(frames[best])
    return filled, sources
