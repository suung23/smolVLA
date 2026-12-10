r"""Transition weights.

.. math::

   w_t = \operatorname{clip}\bigl(\alpha v_t + (1-\alpha) c_t,\; w_{\min},\; 1\bigr)

Defaults ``alpha=0.5``, ``w_min=0.15``. Both are *initial* values and may only
be tuned on validation episodes -- :func:`svdt.data.splits.tuning_episodes` is
what a tuning script is expected to ask for.

The five training conditions all come out of this one function:

=====================  ==========================================
``method``             effect
=====================  ==========================================
``uniform``            every weight is 1 (identical to the
                       unweighted baseline, bit for bit)
``visibility_only``    alpha = 1
``reliability_only``   alpha = 0
``combined``           alpha as configured
``hard_filter``        weight 1 above the threshold, 0 below
=====================  ==========================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from ..config import WeightingConfig


def v_model_score_terms(sidecar_meta: Mapping[str, Any]) -> list[str]:
    """Model-score terms mixed into a sidecar's ``v_t``; empty for data-only v_t.

    Reads ``v_meta.model_score_terms`` (and that of every merged part). A
    sidecar scored before the term was recorded is judged by its lambdas: a
    positive ``segmentation`` lambda means the raw backend score is inside v_t.
    """
    metas: list[Mapping[str, Any]] = [sidecar_meta]
    for dataset_id in sidecar_meta.get("merged_from", []) or []:
        part = sidecar_meta.get(dataset_id)
        if isinstance(part, Mapping):
            metas.append(part)
    terms: set[str] = set()
    for meta in metas:
        v_meta = meta.get("v_meta")
        if not isinstance(v_meta, Mapping):
            continue
        if "model_score_terms" in v_meta:
            terms.update(str(t) for t in v_meta.get("model_score_terms") or [])
        elif float((v_meta.get("lambdas") or {}).get("segmentation", 0.0) or 0.0) > 0.0:
            terms.add("segmentation")
    return sorted(terms)


@dataclass
class WeightResult:
    """Weights plus everything needed to explain them."""

    keys: np.ndarray
    w: np.ndarray
    #: Pre-clip trust score ``alpha*v + (1-alpha)*c``.
    trust: np.ndarray
    #: True where the transition had no usable score and the fallback applied.
    missing: np.ndarray
    #: True where the transition is excluded from training entirely.
    dropped: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)
    #: ``factorized`` only: per-transition action weight ``w_act``; ``w`` then
    #: holds the observation weight ``w_obs`` of a chunk's anchor frame.
    w_action: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.keys)

    def as_mapping(self) -> dict[str, float]:
        return {str(k): float(w) for k, w in zip(self.keys, self.w)}


def compute_weights(
    cfg: WeightingConfig,
    *,
    keys: np.ndarray,
    v: np.ndarray | None = None,
    c: np.ndarray | None = None,
    q_perception: np.ndarray | None = None,
    v_model_score_terms: Sequence[str] = (),
) -> WeightResult:
    """Apply the weighting formula to aligned score arrays.

    ``v``/``c`` may contain NaN for transitions a scorer could not evaluate.
    Those are resolved by ``cfg.missing_handling`` -- ``w_min`` (default, keep
    the sample at the floor), ``one`` (treat as fully trusted) or ``drop``
    (exclude it) -- and are always reported, never hidden.

    ``v_model_score_terms`` names model-score terms inside ``v`` (see
    :func:`v_model_score_terms`). A method that uses both such a ``v`` and
    ``q_perception`` is refused, because both would count the same detector
    scores.
    """
    cfg.validate()
    keys = np.asarray(keys, dtype=object)
    n = len(keys)
    alpha = cfg.effective_alpha()
    if cfg.method == "factorized":
        return _factorized_weights(
            cfg,
            keys=keys,
            v=v,
            c=c,
            q_perception=q_perception,
            v_model_score_terms=v_model_score_terms,
        )
    coefficients: dict[str, float] = {
        "visibility_only": {"v": 1.0},
        "reliability_only": {"c": 1.0},
        "perception_only": {"q_perception": 1.0},
        "combined": {"v": alpha, "c": 1.0 - alpha},
        "hard_filter": {"v": alpha, "c": 1.0 - alpha},
        "visibility_perception": {"v": cfg.beta_visibility, "q_perception": cfg.beta_perception},
        "perception_reliability": {"q_perception": cfg.beta_perception, "c": cfg.beta_reliability},
        "combined_three_way": {
            "v": cfg.beta_visibility,
            "q_perception": cfg.beta_perception,
            "c": cfg.beta_reliability,
        },
    }.get(cfg.method, {})
    if cfg.method in {"oracle", "small_loss", "selective"}:
        raise ValueError(
            f"weighting method {cfg.method!r} is not a function of (v, c, q) alone: "
            "oracle needs the corruption manifest (oracle_weights), selective the "
            "per-camera sidecar columns (svdt.weighting.selective), and small_loss "
            "is computed per batch inside the lerobot training loop"
        )
    coefficients = {name: float(w) for name, w in coefficients.items() if w > 0}
    if cfg.method != "uniform" and not coefficients:
        raise ValueError(f"weighting method {cfg.method!r} has no positive input coefficients")
    if cfg.method == "uniform":
        # Bit-for-bit identical to unweighted training: every sample weighs 1,
        # so the normalised weighted mean reduces to the plain mean.
        return WeightResult(
            keys=keys,
            w=np.ones(n, dtype=np.float32),
            trust=np.ones(n, dtype=np.float32),
            missing=np.zeros(n, dtype=bool),
            dropped=np.zeros(n, dtype=bool),
            meta={
                "method": "uniform",
                "alpha": None,
                "w_min": None,
                "note": "uniform weighting is exactly the unweighted baseline",
            },
        )
    return _weights_from_coefficients(
        cfg,
        coefficients,
        keys=keys,
        values_in={"v": v, "c": c, "q_perception": q_perception},
        v_model_score_terms=v_model_score_terms,
        alpha=alpha,
    )


def _prepare_scores(arr: np.ndarray | None, name: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    if arr is None:
        return np.zeros(n), np.zeros(n, dtype=bool)
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    if a.size != n:
        raise ValueError(f"{name} has {a.size} values but there are {n} keys")
    ok = np.isfinite(a)
    if np.any(ok & ((a < -1e-6) | (a > 1 + 1e-6))):
        raise ValueError(f"{name} must lie in [0,1]")
    return np.where(ok, np.clip(a, 0.0, 1.0), 0.0), ok


def _weights_from_coefficients(
    cfg: WeightingConfig,
    coefficients: Mapping[str, float],
    *,
    keys: np.ndarray,
    values_in: Mapping[str, np.ndarray | None],
    v_model_score_terms: Sequence[str],
    alpha: float | None,
    label: str | None = None,
) -> WeightResult:
    """clip(normalised weighted sum of the named scores, w_min, w_max)."""
    method = label or cfg.method
    n = len(keys)
    shared_terms = sorted(v_model_score_terms)
    if shared_terms and "v" in coefficients and "q_perception" in coefficients:
        raise ValueError(
            f"weighting method {method!r} combines q_perception with a v_t that "
            f"already contains model scores {shared_terms}; rescore with "
            "visibility.lambda_segmentation=0 so the detector score is counted once"
        )
    prepared = {name: _prepare_scores(values_in.get(name), name, n) for name in ("v", "c", "q_perception")}
    arrays = {name: arr for name, (arr, _) in prepared.items()}
    availability = {name: ok for name, (_, ok) in prepared.items()}
    missing_inputs = [name for name in coefficients if values_in.get(name) is None]
    if missing_inputs:
        raise ValueError(
            f"weighting method {method!r} needs scores: {', '.join(missing_inputs)}"
        )
    required = list(coefficients)
    all_present = np.logical_and.reduce([availability[name] for name in required])
    any_present = np.logical_or.reduce([availability[name] for name in required])
    missing = ~all_present
    partial = missing & any_present
    numerator = np.zeros(n, dtype=np.float64)
    denominator = np.zeros(n, dtype=np.float64)
    for name, coefficient in coefficients.items():
        present = availability[name]
        numerator += coefficient * arrays[name] * present
        denominator += coefficient * present
    with np.errstate(invalid="ignore", divide="ignore"):
        trust = np.where(denominator > 0, numerator / np.maximum(denominator, 1e-12), 0.0)
    if cfg.missing_handling != "renormalize":
        trust = numerator / max(sum(coefficients.values()), 1e-12)
    else:
        missing = missing & ~partial
    dropped = np.zeros(n, dtype=bool)

    if cfg.method == "hard_filter":
        keep = trust >= cfg.hard_filter_threshold
        w = np.where(keep, 1.0, 0.0)
        dropped = ~keep
    else:
        w = np.clip(trust, cfg.w_min, cfg.w_max)

    # Resolve transitions that still have no usable score at all.
    if missing.any():
        if cfg.missing_handling in {"w_min", "renormalize"}:
            w = np.where(missing, cfg.w_min if cfg.method != "hard_filter" else 0.0, w)
            if cfg.method == "hard_filter":
                dropped = dropped | missing
        elif cfg.missing_handling == "one":
            w = np.where(missing, 1.0, w)
            dropped = dropped & ~missing
        else:  # drop
            w = np.where(missing, 0.0, w)
            dropped = dropped | missing
        trust = np.where(missing, np.nan, trust)

    return WeightResult(
        keys=keys,
        w=w.astype(np.float32),
        trust=trust.astype(np.float32),
        missing=missing,
        dropped=dropped,
        meta={
            "method": method,
            "alpha": alpha if cfg.method in {"combined", "hard_filter", "visibility_only", "reliability_only"} else None,
            "alpha_configured": cfg.alpha,
            "w_min": cfg.w_min,
            "w_max": cfg.w_max,
            "hard_filter_threshold": (
                cfg.hard_filter_threshold if cfg.method == "hard_filter" else None
            ),
            "missing_handling": cfg.missing_handling,
            "n_partial_scores_renormalized": int(partial.sum()),
            "chunk_alignment": cfg.chunk_alignment,
            "uses_visibility": "v" in coefficients,
            "uses_reliability": "c" in coefficients,
            "uses_perception": "q_perception" in coefficients,
            "v_model_score_terms": shared_terms,
            "coefficients": dict(coefficients),
        },
    )


def _factorized_weights(
    cfg: WeightingConfig,
    *,
    keys: np.ndarray,
    v: np.ndarray | None,
    c: np.ndarray | None,
    q_perception: np.ndarray | None,
    v_model_score_terms: Sequence[str],
) -> WeightResult:
    r"""Observation and action weights, kept apart.

    .. math::

       w_{i,k} = w^{obs}_{t_i} \cdot w^{act}_{t_i + k}

    An ACT or SmolVLA sample conditions on the single frame ``t`` and supervises the
    actions ``t .. t+H-1``. The frame's quality (``v``, ``q_perception``,
    mixed by ``beta_visibility``/``beta_perception``) therefore scales the
    whole chunk, while each recorded action's reliability ``c`` scales only its
    own step. ``WeightResult.w`` holds ``w_obs`` and ``w_action`` holds
    ``w_act``; both are clipped to ``[w_min, w_max]`` with the usual missing
    handling.
    """
    obs_coefficients = {
        name: float(beta)
        for name, beta in (("v", cfg.beta_visibility), ("q_perception", cfg.beta_perception))
        if beta > 0
    }
    values_in = {"v": v, "c": c, "q_perception": q_perception}
    obs = _weights_from_coefficients(
        cfg,
        obs_coefficients,
        keys=keys,
        values_in=values_in,
        v_model_score_terms=v_model_score_terms,
        alpha=None,
        label="factorized:observation",
    )
    act = _weights_from_coefficients(
        cfg,
        {"c": 1.0},
        keys=keys,
        values_in=values_in,
        v_model_score_terms=(),
        alpha=None,
        label="factorized:action",
    )
    meta = dict(obs.meta)
    meta.update(
        {
            "method": "factorized",
            "uses_reliability": True,
            "observation_coefficients": obs.meta["coefficients"],
            "action_coefficients": act.meta["coefficients"],
            "n_action_missing": int(act.missing.sum()),
            "formula": "w[i,k] = w_obs(t_i) * w_act(t_i + k)",
        }
    )
    return WeightResult(
        keys=keys,
        w=obs.w,
        trust=obs.trust,
        missing=obs.missing,
        dropped=obs.dropped | act.dropped,
        meta=meta,
        w_action=act.w,
    )


# --------------------------------------------------------------------------- #
# baselines and bounds
# --------------------------------------------------------------------------- #

_VISUAL_OPS = frozenset({"occlusion", "blur", "exposure", "haze"})
_ACTION_OPS = frozenset({"action_noise", "action_outlier", "temporal_shift"})


def manifest_axis_labels(
    manifest: Mapping[str, Any], keys: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """``(visual_corrupted, action_corrupted)`` per key, from a corruption manifest.

    A variant's axis is its ``axis`` field (team v1 manifests) or, failing
    that, the kinds of its ``ops``. A compound variant with both kinds marks
    its affected transitions on both axes: the manifest stores one frame list
    per variant, so the two cannot be told apart there.
    """
    lookup = {str(k): i for i, k in enumerate(keys)}
    visual = np.zeros(len(keys), dtype=bool)
    action = np.zeros(len(keys), dtype=bool)
    per_spec: dict[str, Any] = {}
    unmatched = 0
    for variant in manifest.get("variants", []):
        axis = variant.get("axis")
        if axis is None:
            kinds = {str(o.get("type")) for o in variant.get("ops", [])}
            has_v, has_a = bool(kinds & _VISUAL_OPS), bool(kinds & _ACTION_OPS)
            axis = "both" if has_v and has_a else "visual" if has_v else "action" if has_a else None
        if axis not in {"visual", "action", "both"}:
            raise ValueError(
                f"manifest variant {variant.get('spec_name')!r} has no usable axis "
                "(expected an 'axis' field or known 'ops')"
            )
        idx = [lookup[k] for k in variant.get("affected_transitions", []) if k in lookup]
        unmatched += len(variant.get("affected_transitions", [])) - len(idx)
        if axis in {"visual", "both"}:
            visual[idx] = True
        if axis in {"action", "both"}:
            action[idx] = True
        per_spec[str(variant.get("spec_name"))] = {"axis": axis, "n_matched": len(idx)}
    return visual, action, {"per_spec": per_spec, "n_manifest_keys_not_in_dataset": unmatched}


def oracle_weights(
    cfg: WeightingConfig, *, keys: np.ndarray, manifest: Mapping[str, Any]
) -> WeightResult:
    """Upper bound: weights from the injected-corruption ground truth.

    ``w_obs = w_min`` where the manifest says the observation was corrupted,
    ``w_act = w_min`` where it says the action was, 1 elsewhere, combined per
    chunk step like ``factorized``. No learned or measured score is involved,
    so this is what a perfect scorer would give the same weighting rule. It is
    an evaluation device and must never be reported as a deployable method.
    """
    cfg.validate()
    keys = np.asarray(keys, dtype=object)
    visual, action, info = manifest_axis_labels(manifest, keys)
    n = len(keys)
    if n and not (visual.any() or action.any()):
        raise ValueError(
            "the corruption manifest marks no transition of this dataset; check "
            "that dataset.corruption_manifest belongs to this dataset (dataset_id in keys)"
        )
    w_obs = np.where(visual, cfg.w_min, 1.0).astype(np.float32)
    w_act = np.where(action, cfg.w_min, 1.0).astype(np.float32)
    return WeightResult(
        keys=keys,
        w=w_obs,
        trust=np.where(visual, 0.0, 1.0).astype(np.float32),
        missing=np.zeros(n, dtype=bool),
        dropped=np.zeros(n, dtype=bool),
        meta={
            "method": "oracle",
            "alpha": None,
            "w_min": cfg.w_min,
            "w_max": 1.0,
            "missing_handling": cfg.missing_handling,
            "chunk_alignment": cfg.chunk_alignment,
            "uses_visibility": False,
            "uses_reliability": False,
            "uses_perception": False,
            "uses_corruption_labels": True,
            "formula": "w[i,k] = (w_min if visual-corrupted(t_i) else 1) * (w_min if action-corrupted(t_i+k) else 1)",
            "n_visual_corrupted": int(visual.sum()),
            "n_action_corrupted": int(action.sum()),
            **info,
        },
        w_action=w_act,
    )


def shuffle_weight_result(result: WeightResult, seed: int) -> WeightResult:
    """Control: the same weights, handed to random transitions.

    ``w`` (and ``w_action``) are permuted with one permutation each, so every
    marginal distribution, the weight sum and the effective sample size are
    exactly those of the unshuffled method.
    """
    rng = np.random.default_rng(int(seed))
    n = len(result.keys)
    perm = rng.permutation(n)
    w_action = None
    if result.w_action is not None:
        w_action = np.asarray(result.w_action)[rng.permutation(n)]
    meta = dict(result.meta)
    meta["shuffled"] = True
    meta["shuffle_seed"] = int(seed)
    meta["method"] = f"{meta.get('method')}+shuffled"
    return WeightResult(
        keys=result.keys,
        w=np.asarray(result.w)[perm],
        trust=np.asarray(result.trust)[perm],
        missing=np.asarray(result.missing)[perm],
        dropped=np.asarray(result.dropped)[perm],
        meta=meta,
        w_action=w_action,
    )


def small_loss_batch_weights(
    losses: np.ndarray, *, fraction: float, w_min: float
) -> tuple[np.ndarray, dict[str, Any]]:
    """Loss-based baseline: down-weight the highest-loss samples of a batch.

    The ``round(fraction * B)`` samples with the largest per-sample loss get
    ``w_min``; the rest get 1. This is the "small-loss trick" from the noisy
    label literature in its plainest form, and it uses no score at all --
    which is the point of the comparison.
    """
    values = np.asarray(losses, dtype=np.float64).reshape(-1)
    w = np.ones(values.size, dtype=np.float64)
    k = int(round(float(fraction) * values.size))
    k = min(max(k, 0), max(values.size - 1, 0))  # never down-weight the whole batch
    if k > 0:
        top = np.argsort(-values, kind="stable")[:k]
        w[top] = float(w_min)
    return w, {"n_down_weighted": int(k), "small_loss_fraction": float(fraction)}


def hard_filter_mask(result: WeightResult) -> np.ndarray:
    """Transitions a hard-filter run keeps."""
    return ~np.asarray(result.dropped, dtype=bool)


def chunk_weights(
    anchor_weights: np.ndarray,
    *,
    alignment: str,
    chunk_member_weights: np.ndarray | None = None,
    pad_mask: np.ndarray | None = None,
) -> np.ndarray:
    r"""Map per-transition weights onto action-chunk samples (ACT, SmolVLA).

    A training sample anchored at ``t`` supervises the chunk
    ``a_t ... a_{t+H-1}``, so one sample has one weight but ``H`` scored
    transitions behind it. Three documented conventions:

    ``anchor`` (default)
        The sample inherits ``w_t`` of its anchor transition. The anchor is the
        transition whose observation the policy actually conditions on, so this
        is the convention that matches "weight the transition".

    ``chunk_mean`` / ``chunk_min``
        Aggregate ``w`` over the chunk's **non-padding** steps. ``chunk_min`` is
        the conservative choice: one untrustworthy future action drags the whole
        chunk down.

    Padding steps are excluded from the aggregation, and a sample whose chunk is
    entirely padding gets weight 0 so it leaves both numerator and denominator.

    Args:
        anchor_weights: ``(B,)`` weight of each sample's anchor transition.
        alignment: ``anchor`` | ``chunk_mean`` | ``chunk_min``.
        chunk_member_weights: ``(B, H)`` weight of every transition in the
            chunk; required for the aggregate conventions.
        pad_mask: ``(B, H)`` ``True`` where the step is padding.
    """
    anchor = np.asarray(anchor_weights, dtype=np.float64).reshape(-1)
    if alignment == "anchor":
        if pad_mask is None:
            return anchor.astype(np.float32)
        valid = ~np.asarray(pad_mask, dtype=bool)
        all_pad = ~valid.any(axis=1)
        return np.where(all_pad, 0.0, anchor).astype(np.float32)

    if chunk_member_weights is None:
        raise ValueError(
            f"chunk_alignment={alignment!r} needs chunk_member_weights of shape (B, H)"
        )
    members = np.asarray(chunk_member_weights, dtype=np.float64)
    if members.ndim != 2 or members.shape[0] != anchor.size:
        raise ValueError(
            f"chunk_member_weights must be (B, H) with B={anchor.size}, got {members.shape}"
        )
    if pad_mask is None:
        valid = np.ones_like(members, dtype=bool)
    else:
        valid = ~np.asarray(pad_mask, dtype=bool)
        if valid.shape != members.shape:
            raise ValueError(
                f"pad_mask shape {valid.shape} does not match chunk weights {members.shape}"
            )
    counts = valid.sum(axis=1)
    all_pad = counts == 0

    if alignment == "chunk_mean":
        total = np.where(valid, members, 0.0).sum(axis=1)
        # `where=` without `out=` leaves the skipped entries uninitialised, so
        # the all-padding rows are given an explicit 0 before the divide.
        out = np.zeros_like(total)
        np.divide(total, np.maximum(counts, 1), out=out, where=counts > 0)
    elif alignment == "chunk_min":
        filled = np.where(valid, members, np.inf)
        out = filled.min(axis=1)
        out = np.where(np.isfinite(out), out, 0.0)
    else:
        raise ValueError(f"unknown chunk_alignment {alignment!r}")
    return np.where(all_pad, 0.0, out).astype(np.float32)


def weight_report(result: WeightResult, *, n_total: int | None = None) -> dict[str, Any]:
    """Applied-transition accounting, as the evaluation section requires."""
    w = np.asarray(result.w, dtype=np.float64)
    n = w.size
    kept = w > 0
    out: dict[str, Any] = {
        **result.meta,
        "n_transitions_scored": int(n),
        "n_transitions_total": int(n_total if n_total is not None else n),
        "n_applied": int(kept.sum()),
        "n_dropped": int(np.asarray(result.dropped, dtype=bool).sum()),
        "n_missing_score": int(np.asarray(result.missing, dtype=bool).sum()),
        "retained_fraction": round(float(kept.mean()), 6) if n else None,
        "weight_sum": round(float(w.sum()), 6),
        "weight_mean": round(float(w.mean()), 6) if n else None,
        "weight_std": round(float(w.std()), 6) if n else None,
        "effective_sample_size": (
            round(float(w.sum() ** 2 / np.maximum((w**2).sum(), 1e-12)), 3) if n else None
        ),
    }
    if n:
        qs = np.percentile(w, [0, 5, 25, 50, 75, 95, 100])
        out["weight_quantiles"] = {
            "min": round(float(qs[0]), 6),
            "p05": round(float(qs[1]), 6),
            "p25": round(float(qs[2]), 6),
            "median": round(float(qs[3]), 6),
            "p75": round(float(qs[4]), 6),
            "p95": round(float(qs[5]), 6),
            "max": round(float(qs[6]), 6),
        }
        out["weight_histogram"] = np.histogram(w, bins=10, range=(0.0, 1.0))[0].tolist()
        if result.w_action is not None:
            wa = np.asarray(result.w_action, dtype=np.float64)
            out["action_weight_mean"] = round(float(wa.mean()), 6)
            out["action_weight_histogram"] = np.histogram(wa, bins=10, range=(0.0, 1.0))[0].tolist()
            # Weight of the anchor step itself, w_obs(t) * w_act(t).
            out["anchor_step_weight_mean"] = round(float((w * wa).mean()), 6)
        trust = np.asarray(result.trust, dtype=np.float64)
        finite = trust[np.isfinite(trust)]
        if finite.size:
            out["trust_mean"] = round(float(finite.mean()), 6)
            # The uniform method has no floor (w_min is None there), so there is
            # nothing to be "at the floor" of.
            floor = result.meta.get("w_min")
            out["trust_at_floor_fraction"] = (
                round(float(np.mean(finite <= float(floor) + 1e-9)), 6)
                if floor is not None
                else None
            )
    return out
