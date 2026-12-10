"""Paired score comparison against the clean copy of the same frame (E4).

The v1 Hub conditions are all built from the same source episodes:
``train_clean`` holds every one of them uncorrupted, and ``train_visual`` /
``train_action`` / ``train_both`` hold a corrupted copy of some. A frame of a
corrupted episode therefore has an exact clean twin, found through
``source_episode_map.json`` (``source_episode_id`` + ``source_start_frame``).

AUROC answers "does the score separate corrupted from clean frames"; it mixes
the effect of the corruption with whatever makes episodes differ anyway (scene,
lighting, a pot hidden behind the door). The paired difference ``score(corrupted
frame) - score(same frame, clean)`` removes the second part: it is how much the
score moved *because of* the corruption.

Reported per corruption and per score:

* the mean paired difference with a bootstrap CI over episodes (the frames of
  one episode are not independent, so the episode is the resampling unit),
* a standardised effect ``mean / std`` of the per-episode differences, which
  makes a visibility score and a perception confidence comparable,
* the share of frames whose score dropped.

Two control groups guard the reading: episodes that are clean in both repos
(differences must be ~0, otherwise scoring is not reproducible) and the
untouched frames of corrupted episodes.

Evaluation only: uses the corruption manifest, feeds nothing back into scoring.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from ..ids import SEP
from ..scoring.sidecar import ScoreSidecar

#: Group names for the two controls.
CONTROL_CLEAN_EPISODES = "control__episodes_clean_in_both"
CONTROL_UNTOUCHED_FRAMES = "control__untouched_frames_of_corrupted_episodes"


def score_series(sidecar: ScoreSidecar) -> dict[str, np.ndarray]:
    """Every score column of a sidecar: v, c, q_perception and all components."""
    out: dict[str, np.ndarray] = {}
    for name in ("v", "c", "q_perception"):
        arr = getattr(sidecar, name)
        if arr is not None:
            out[name] = np.asarray(arr, dtype=np.float64)
    for name, arr in sorted(sidecar.components.items()):
        out[name] = np.asarray(arr, dtype=np.float64)
    return out


def match_to_clean(
    variant: ScoreSidecar,
    clean: ScoreSidecar,
    variant_map: Mapping[str, Mapping[str, Any]],
    clean_map: Mapping[str, Mapping[str, Any]],
) -> tuple[np.ndarray, dict[str, int]]:
    """Row of ``clean`` holding the same source frame, per row of ``variant``.

    Returns ``(positions, counts)``; a position is -1 when the source episode is
    not in the clean repo or that frame was not scored there (different stride).
    """
    clean_by_source: dict[int, tuple[int, int]] = {}
    for ep, info in clean_map.items():
        if info.get("visual") is not None or info.get("action") is not None:
            continue  # a clean reference must itself be uncorrupted
        clean_by_source[int(info["source_episode_id"])] = (
            int(ep),
            int(info.get("source_start_frame", 0)),
        )
    clean_row = {
        (int(e), int(f)): i
        for i, (e, f) in enumerate(zip(clean.episode_index, clean.frame_index))
    }

    pos = np.full(len(variant), -1, dtype=np.int64)
    no_source = no_frame = 0
    for i, (e, f) in enumerate(zip(variant.episode_index, variant.frame_index)):
        info = variant_map.get(str(int(e)))
        ref = clean_by_source.get(int(info["source_episode_id"])) if info else None
        if ref is None:
            no_source += 1
            continue
        source_frame = int(f) + int(info.get("source_start_frame", 0))
        j = clean_row.get((ref[0], source_frame - ref[1]))
        if j is None:
            no_frame += 1
            continue
        pos[i] = j
    return pos, {
        "n_rows": int(len(variant)),
        "n_matched": int((pos >= 0).sum()),
        "n_source_episode_not_in_clean": no_source,
        "n_frame_not_scored_in_clean": no_frame,
    }


def _episode_bootstrap(per_episode: np.ndarray, *, n_boot: int, seed: int) -> list[float] | None:
    if per_episode.size < 2:
        return None
    rng = np.random.default_rng(seed)
    means = per_episode[rng.integers(0, per_episode.size, size=(n_boot, per_episode.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def paired_stats(
    delta: np.ndarray, episodes: np.ndarray, *, n_boot: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """Summary of paired differences; rows with a non-finite difference are dropped."""
    delta = np.asarray(delta, dtype=np.float64)
    episodes = np.asarray(episodes)
    ok = np.isfinite(delta)
    d, ep = delta[ok], episodes[ok]
    if d.size == 0:
        return {"n_frames": 0, "n_episodes": 0, "status": "no_finite_pairs"}
    per_ep = np.array([d[ep == e].mean() for e in np.unique(ep)])
    ci = _episode_bootstrap(per_ep, n_boot=n_boot, seed=seed)
    sd = float(per_ep.std(ddof=1)) if per_ep.size > 1 else 0.0
    return {
        "n_frames": int(d.size),
        "n_episodes": int(per_ep.size),
        "n_dropped_non_finite": int((~ok).sum()),
        "mean_difference": round(float(per_ep.mean()), 6),
        "frame_mean_difference": round(float(d.mean()), 6),
        "median_difference": round(float(np.median(d)), 6),
        "ci95_episode_bootstrap": ci,
        "excludes_zero": bool(ci is not None and (ci[0] > 0 or ci[1] < 0)),
        # mean / sd of per-episode differences; unit-free, comparable across scores
        "standardized_effect": round(float(per_ep.mean()) / sd, 4) if sd > 1e-12 else None,
        "fraction_frames_decreased": round(float((d < -1e-9).mean()), 4),
        "fraction_frames_increased": round(float((d > 1e-9).mean()), 4),
    }


def paired_score_report(
    variant: ScoreSidecar,
    clean: ScoreSidecar,
    *,
    variant_map: Mapping[str, Mapping[str, Any]],
    clean_map: Mapping[str, Mapping[str, Any]],
    manifest: Mapping[str, Any] | None,
    series: Sequence[str] | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Per corruption, per score: ``score(variant frame) - score(clean twin)``.

    ``variant_map`` / ``clean_map`` are the two repos' ``source_episode_map.json``;
    ``manifest`` is the variant's corruption manifest (``svdt team-manifest``).
    """
    pos, counts = match_to_clean(variant, clean, variant_map, clean_map)
    if counts["n_matched"] == 0:
        raise ValueError(
            "no frame of the variant sidecar has a clean twin: check that both sidecars "
            "were scored with the same stride and that the clean sidecar is train_clean"
        )
    matched = pos >= 0
    a, b = score_series(variant), score_series(clean)
    names = [n for n in a if n in b]
    if series:
        unknown = sorted(set(series) - set(names))
        if unknown:
            raise ValueError(f"scores not present in both sidecars: {unknown}; available: {names}")
        names = [n for n in names if n in set(series)]
    delta = {n: np.where(matched, a[n] - b[n][np.clip(pos, 0, None)], np.nan) for n in names}

    row_of = {str(k).split(SEP, 1)[1]: i for i, k in enumerate(variant.keys)}
    ep = np.asarray(variant.episode_index, dtype=np.int64)

    groups: dict[str, np.ndarray] = {}
    not_in_sidecar: dict[str, int] = {}
    any_affected = np.zeros(len(variant), dtype=bool)
    for var in (manifest or {}).get("variants", []):
        mask = np.zeros(len(variant), dtype=bool)
        missing = 0
        for key in var.get("affected_transitions", []):
            i = row_of.get(str(key).split(SEP, 1)[1])
            if i is None:
                missing += 1  # frames skipped by the scoring stride
            else:
                mask[i] = True
        groups[str(var["spec_name"])] = mask
        not_in_sidecar[str(var["spec_name"])] = missing
        any_affected |= mask

    corrupted_eps = {
        int(e) for e, info in variant_map.items()
        if info.get("visual") is not None or info.get("action") is not None
    }
    in_corrupted_ep = np.isin(ep, sorted(corrupted_eps))
    groups[CONTROL_CLEAN_EPISODES] = ~in_corrupted_ep
    groups[CONTROL_UNTOUCHED_FRAMES] = in_corrupted_ep & ~any_affected

    out_groups: dict[str, Any] = {}
    for gname, mask in groups.items():
        sel = mask & matched
        entry: dict[str, Any] = {
            "n_frames_in_group": int(mask.sum()),
            "n_frames_matched": int(sel.sum()),
            "scores": {
                n: paired_stats(delta[n][sel], ep[sel], n_boot=n_boot, seed=seed) for n in names
            },
        }
        if gname in not_in_sidecar:
            entry["n_manifest_frames_not_scored"] = not_in_sidecar[gname]
            # train_both stacks a visual and an action corruption on one episode,
            # so a drop in this group may belong to the other corruption.
            entry["frames_shared_with"] = {
                other: int((mask & groups[other]).sum())
                for other in not_in_sidecar
                if other != gname and (mask & groups[other]).any()
            }
        ranked = [
            (n, s["standardized_effect"])
            for n, s in entry["scores"].items()
            if s.get("standardized_effect") is not None
        ]
        # most negative first: the score that reacts most strongly to this corruption
        entry["scores_by_standardized_drop"] = [n for n, _ in sorted(ranked, key=lambda t: t[1])]
        out_groups[gname] = entry

    control = out_groups[CONTROL_CLEAN_EPISODES]["scores"]
    drift = {
        n: s["frame_mean_difference"]
        for n, s in control.items()
        if s.get("n_frames") and abs(s["frame_mean_difference"]) > 1e-3
    }
    return {
        "kind": "paired_score_report",
        "variant_dataset_id": variant.dataset_id,
        "clean_dataset_id": clean.dataset_id,
        "matching": counts,
        "scores_compared": names,
        "difference": "variant - clean (negative = the score dropped under corruption)",
        "sampling_unit": "episode (bootstrap over per-episode mean differences)",
        "groups": out_groups,
        "control_check": {
            "passed": not drift,
            "scores_differing_on_identical_episodes": drift,
            "note": (
                "episodes that are clean in both repos hold the same frames, so their "
                "scores should agree; a difference means scoring is not reproducible "
                "(video decoding, detector nondeterminism, or a per-dataset reference "
                "scale such as the q_perception normalisation)"
            ),
        },
    }
