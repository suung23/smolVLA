r"""Time-aligned visual trust: re-derive the visual scores from raw sidecar columns.

Why: on the team v1 cabinet data the absolute image-quality score mostly tracks
*what the camera is looking at*, not corruption. The overhead view is sharper
and darker during the grasp than while the arm travels, so a steam frame and a
clean frame from a different moment of the task are not comparable, and the
occluder window (which sits at the grasp) even looked "better" than clean
frames (AUROC 0.16). Compared with the same moment of other episodes the
signal is there: every demonstration performs the same task over the same
length, so frame ``t`` of one episode and frame ``t`` of another show roughly
the same scene.

So every per-camera cue ``x`` is divided by the median of ``x`` over all
episodes in the same time bin (``frame_index // bin_frames``). The median is
label-free and, with corruption in a minority of episodes, set by clean ones.

* clarity ``q_iq_c = mean(clip(sqrt(lap / med_lap)), clip(med_bright / bright))``:
  steam blurs (lower Laplacian variance) and brightens the frame.
* visibility ``q_vis_c = clip(vis / med_vis)`` from ``seg_visible__object__<c>``,
  the share of the pot box covered by its SAM mask; an occluder in front of
  the pot lowers it while the detector's box score does not move.

Outputs (written to a new sidecar; the input is not modified):

* ``q_image_quality__<c>`` replaced by the clarity score (old value kept as
  ``q_image_quality_abs__<c>``), ``seg_visibility__object__<c>``;
* ``q_image_quality`` component = mean clarity over cameras, ``v`` recombined
  from the components with the configured lambdas;
* ``q_perception`` = overhead-camera visibility (old kept as raw
  ``q_perception_detector``).

Stride gaps are filled from the nearest scored frame of the same episode, so
every transition carries a value. No ground truth is read.
"""

from __future__ import annotations

import warnings
from typing import Any, Mapping, Sequence

import numpy as np

from ..weighting.selective import fill_nearest_within_episode
from .sidecar import ScoreSidecar


def time_bin_ratio(
    values: np.ndarray, frame_index: np.ndarray, *, bin_frames: int
) -> tuple[np.ndarray, dict[str, Any]]:
    """``values / median(values in the same time bin)``; NaN where undefined."""
    x = np.asarray(values, dtype=np.float64)
    bins = np.asarray(frame_index, dtype=np.int64) // max(int(bin_frames), 1)
    out = np.full(x.shape, np.nan)
    n_bins = n_degenerate = 0
    for b in np.unique(bins):
        m = (bins == b) & np.isfinite(x)
        if not m.any():
            continue
        n_bins += 1
        med = float(np.median(x[m]))
        if med <= 1e-12:
            n_degenerate += 1  # e.g. no dark pixels anywhere at this moment
            continue
        out[m] = x[m] / med
    return out, {"n_bins": n_bins, "n_degenerate_bins": n_degenerate}


def _nanmean(stack: np.ndarray) -> np.ndarray:
    """Mean over axis 0 ignoring NaN; NaN where every entry is NaN (no warning)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(stack, axis=0)


def _fill(arr: np.ndarray, sc: ScoreSidecar) -> np.ndarray:
    return fill_nearest_within_episode(arr, sc.episode_index, sc.frame_index)[0]


def camera_clarity(
    sc: ScoreSidecar, camera: str, *, bin_frames: int
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Time-aligned clarity of one camera from its raw sharpness and brightness."""
    terms: list[np.ndarray] = []
    meta: dict[str, Any] = {}
    lap = sc.raw.get(f"raw_laplacian_var__{camera}")
    if lap is not None:
        r, m = time_bin_ratio(lap, sc.frame_index, bin_frames=bin_frames)
        terms.append(np.clip(np.sqrt(np.maximum(r, 0.0)), 0.0, 1.0))
        meta["sharpness"] = m
    bright = sc.raw.get(f"raw_mean_brightness__{camera}")
    if bright is not None:
        # Steam lifts the whole frame; brighter than this moment usually is
        # -> lower. (The dark-pixel fraction would be the sharper cue, but its
        # median is 0 in most time bins, so it is undefined there.)
        r, m = time_bin_ratio(bright, sc.frame_index, bin_frames=bin_frames)
        with np.errstate(divide="ignore", invalid="ignore"):
            terms.append(np.clip(1.0 / r, 0.0, 1.0))
        meta["brightness"] = m
    if not terms:
        return None, meta
    q = _nanmean(np.stack(terms))
    return _fill(q, sc), meta


def recombine_v(
    sc: ScoreSidecar, lambdas: Mapping[str, float]
) -> np.ndarray:
    """v from components with renormalised lambdas over the available ones."""
    num = np.zeros(len(sc))
    den = np.zeros(len(sc))
    for name, lam in lambdas.items():
        arr = sc.components.get(name)
        if arr is None or lam <= 0:
            continue
        a = _fill(np.asarray(arr, dtype=np.float64), sc)
        ok = np.isfinite(a)
        num += np.where(ok, lam * a, 0.0)
        den += np.where(ok, lam, 0.0)
    return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)


def apply_visual_trust(
    sc: ScoreSidecar,
    cameras: Sequence[str],
    *,
    lambdas: Mapping[str, float],
    visibility: ScoreSidecar | None = None,
    perception_camera: str | None = None,
    bin_frames: int = 50,
    dataset_id: str | None = None,
) -> ScoreSidecar:
    """New sidecar with time-aligned clarity, visibility, v and q_perception."""
    raw = dict(sc.raw)
    components = {k: np.asarray(v) for k, v in sc.components.items()}
    meta: dict[str, Any] = {"bin_frames": bin_frames, "cameras": {}}

    clarity: list[np.ndarray] = []
    for cam in cameras:
        q, m = camera_clarity(sc, cam, bin_frames=bin_frames)
        meta["cameras"][cam] = {"clarity": m}
        if q is None:
            continue
        old = raw.get(f"q_image_quality__{cam}")
        if old is not None:
            raw[f"q_image_quality_abs__{cam}"] = np.asarray(old)
        raw[f"q_image_quality__{cam}"] = q.astype(np.float32)
        clarity.append(q)

    if visibility is not None:
        pos = visibility.align_to(sc.keys, required=False)
        for cam in cameras:
            col = visibility.raw.get(f"seg_visible__object__{cam}")
            if col is None:
                continue
            vis = np.where(pos >= 0, np.asarray(col, dtype=np.float64)[np.maximum(pos, 0)], np.nan)
            raw[f"seg_visible__object__{cam}"] = vis.astype(np.float32)
            r, m = time_bin_ratio(vis, sc.frame_index, bin_frames=bin_frames)
            q_vis = _fill(np.clip(r, 0.0, 1.0), sc)
            raw[f"seg_visibility__object__{cam}"] = q_vis.astype(np.float32)
            meta["cameras"].setdefault(cam, {})["visibility"] = m | {
                "n_with_detection": int(np.isfinite(vis).sum())
            }

    if clarity:
        if "q_image_quality" in components:
            components["q_image_quality_abs"] = components["q_image_quality"]
        components["q_image_quality"] = _nanmean(np.stack(clarity)).astype(np.float32)
    v = recombine_v(
        ScoreSidecar(
            dataset_id=sc.dataset_id, keys=sc.keys, episode_index=sc.episode_index,
            frame_index=sc.frame_index, components=components,
        ),
        lambdas,
    )

    q_perception = sc.q_perception
    pcol = raw.get(f"seg_visibility__object__{perception_camera}") if perception_camera else None
    if pcol is not None:
        if sc.q_perception is not None:
            raw["q_perception_detector"] = np.asarray(sc.q_perception, dtype=np.float32)
        q_perception = np.asarray(pcol, dtype=np.float32)
        meta["q_perception"] = f"seg_visibility__object__{perception_camera}"

    new_meta = dict(sc.meta)
    new_meta["visual_trust"] = meta
    return ScoreSidecar(
        dataset_id=dataset_id or sc.dataset_id,
        keys=sc.keys,
        episode_index=sc.episode_index,
        frame_index=sc.frame_index,
        v=v.astype(np.float32),
        c=sc.c,
        q_perception=q_perception,
        components=components,
        flags=dict(sc.flags),
        raw=raw,
        meta=new_meta,
    )
