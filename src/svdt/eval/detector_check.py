"""Look at what the prompted detector sees before scoring a whole dataset (P0-3).

Scoring four v1 conditions on three cameras is hours of GPU time, and every
later result (E1, E4, the selective gate) rests on the detector finding the
pot, the cabinet door and the grippers. This module runs the configured
segmentation backend on a few frames per camera from a clean episode, a steam
episode and an occluded episode, and writes:

* one overlay sheet per (episode, camera): the detection boxes plus each
  prompt's raw score, for a human to judge;
* ``detector_check.json``: per kind (clean / steam / object) and camera, the
  detection rate and mean score per role and per prompt, and the measured
  throughput with an estimate of the full scoring time.

What to look for: on clean frames the pot/door/gripper should be found on the
views where they are visible; on the occluded window of ``cam_high`` the pot
score should drop while the wrist cameras stay unchanged. If clean frames
already score low, fix the prompts or thresholds before scoring.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..io_utils import ensure_dir

#: Kinds of episode a check samples, in report order.
KINDS = ("clean", "steam", "object")


def pick_check_episodes(
    episode_map: Mapping[str, Mapping[str, Any]], *, per_kind: int = 1
) -> dict[str, list[int]]:
    """First ``per_kind`` episodes that are clean, steam-only-visual and occluded.

    Episodes with an action corruption are skipped when a purely visual one
    exists: the detector sees images only, and a clean action keeps the sample
    reusable for later comparisons.
    """
    out: dict[str, list[int]] = {k: [] for k in KINDS}
    ordered = sorted(episode_map.items(), key=lambda kv: int(kv[0]))
    for prefer_clean_action in (True, False):
        for ep, info in ordered:
            visual = info.get("visual")
            kind = "clean" if visual is None else str(visual)
            if kind not in out or len(out[kind]) >= per_kind or int(ep) in out[kind]:
                continue
            if prefer_clean_action and info.get("action") is not None:
                continue
            if kind == "clean" and info.get("action") is not None:
                continue  # a "clean" reference must be clean on both axes
            out[kind].append(int(ep))
    return {k: v for k, v in out.items() if v}


def occlusion_windows(manifest: Mapping[str, Any] | None) -> dict[int, tuple[int, int]]:
    """``episode -> (first, last+1)`` frame window of the object occluder."""
    out: dict[int, tuple[int, int]] = {}
    for var in (manifest or {}).get("variants", []):
        if var.get("spec_name") != "v1_object_occlusion":
            continue
        for ep, frames in (var.get("affected_frames") or {}).items():
            if frames:
                out[int(ep)] = (int(min(frames)), int(max(frames)) + 1)
    return out


def sample_frames(length: int, n: int, window: tuple[int, int] | None = None) -> np.ndarray:
    """``n`` evenly spaced frame numbers, inside ``window`` when given."""
    lo, hi = (0, length) if window is None else (max(0, window[0]), min(length, window[1]))
    if hi <= lo:
        return np.array([], dtype=np.int64)
    return np.unique(np.linspace(lo, hi - 1, num=max(1, n)).round().astype(np.int64))


def summarize_detections(records: Sequence[Mapping[str, Any]], *, box_threshold: float | None = None) -> dict[str, Any]:
    """Per kind and camera: detection rate / mean score per role and per prompt.

    ``records`` hold one entry per (frame, camera): ``kind``, ``camera``,
    ``targets`` (``role -> {"evidence": bool, "confidence": float | None}``) and
    ``prompt_scores`` (``role -> {prompt: best raw score}``).
    """
    out: dict[str, Any] = {}
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for rec in records:
        groups.setdefault((str(rec["kind"]), str(rec["camera"])), []).append(rec)
    for (kind, camera), recs in sorted(groups.items()):
        roles: dict[str, Any] = {}
        prompts: dict[str, Any] = {}
        for role in sorted({r for rec in recs for r in rec["targets"]}):
            hits = [rec["targets"][role] for rec in recs if role in rec["targets"]]
            found = [h for h in hits if h.get("evidence")]
            conf = [float(h["confidence"]) for h in found if h.get("confidence") is not None]
            roles[role] = {
                "n_frames": len(hits),
                "detection_rate": round(len(found) / len(hits), 4) if hits else None,
                "mean_confidence_when_detected": round(float(np.mean(conf)), 4) if conf else None,
            }
            names = sorted({p for rec in recs for p in (rec.get("prompt_scores") or {}).get(role, {})})
            for prompt in names:
                vals = [
                    float(rec["prompt_scores"][role][prompt])
                    for rec in recs
                    if prompt in (rec.get("prompt_scores") or {}).get(role, {})
                ]
                entry: dict[str, Any] = {
                    "role": role,
                    # frames with no box for this prompt at all count as score 0
                    "mean_raw_score": round(float(np.sum(vals)) / len(recs), 4),
                    "fraction_frames_with_any_box": round(len(vals) / len(recs), 4),
                }
                if box_threshold is not None:
                    entry["fraction_frames_above_box_threshold"] = round(
                        sum(v >= box_threshold for v in vals) / len(recs), 4
                    )
                prompts[prompt] = entry
        out.setdefault(kind, {})[camera] = {"n_frames": len(recs), "roles": roles, "prompts": prompts}
    return out


def _tile_labels(frame: int, result: Any) -> list[str]:
    labels = [f"f{frame}"]
    for role, obs in sorted(result.targets.items()):
        scores = (obs.extras or {}).get("prompt_scores") or {}
        if scores:
            best = ", ".join(f"{p.replace('the ', '')[:12]}={s:.2f}" for p, s in sorted(scores.items()))
            labels.append(f"{role[:4]}{'*' if obs.evidence else ''}: {best}")
        else:
            labels.append(f"{role[:4]}{'*' if obs.evidence else ''}: -")
    return labels


def run_detector_check(
    source: Any,
    backend: Any,
    *,
    episodes: Mapping[str, Sequence[int]],
    cameras: Sequence[str],
    out_dir: str | Path,
    n_frames: int = 8,
    windows: Mapping[int, tuple[int, int]] | None = None,
    columns: int = 4,
    tile_width: int = 480,
    full_frames_per_camera: int | None = None,
    scoring_stride: int = 5,
    box_threshold: float | None = None,
) -> dict[str, Any]:
    """Run ``backend`` on sampled frames; write overlay sheets and a summary."""
    import cv2

    from ..viz.overlay import render_mask_overlay

    out = ensure_dir(Path(out_dir))
    records: list[dict[str, Any]] = []
    sheets: list[str] = []
    seconds = 0.0
    n_images = 0
    for kind, eps in episodes.items():
        for ep in eps:
            length = source.episode_length(int(ep))
            frames = sample_frames(length, n_frames, (windows or {}).get(int(ep)) if kind == "object" else None)
            if frames.size == 0:
                continue
            for cam in cameras:
                images = []
                for batch in source.iter_image_batches(int(ep), [cam], batch_size=len(frames), stride=1):
                    keep = np.isin(batch.frame_index, frames)
                    if keep.any():
                        images.append((batch.frame_index[keep], batch.images[cam][keep]))
                    if batch.frame_index[-1] >= frames[-1]:
                        break
                if not images:
                    continue
                frame_index = np.concatenate([f for f, _ in images])
                stack = np.concatenate([i for _, i in images])
                t0 = time.perf_counter()
                results = backend.segment_batch(stack, cam, keep_masks=True)
                seconds += time.perf_counter() - t0
                n_images += len(stack)
                tiles = []
                for frame, image, res in zip(frame_index, stack, results):
                    masks = {r: o.mask for r, o in res.targets.items() if o.mask is not None}
                    tile = render_mask_overlay(image, masks, scale=1, labels=_tile_labels(int(frame), res))
                    if tile.shape[1] != tile_width:
                        h = int(round(tile.shape[0] * tile_width / tile.shape[1]))
                        tile = cv2.resize(tile, (tile_width, h), interpolation=cv2.INTER_AREA)
                    tiles.append(tile)
                    records.append(
                        {
                            "kind": kind,
                            "camera": cam,
                            "episode": int(ep),
                            "frame": int(frame),
                            "targets": {
                                r: {"evidence": bool(o.evidence), "confidence": o.confidence}
                                for r, o in res.targets.items()
                            },
                            "prompt_scores": {
                                r: dict((o.extras or {}).get("prompt_scores") or {})
                                for r, o in res.targets.items()
                            },
                        }
                    )
                h, w = tiles[0].shape[:2]
                rows = int(np.ceil(len(tiles) / columns))
                sheet = np.full((rows * h, columns * w, 3), 30, dtype=np.uint8)
                for i, tile in enumerate(tiles):
                    r, c = divmod(i, columns)
                    sheet[r * h : (r + 1) * h, c * w : (c + 1) * w] = tile[:h, :w]
                name = f"detector__{kind}__ep{int(ep):06d}__{cam.split('.')[-1]}.png"
                if not cv2.imwrite(str(out / name), sheet):
                    raise OSError(f"could not write {out / name}")
                sheets.append(str(out / name))

    per_image = seconds / n_images if n_images else None
    estimate = None
    if per_image is not None and full_frames_per_camera:
        images_total = int(np.ceil(full_frames_per_camera / max(1, scoring_stride))) * len(cameras)
        estimate = {
            "images_per_condition": images_total,
            "stride": scoring_stride,
            "detector_hours_per_condition": round(images_total * per_image / 3600, 2),
            "note": "detector time only, measured on a small batch; decoding and the other scores add to it",
        }
    return {
        "kind": "detector_check",
        "episodes": {k: list(map(int, v)) for k, v in episodes.items()},
        "cameras": list(cameras),
        "frames_per_episode_camera": n_frames,
        "sheets": sheets,
        "throughput": {
            "images": n_images,
            "seconds": round(seconds, 3),
            "seconds_per_image": round(per_image, 4) if per_image is not None else None,
        },
        "full_scoring_estimate": estimate,
        "summary": summarize_detections(records, box_threshold=box_threshold),
        "how_to_read": (
            "'*' after a role on a tile = detected above box_threshold; numbers are raw "
            "per-prompt scores. Clean frames should find the visible pot/door/grippers; "
            "on occluded cam_high frames the pot score should drop while wrist cameras stay unchanged."
        ),
    }
