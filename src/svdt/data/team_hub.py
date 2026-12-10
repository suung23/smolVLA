"""The team's v1 Hub datasets (``robotvision-vla/aloha-cabinet-v1-*``).

These were built outside svdt from ``lerobot/aloha_mobile_cabinet`` (revision
``7a752b39``), so svdt's own ``svdt corrupt`` manifest does not exist for them.
Each repo instead ships two files this module turns into one:

``source_episode_map.json``
    ``{derived_episode: {source_episode_id, source_start_frame, visual, action}}``
    with ``visual`` in {None, "steam", "object"} and ``action`` in
    {None, "noise", "outlier", "shift"}.
``build_settings.json``
    The recipe (seed, noise/outlier/shift parameters) and, per corrupted
    *source* episode, the visual anchor: ``start_frame``/``length`` of the
    occluder window, in source-frame coordinates.

Frame-level ground truth, as reconstructed here:

* ``steam``: every frame. The steam is ``sustained`` ambient steam over the
  whole episode (``frames_with_ambient_steam`` = 12 x 1495 = 17,940), with a
  denser 150-frame boost around the grasp.
* ``object``: the anchor window ``[start_frame, start_frame + length)``
  shifted by ``source_start_frame`` into dataset frame numbers.
* ``noise`` / ``outlier``: the frames whose action differs from the clean
  copy of the same source episode in ``train_clean``. The recipe does not
  store which frames were hit; the comparison recovers them exactly.
* ``shift``: every frame (``action[t] = source action[t - 5]``).

Visual corruptions are composited into ``observation.images.cam_high`` only;
the wrist cameras are untouched.

The manifest is evaluation ground truth only. Nothing in scoring or weighting
reads it; ``svdt eval`` uses it for AUROC, and the oracle baseline for its
upper bound.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..ids import make_keys

#: The six published conditions. Train repos hold 65 episodes (97,175 frames
#: after trimming 5 frames per episode); validation/test hold 10 clean ones.
TEAM_OWNER = "robotvision-vla"
TEAM_REVISION = "v3.0"
TEAM_CONDITIONS = (
    "train_clean",
    "train_visual",
    "train_action",
    "train_both",
    "validation",
    "test",
)
#: Camera the v1 visual corruptions touch.
TEAM_VISUAL_CAMERA = "observation.images.cam_high"

#: spec names in the svdt manifest, per (axis, kind) of the source map.
SPEC_NAMES = {
    ("visual", "steam"): "v1_steam",
    ("visual", "object"): "v1_object_occlusion",
    ("action", "noise"): "v1_action_noise",
    ("action", "outlier"): "v1_action_outlier",
    ("action", "shift"): "v1_action_shift",
}


def team_repo_id(condition: str) -> str:
    if condition not in TEAM_CONDITIONS:
        raise ValueError(f"unknown v1 condition {condition!r}; expected one of {TEAM_CONDITIONS}")
    return f"{TEAM_OWNER}/aloha-cabinet-v1-{condition}"


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _episode_actions(root: Path) -> dict[int, np.ndarray]:
    """``{episode_index: (T, D) action}`` from a local LeRobot v3 repo."""
    import pyarrow.parquet as pq

    frames = []
    for f in sorted((Path(root) / "data").rglob("*.parquet")):
        frames.append(pq.read_table(f, columns=["episode_index", "frame_index", "action"]))
    if not frames:
        raise FileNotFoundError(f"no data/*.parquet under {root}")
    import pyarrow as pa

    table = pa.concat_tables(frames)
    ep = np.asarray(table.column("episode_index").to_numpy(), dtype=np.int64)
    fr = np.asarray(table.column("frame_index").to_numpy(), dtype=np.int64)
    act = np.stack(table.column("action").to_numpy(zero_copy_only=False)).astype(np.float64)
    out: dict[int, np.ndarray] = {}
    for e in np.unique(ep):
        rows = np.nonzero(ep == e)[0]
        out[int(e)] = act[rows[np.argsort(fr[rows])]]
    return out


def build_team_manifest(
    variant_root: str | Path,
    *,
    dataset_id: str,
    clean_root: str | Path | None = None,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """svdt-format corruption manifest for one v1 condition repo.

    ``clean_root`` (the local ``train_clean`` repo) is needed only when the
    condition has action noise/outliers, to recover their frames.
    """
    root = Path(variant_root)
    episode_map: Mapping[str, Mapping[str, Any]] = _read_json(root / "source_episode_map.json")
    settings_path = root / "build_settings.json"
    settings = _read_json(settings_path) if settings_path.exists() else {}
    anchors: Mapping[str, Any] = settings.get("visual_anchors", {}) or {}

    needs_actions = any(v.get("action") in {"noise", "outlier"} for v in episode_map.values())
    variant_actions: dict[int, np.ndarray] = {}
    clean_actions: dict[int, np.ndarray] = {}
    clean_by_source: dict[int, int] = {}
    if needs_actions:
        if clean_root is None:
            raise ValueError(
                f"{root.name} has action noise/outliers; pass clean_root (the local "
                "train_clean repo) to recover which frames they hit"
            )
        variant_actions = _episode_actions(root)
        clean_actions = _episode_actions(Path(clean_root))
        clean_map = _read_json(Path(clean_root) / "source_episode_map.json")
        clean_by_source = {
            int(v["source_episode_id"]): int(k) for k, v in clean_map.items()
        }

    # lengths from meta/episodes
    import pyarrow.parquet as pq

    lengths: dict[int, int] = {}
    for f in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        t = pq.read_table(f, columns=["episode_index", "length"]).to_pydict()
        lengths.update({int(e): int(n) for e, n in zip(t["episode_index"], t["length"])})

    per_spec: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []

    def add(spec: str, ep: int, frames: np.ndarray, detail: dict[str, Any]) -> None:
        entry = per_spec.setdefault(
            spec,
            {"episodes": {}, "affected_frames": {}, "keys": [], "details": {}},
        )
        entry["episodes"][ep] = detail.get("source_episode_id")
        entry["affected_frames"][ep] = [int(x) for x in frames]
        entry["keys"].append(make_keys(dataset_id, np.full(frames.size, ep), frames))
        entry["details"][str(ep)] = detail

    for derived, info in sorted(episode_map.items(), key=lambda kv: int(kv[0])):
        ep = int(derived)
        n = lengths.get(ep)
        if n is None:
            warnings.append(f"episode {ep} is in source_episode_map but not in meta/episodes")
            continue
        src = int(info["source_episode_id"])
        offset = int(info.get("source_start_frame", 0))
        base = {"source_episode_id": src, "source_start_frame": offset}

        visual = info.get("visual")
        if visual == "steam":
            anchor = anchors.get(str(src), {})
            detail = dict(base, camera=TEAM_VISUAL_CAMERA, profile=anchor.get("steam_profile"))
            if anchor.get("start_frame") is not None:
                s0 = int(anchor["start_frame"]) - offset
                detail["boost_window"] = [max(0, s0), min(n, s0 + int(anchor.get("length", 0)))]
            add(SPEC_NAMES[("visual", "steam")], ep, np.arange(n), detail)
        elif visual == "object":
            anchor = anchors.get(str(src))
            if not anchor or anchor.get("start_frame") is None:
                warnings.append(f"episode {ep} (source {src}): object occlusion without an anchor window")
                continue
            s0 = int(anchor["start_frame"]) - offset
            s1 = s0 + int(anchor.get("length", settings.get("settings", {}).get("visual_frames", 150)))
            frames = np.arange(max(0, s0), min(n, s1))
            add(
                SPEC_NAMES[("visual", "object")],
                ep,
                frames,
                dict(base, camera=TEAM_VISUAL_CAMERA, window=[int(frames[0]), int(frames[-1]) + 1] if frames.size else None),
            )
        elif visual is not None:
            warnings.append(f"episode {ep}: unknown visual corruption {visual!r}")

        action = info.get("action")
        if action == "shift":
            add(SPEC_NAMES[("action", "shift")], ep, np.arange(n), dict(base, frames=settings.get("settings", {}).get("shift_frames")))
        elif action in {"noise", "outlier"}:
            clean_ep = clean_by_source.get(src)
            if clean_ep is None or clean_ep not in clean_actions:
                warnings.append(f"episode {ep}: source {src} is not in train_clean; frames unknown")
                continue
            a = variant_actions[ep]
            b = clean_actions[clean_ep]
            if a.shape != b.shape:
                warnings.append(f"episode {ep}: action shape {a.shape} != clean {b.shape}")
                continue
            hit = np.nonzero(np.any(np.abs(a - b) > atol, axis=1))[0]
            add(
                SPEC_NAMES[("action", action)],
                ep,
                hit,
                dict(base, clean_episode=clean_ep, n_frames_changed=int(hit.size)),
            )
        elif action is not None:
            warnings.append(f"episode {ep}: unknown action corruption {action!r}")

    variants = []
    for spec, entry in per_spec.items():
        keys = np.concatenate(entry["keys"]) if entry["keys"] else np.array([], dtype=object)
        variants.append(
            {
                "dataset_id": dataset_id,
                "parent_dataset_id": "lerobot__aloha_mobile_cabinet",
                "spec_name": spec,
                "axis": "visual" if spec in {"v1_steam", "v1_object_occlusion"} else "action",
                "episode_parents": {str(k): v for k, v in entry["episodes"].items()},
                "affected_frames": {str(k): v for k, v in entry["affected_frames"].items()},
                "affected_transitions": [str(k) for k in keys],
                "details": entry["details"],
            }
        )
    return {
        "kind": "corruption_manifest",
        "source": "team_v1_hub",
        "repo": root.name,
        "dataset_id": dataset_id,
        "recipe": settings.get("settings"),
        "seed": settings.get("seed"),
        "visual_camera": TEAM_VISUAL_CAMERA,
        "note": (
            "Reconstructed from source_episode_map.json + build_settings.json; "
            "noise/outlier frames recovered by comparison with train_clean. "
            "Evaluation ground truth only."
        ),
        "warnings": warnings,
        "variants": variants,
    }
