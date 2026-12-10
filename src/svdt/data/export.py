"""Materialise a corruption *mixture* as a real LeRobot dataset.

``svdt corrupt`` keeps variants virtual (a :class:`CorruptedFrameSource` over
the clean data), which is all scoring needs. Training through LeRobot reads a
dataset repo, so a training condition has to exist on disk. This module writes
one, following the recipe the team used for the v1 cabinet repos:

* the output has exactly as many episodes as the clean pool;
* each corruption group replaces a *disjoint* block of episodes with its
  corrupted copy (v1 ``train_visual``: 41 clean + 12 steam + 12 occluded);
* every other episode is copied unchanged.

Used for the closed-loop benchmark: ``lerobot/aloha_sim_*`` episodes corrupted
like v1, trained on, then rolled out in gym-aloha (``svdt rollout``).

Alongside the dataset it writes ``source_episode_map.json`` (v1-compatible)
and ``corruption_manifest.json`` (svdt format, evaluation ground truth), keyed
by the *output* episode numbers.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..config import CorruptionSpec
from ..ids import make_keys, sanitize_dataset_id
from .backends import FrameSource
from .corrupt import CorruptedFrameSource, IMAGE_OPS, stable_seed, validate_ops

#: Columns LeRobot fills in itself; a frame dict must not carry them.
LEROBOT_DEFAULT_FEATURES = frozenset(
    {"timestamp", "frame_index", "episode_index", "index", "task_index"}
)


@dataclass
class MixtureGroup:
    """``episodes`` episodes get the corruption ``spec``."""

    spec: CorruptionSpec
    episodes: int


def parse_groups(text: str, specs: Sequence[CorruptionSpec]) -> list[MixtureGroup]:
    """``"name=9,name2=9"`` -> groups, against the config's corruption specs."""
    by_name = {s.name: s for s in specs}
    groups: list[MixtureGroup] = []
    for part in [p.strip() for p in text.split(",") if p.strip()]:
        name, _, count = part.partition("=")
        if name not in by_name:
            raise ValueError(f"unknown corruption spec {name!r}; config has {sorted(by_name)}")
        if not count.isdigit() or int(count) < 1:
            raise ValueError(f"group {part!r}: expected <spec>=<positive episode count>")
        groups.append(MixtureGroup(spec=by_name[name], episodes=int(count)))
    if not groups:
        raise ValueError("no corruption groups given")
    return groups


def assign_episodes(
    pool: Sequence[int], groups: Sequence[MixtureGroup], *, seed: int
) -> dict[str, list[int]]:
    """Disjoint, deterministic episode blocks per group."""
    eps = sorted(int(e) for e in pool)
    need = sum(g.episodes for g in groups)
    if need > len(eps):
        raise ValueError(f"groups need {need} episodes but the pool has {len(eps)}")
    order = np.random.default_rng(stable_seed(seed, "mixture", tuple(eps))).permutation(eps)
    out: dict[str, list[int]] = {}
    pos = 0
    for g in groups:
        out[g.spec.name] = sorted(int(e) for e in order[pos : pos + g.episodes])
        pos += g.episodes
    return out


def _source_columns(root: Path, episode_index: int, names: Sequence[str]) -> dict[str, np.ndarray]:
    """Non-video columns of one episode, ordered by frame_index."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    tables = []
    for f in sorted((root / "data").rglob("*.parquet")):
        t = pq.read_table(f, columns=["episode_index", "frame_index", *names])
        t = t.filter(pc.equal(t["episode_index"], episode_index))
        if t.num_rows:
            tables.append(t)
    if not tables:
        raise KeyError(f"episode {episode_index} not found under {root}/data")
    t = pa.concat_tables(tables)
    order = np.argsort(np.asarray(t["frame_index"].to_numpy()))
    out: dict[str, np.ndarray] = {"frame_index": np.asarray(t["frame_index"].to_numpy())[order]}
    for name in names:
        col = t[name].to_numpy(zero_copy_only=False)
        arr = np.stack(col) if col.dtype == object else np.asarray(col)
        out[name] = arr[order]
    return out


def _as_feature(value: Any, feature: Mapping[str, Any]) -> np.ndarray:
    dtype = feature.get("dtype", "float32")
    shape = tuple(feature.get("shape") or ())
    arr = np.asarray(value, dtype=np.bool_ if dtype == "bool" else dtype)
    return arr.reshape(shape) if shape else arr


def export_mixture(
    base: FrameSource,
    *,
    source_root: str | Path,
    groups: Sequence[MixtureGroup],
    out_root: str | Path,
    repo_id: str,
    camera_keys: Sequence[str],
    action_key: str = "action",
    state_key: str = "observation.state",
    task: str | None = None,
    seed: int = 0,
    pool: Sequence[int] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write the mixture as a LeRobot v3 dataset at ``out_root``.

    Needs lerobot (writer) on top of the torch-free readers. ``pool`` limits
    the dataset to those source episodes (e.g. the train split); default all.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    source_root = Path(source_root)
    out_root = Path(out_root)
    if out_root.exists():
        if not overwrite:
            raise FileExistsError(f"{out_root} exists; pass overwrite=True to replace it")
        shutil.rmtree(out_root)

    info = json.loads((source_root / "meta" / "info.json").read_text(encoding="utf-8"))
    features = {k: v for k, v in info["features"].items() if k not in LEROBOT_DEFAULT_FEATURES}
    video_keys = [k for k, v in features.items() if v.get("dtype") in {"video", "image"}]
    missing_cams = sorted(set(camera_keys) - set(video_keys))
    if missing_cams:
        raise KeyError(f"camera(s) {missing_cams} are not image/video features of {source_root}")
    if set(video_keys) - set(camera_keys):
        raise ValueError(
            f"every camera feature must be exported; dataset has {video_keys}, "
            f"camera_keys gives {list(camera_keys)}"
        )
    lowdim_names = [k for k in features if k not in video_keys]

    episodes = sorted(int(e) for e in (pool if pool is not None else base.episode_indices()))
    assignment = assign_episodes(episodes, groups, seed=seed)
    variant_of: dict[int, CorruptedFrameSource] = {}
    spec_of: dict[int, str] = {}
    for g in groups:
        variant = CorruptedFrameSource(base, g.spec, force_episodes=assignment[g.spec.name])
        for ep in assignment[g.spec.name]:
            variant_of[ep] = variant
            spec_of[ep] = g.spec.name

    task_text = task or (base.schema.tasks[0] if base.schema.tasks else "")
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=int(round(float(info["fps"]))),
        features=features,
        root=out_root,
        robot_type=info.get("robot_type"),
        use_videos=any(features[k].get("dtype") == "video" for k in video_keys),
    )
    dataset_id = sanitize_dataset_id(repo_id)
    episode_map: dict[str, dict[str, Any]] = {}
    labels: dict[str, dict[str, list[int]]] = {}

    for out_ep, src_ep in enumerate(episodes):
        src = variant_of.get(src_ep, base)
        cols = _source_columns(source_root, src_ep, lowdim_names)
        lowdim = src.read_lowdim(src_ep)
        n = len(cols["frame_index"])
        if lowdim.action.shape[0] != n:
            raise ValueError(f"episode {src_ep}: {lowdim.action.shape[0]} actions vs {n} rows")
        cols[action_key] = np.asarray(lowdim.action, dtype=np.float32)
        frame_pos = {int(f): i for i, f in enumerate(cols["frame_index"])}

        images: dict[int, dict[str, np.ndarray]] = {}
        for batch in src.iter_image_batches(src_ep, list(camera_keys), batch_size=64):
            for j, f in enumerate(batch.frame_index):
                images.setdefault(int(f), {}).update(
                    {cam: batch.images[cam][j] for cam in camera_keys}
                )
        for f in sorted(frame_pos):
            i = frame_pos[f]
            frame = {name: _as_feature(cols[name][i], features[name]) for name in lowdim_names}
            for cam in camera_keys:
                frame[cam] = images[f][cam]
            frame["task"] = task_text
            dataset.add_frame(frame)
        dataset.save_episode()

        spec = spec_of.get(src_ep)
        entry = {"source_episode_id": src_ep, "source_start_frame": int(cols["frame_index"][0]), "corruption": spec}
        if spec is not None:
            variant = variant_of[src_ep]
            mask = variant._label_mask(src_ep)  # evaluation ground truth
            entry["axis"] = (
                "visual" if all(o["type"] in IMAGE_OPS for o in variant.ops)
                else "action" if not any(o["type"] in IMAGE_OPS for o in variant.ops)
                else "both"
            )
            labels.setdefault(spec, {})[str(out_ep)] = [int(x) for x in np.nonzero(mask)[0]]
        episode_map[str(out_ep)] = entry

    dataset.finalize()

    variants = []
    for g in groups:
        per_ep = labels.get(g.spec.name, {})
        keys = [
            str(k)
            for ep, frames in per_ep.items()
            for k in make_keys(dataset_id, np.full(len(frames), int(ep)), np.asarray(frames, dtype=np.int64))
        ]
        variants.append(
            {
                "dataset_id": dataset_id,
                "parent_dataset_id": base.dataset_id,
                "spec_name": g.spec.name,
                "ops": validate_ops(g.spec.ops),
                "episode_parents": {ep: episode_map[ep]["source_episode_id"] for ep in per_ep},
                "affected_frames": per_ep,
                "affected_transitions": keys,
            }
        )
    manifest = {
        "kind": "corruption_manifest",
        "source": "svdt_export_mixture",
        "dataset_id": dataset_id,
        "repo_id": repo_id,
        "parent_root": str(source_root),
        "seed": seed,
        "groups": {g.spec.name: g.episodes for g in groups},
        "variants": variants,
    }
    (out_root / "source_episode_map.json").write_text(json.dumps(episode_map, indent=2), encoding="utf-8")
    (out_root / "corruption_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return {
        "output": str(out_root),
        "repo_id": repo_id,
        "episodes": len(episodes),
        "corrupted_episodes": {g.spec.name: len(assignment[g.spec.name]) for g in groups},
        "manifest": str(out_root / "corruption_manifest.json"),
    }
