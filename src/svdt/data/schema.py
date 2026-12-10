"""Dataset schema: what the pipeline is allowed to assume about a dataset.

The schema is always *derived* from the dataset's own ``meta/info.json``
(LeRobot codebase_version v3.0 layout) and never from hard-coded dataset
knowledge. Anything that cannot be derived -- which camera shows the
manipulated object, what an ``action`` row physically means -- is a config
field, surfaced in the manifest so a reader can see what was assumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from ..config import DatasetConfig
from ..ids import sanitize_dataset_id

#: Feature dtypes that carry pixels.
VISUAL_DTYPES = frozenset({"video", "image"})


@dataclass(frozen=True)
class FeatureSpec:
    """One dataset feature, as declared by ``meta/info.json``."""

    key: str
    dtype: str
    shape: tuple[int, ...]
    names: Any = None
    fps: float | None = None

    @property
    def is_visual(self) -> bool:
        return self.dtype in VISUAL_DTYPES

    @property
    def dim(self) -> int:
        """Flat dimension for 1-D numeric features."""
        n = 1
        for s in self.shape:
            n *= int(s)
        return n

    def hwc(self) -> tuple[int, int, int] | None:
        """(height, width, channels) when the declared layout says so."""
        if not self.is_visual or len(self.shape) != 3:
            return None
        names = self.names
        if isinstance(names, (list, tuple)) and len(names) == 3:
            lookup = {str(n).lower(): i for i, n in enumerate(names)}
            if {"height", "width", "channel"} <= set(lookup):
                return (
                    int(self.shape[lookup["height"]]),
                    int(self.shape[lookup["width"]]),
                    int(self.shape[lookup["channel"]]),
                )
        # Fall back to the smallest axis being channels.
        axes = list(int(s) for s in self.shape)
        c = min(range(3), key=lambda i: axes[i])
        rest = [i for i in range(3) if i != c]
        return (axes[rest[0]], axes[rest[1]], axes[c])

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "names": self.names,
            "fps": self.fps,
            "is_visual": self.is_visual,
        }


@dataclass
class DatasetSchema:
    """Everything a downstream stage needs to know about one dataset variant."""

    dataset_id: str
    repo_id: str
    revision: str | None
    codebase_version: str | None
    robot_type: str | None
    fps: float
    total_episodes: int
    total_frames: int
    features: dict[str, FeatureSpec]
    tasks: list[str] = field(default_factory=list)
    episode_lengths: dict[int, int] = field(default_factory=dict)

    state_key: str = "observation.state"
    action_key: str = "action"
    camera_keys: list[str] = field(default_factory=list)

    #: Config-sourced facts, repeated here so manifests are self-contained.
    action_semantics: str = "unknown"
    gripper_action_indices: list[int] = field(default_factory=list)
    license: str | None = None
    homepage: str | None = None
    #: Provenance of this schema: "lerobot" | "hub_metadata" | "synthetic".
    source: str = "hub_metadata"
    warnings: list[str] = field(default_factory=list)

    # -- derived ----------------------------------------------------------- #

    @property
    def state_dim(self) -> int:
        spec = self.features.get(self.state_key)
        return spec.dim if spec is not None else 0

    @property
    def action_dim(self) -> int:
        spec = self.features.get(self.action_key)
        return spec.dim if spec is not None else 0

    @property
    def dt(self) -> float:
        return 1.0 / float(self.fps)

    def camera(self, key: str) -> FeatureSpec:
        spec = self.features.get(key)
        if spec is None:
            raise KeyError(
                f"camera key {key!r} is not a feature of {self.repo_id}. "
                f"Available visual keys: {sorted(self.visual_keys())}"
            )
        if not spec.is_visual:
            raise KeyError(f"feature {key!r} is not visual (dtype={spec.dtype})")
        return spec

    def visual_keys(self) -> list[str]:
        return [k for k, v in self.features.items() if v.is_visual]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "repo_id": self.repo_id,
            "revision": self.revision,
            "codebase_version": self.codebase_version,
            "robot_type": self.robot_type,
            "fps": self.fps,
            "total_episodes": self.total_episodes,
            "total_frames": self.total_frames,
            "state_key": self.state_key,
            "state_dim": self.state_dim,
            "action_key": self.action_key,
            "action_dim": self.action_dim,
            "camera_keys": list(self.camera_keys),
            "tasks": list(self.tasks),
            "action_semantics": self.action_semantics,
            "gripper_action_indices": list(self.gripper_action_indices),
            "license": self.license,
            "homepage": self.homepage,
            "source": self.source,
            "warnings": list(self.warnings),
            "features": {k: v.to_dict() for k, v in sorted(self.features.items())},
            "episode_lengths": {
                str(k): int(v) for k, v in sorted(self.episode_lengths.items())
            },
        }


def parse_features(raw: Mapping[str, Any]) -> dict[str, FeatureSpec]:
    """Parse the ``features`` block of a LeRobot ``meta/info.json``."""
    out: dict[str, FeatureSpec] = {}
    for key, spec in raw.items():
        if not isinstance(spec, Mapping):
            continue
        shape = tuple(int(s) for s in (spec.get("shape") or ()))
        out[key] = FeatureSpec(
            key=key,
            dtype=str(spec.get("dtype", "unknown")),
            shape=shape,
            names=spec.get("names"),
            fps=(float(spec["fps"]) if spec.get("fps") is not None else None),
        )
    return out


def schema_from_info(
    info: Mapping[str, Any],
    cfg: DatasetConfig,
    *,
    revision: str | None = None,
    tasks: list[str] | None = None,
    episode_lengths: Mapping[int, int] | None = None,
    source: str = "hub_metadata",
) -> DatasetSchema:
    """Build a :class:`DatasetSchema` from ``meta/info.json`` plus config.

    Raises when a configured key is absent from the dataset: a mis-typed camera
    key must fail loudly, not silently disable visibility scoring.
    """
    features = parse_features(info.get("features") or {})
    warnings: list[str] = []

    for key, label in ((cfg.state_key, "state_key"), (cfg.action_key, "action_key")):
        if key not in features:
            raise KeyError(
                f"configured {label}={key!r} is not a feature of {cfg.repo_id}; "
                f"available: {sorted(features)}"
            )

    if cfg.cameras:
        camera_keys = [c.key for c in cfg.cameras]
        missing = [k for k in camera_keys if k not in features]
        if missing:
            raise KeyError(
                f"configured camera key(s) {missing} absent from {cfg.repo_id}; "
                f"visual features are {sorted(k for k, v in features.items() if v.is_visual)}"
            )
        non_visual = [k for k in camera_keys if not features[k].is_visual]
        if non_visual:
            raise KeyError(f"configured camera key(s) {non_visual} are not visual features")
    else:
        camera_keys = sorted(k for k, v in features.items() if v.is_visual)
        warnings.append(
            "dataset.cameras was empty; every visual feature is used. Set "
            "dataset.cameras explicitly to control which camera scores visibility."
        )

    fps = cfg.fps if cfg.fps is not None else info.get("fps")
    if fps is None:
        raise ValueError(f"fps unavailable for {cfg.repo_id}; set dataset.fps explicitly")

    action_dim = features[cfg.action_key].dim
    bad = [i for i in cfg.gripper_action_indices if not 0 <= i < action_dim]
    if bad:
        raise ValueError(
            f"gripper_action_indices {bad} out of range for action_dim={action_dim}"
        )
    if cfg.action_semantics == "unknown":
        warnings.append(
            "dataset.action_semantics is 'unknown'; the action/state consistency "
            "component will be reported as unavailable."
        )

    return DatasetSchema(
        dataset_id=sanitize_dataset_id(cfg.name or cfg.repo_id),
        repo_id=cfg.repo_id,
        revision=revision if revision is not None else cfg.revision,
        codebase_version=info.get("codebase_version"),
        robot_type=info.get("robot_type"),
        fps=float(fps),
        total_episodes=int(info.get("total_episodes") or 0),
        total_frames=int(info.get("total_frames") or 0),
        features=features,
        tasks=list(tasks or ([cfg.task_prompt] if cfg.task_prompt else [])),
        episode_lengths={int(k): int(v) for k, v in (episode_lengths or {}).items()},
        state_key=cfg.state_key,
        action_key=cfg.action_key,
        camera_keys=camera_keys,
        action_semantics=cfg.action_semantics,
        gripper_action_indices=list(cfg.gripper_action_indices),
        license=cfg.license,
        homepage=cfg.homepage,
        source=source,
        warnings=warnings,
    )


def state_action_index_map(
    schema: DatasetSchema, cfg: DatasetConfig
) -> tuple[list[int], list[int]]:
    """Index pairs (state_idx, action_idx) that are physically comparable.

    Used by the action/state consistency component. When the user supplies
    ``state_to_action_indices`` it is honoured verbatim; otherwise we fall back
    to an identity mapping over the common prefix and record it in the manifest
    so the assumption is visible.
    """
    s_dim, a_dim = schema.state_dim, schema.action_dim
    if cfg.state_to_action_indices is not None:
        s_idx = [int(i) for i in cfg.state_to_action_indices]
        if any(not 0 <= i < s_dim for i in s_idx):
            raise ValueError(
                f"state_to_action_indices out of range for state_dim={s_dim}: {s_idx}"
            )
        if len(s_idx) != a_dim:
            raise ValueError(
                f"state_to_action_indices has length {len(s_idx)} but action_dim={a_dim}"
            )
        return s_idx, list(range(a_dim))
    n = min(s_dim, a_dim)
    return list(range(n)), list(range(n))
