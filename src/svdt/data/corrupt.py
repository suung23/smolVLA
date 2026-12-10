"""Controlled corruption of demonstration data.

Corrupted episodes are *virtual variants*, not rewritten datasets: a
:class:`CorruptedFrameSource` wraps a clean source and applies the operations on
read. That keeps the original bytes untouched, makes a variant cost nothing on
disk, and makes the corruption trivially reproducible from
``(ops, strength, seed)``.

Identity
--------
A variant gets its own ``dataset_id`` (``dataset__blur_s2``) and keeps the parent
episode index. Since a transition is addressed by
``(dataset_id, episode_index, frame_index)``, the original and its copy are
distinct identities whose shared parent is still recoverable -- which is what
lets :mod:`svdt.data.splits` prove no leakage.

Label discipline
----------------
The manifest records exactly which transitions were touched. Those labels are
**evaluation ground truth only**: no scorer receives them as input. The
:class:`CorruptedFrameSource` exposes them through a separate
:meth:`CorruptedFrameSource.corruption_labels` method rather than through the
frame payload, so a scorer cannot read them even by accident.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from ..config import CorruptionSpec
from ..ids import TransitionID, make_keys, sanitize_dataset_id
from .backends import FrameBatch, FrameSource, LowDimEpisode
from .schema import DatasetSchema

#: Operations that modify recorded actions.
ACTION_OPS = frozenset({"action_noise", "action_outlier", "temporal_shift"})
#: Operations that modify pixels.
IMAGE_OPS = frozenset({"occlusion", "blur", "exposure", "haze"})
ALL_OPS = ACTION_OPS | IMAGE_OPS


class CorruptionError(ValueError):
    """An unusable corruption specification."""


# --------------------------------------------------------------------------- #
# op validation
# --------------------------------------------------------------------------- #

#: Required/optional parameters per op, with defaults. Unknown keys are refused.
OP_PARAMS: dict[str, dict[str, Any]] = {
    # sigma is in units of the dataset's own robust action scale, so one spec
    # means the same thing across image coordinates and joint radians.
    "action_noise": {"sigma": 1.0},
    "action_outlier": {"magnitude": 6.0, "fraction": 0.05},
    # Positive shift = actions arrive later than the observations they belong to.
    "temporal_shift": {"frames": 2},
    "occlusion": {"size_fraction": 0.35, "mode": "patch", "target": "object"},
    "blur": {"sigma": 2.0},
    "exposure": {"gain": 1.0, "gamma": 1.0, "offset": 0.0},
    # Steam/smoke stand-in: a smooth, slowly drifting white veil. ``density`` is
    # the peak blend weight toward white, ``scale`` the blob size as a fraction
    # of the image width.
    "haze": {"density": 0.6, "scale": 0.25},
}

#: Optional parameters: accepted, but never filled in when absent, so op dicts
#: (and therefore the fingerprints of existing manifests and sidecars) are
#: unchanged for specs that do not use them.
#:
#: * ``basis`` (action_noise, action_outlier): ``delta`` (default) measures
#:   sigma/magnitude in robust action-delta units; ``range`` in units of the
#:   per-joint value range P95 - P5, as the team's v1 Hub datasets did
#:   (noise sigma 0.02, outlier magnitude 0.15).
#: * ``joints_per_frame`` (action_outlier): each spiked frame changes only
#:   1..N randomly chosen joints (v1: 2). Absent = every joint.
#: * ``cameras`` (every image op): camera keys the op applies to. Absent =
#:   every camera. v1 corrupts cam_high only.
OPTIONAL_OP_PARAMS: dict[str, frozenset[str]] = {
    "action_noise": frozenset({"basis"}),
    "action_outlier": frozenset({"basis", "joints_per_frame"}),
    "temporal_shift": frozenset(),
    "occlusion": frozenset({"cameras"}),
    "blur": frozenset({"cameras"}),
    "exposure": frozenset({"cameras"}),
    "haze": frozenset({"cameras"}),
}


def validate_ops(ops: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalise an op list, filling defaults and rejecting unknown keys."""
    if not ops:
        raise CorruptionError("a corruption spec needs at least one op")
    out: list[dict[str, Any]] = []
    for i, op in enumerate(ops):
        if "type" not in op:
            raise CorruptionError(f"op {i} has no 'type'")
        kind = str(op["type"])
        if kind not in ALL_OPS:
            raise CorruptionError(
                f"unknown corruption type {kind!r}; expected one of {sorted(ALL_OPS)}"
            )
        defaults = OP_PARAMS[kind]
        optional = OPTIONAL_OP_PARAMS.get(kind, frozenset())
        extra = sorted(set(op) - {"type"} - set(defaults) - optional)
        if extra:
            raise CorruptionError(
                f"op {kind!r} got unsupported parameter(s) {extra}; "
                f"accepted: {sorted(set(defaults) | optional)}"
            )
        merged = {"type": kind, **defaults, **{k: v for k, v in op.items() if k != "type"}}
        if kind == "action_outlier" and not 0 < float(merged["fraction"]) <= 1:
            raise CorruptionError("action_outlier.fraction must lie in (0, 1]")
        if kind == "occlusion":
            if not 0 < float(merged["size_fraction"]) <= 1:
                raise CorruptionError("occlusion.size_fraction must lie in (0, 1]")
            if merged["mode"] not in {"patch", "center", "target"}:
                raise CorruptionError(
                    f"occlusion.mode must be patch|center|target, got {merged['mode']!r}"
                )
        if "basis" in merged and merged["basis"] not in {"delta", "range"}:
            raise CorruptionError(f"{kind}.basis must be delta|range, got {merged['basis']!r}")
        if merged.get("joints_per_frame") is not None:
            if int(merged["joints_per_frame"]) < 1:
                raise CorruptionError("action_outlier.joints_per_frame must be >= 1 or null")
        if merged.get("cameras") is not None:
            if isinstance(merged["cameras"], str) or not all(
                isinstance(c, str) for c in merged["cameras"]
            ):
                raise CorruptionError(f"{kind}.cameras must be a list of camera keys or null")
            merged["cameras"] = list(merged["cameras"])
        if kind == "haze":
            if not 0 < float(merged["density"]) <= 1:
                raise CorruptionError("haze.density must lie in (0, 1]")
            if not 0 < float(merged["scale"]) <= 1:
                raise CorruptionError("haze.scale must lie in (0, 1]")
        if kind == "blur" and float(merged["sigma"]) <= 0:
            raise CorruptionError("blur.sigma must be positive")
        if kind == "exposure" and float(merged["gamma"]) <= 0:
            raise CorruptionError("exposure.gamma must be positive")
        out.append(merged)
    return out


def variant_dataset_id(base_dataset_id: str, spec: CorruptionSpec) -> str:
    """Deterministic variant id: ``<base>__<name>_seed<seed>``."""
    return sanitize_dataset_id(f"{base_dataset_id}__{spec.name}_seed{spec.seed}")


# --------------------------------------------------------------------------- #
# episode / frame selection
# --------------------------------------------------------------------------- #


def stable_seed(*parts: Any) -> int:
    """Process-independent 32-bit seed from arbitrary parts.

    ``hash()`` on strings is salted per interpreter run (PYTHONHASHSEED), so
    using it here would make episode selection differ between invocations --
    breaking both reproducibility and the fingerprint-based idempotency of
    ``svdt score``. A digest of the repr is stable forever.
    """
    blob = "|".join(repr(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(blob).digest()[:4], "big")


def select_episodes(
    episodes: Sequence[int], spec: CorruptionSpec, *, salt: str = ""
) -> list[int]:
    """Deterministically choose which episodes get a corrupted copy."""
    eps = sorted({int(e) for e in episodes})
    if not 0 <= spec.episode_fraction <= 1:
        raise CorruptionError("episode_fraction must lie in [0, 1]")
    k = int(round(spec.episode_fraction * len(eps)))
    if spec.episode_fraction > 0:
        k = max(1, k)
    if k == 0:
        return []
    rng = np.random.default_rng(stable_seed(spec.seed, spec.name, salt))
    return sorted(int(e) for e in rng.choice(eps, size=min(k, len(eps)), replace=False))


def select_frames(
    num_frames: int, spec: CorruptionSpec, episode_index: int
) -> np.ndarray:
    """Which frames of a selected episode are affected.

    A contiguous run rather than scattered frames: real occlusions and sensor
    faults persist for a while, and a contiguous window is also what makes a
    temporal shift meaningful.
    """
    if not 0 <= spec.frame_fraction <= 1:
        raise CorruptionError("frame_fraction must lie in [0, 1]")
    if spec.frame_fraction >= 1.0:
        return np.arange(num_frames, dtype=np.int64)
    length = int(round(spec.frame_fraction * num_frames))
    if length <= 0:
        return np.zeros(0, dtype=np.int64)
    rng = np.random.default_rng((spec.seed + 1) * 7919 + episode_index)
    start = int(rng.integers(0, max(1, num_frames - length + 1)))
    return np.arange(start, min(start + length, num_frames), dtype=np.int64)


# --------------------------------------------------------------------------- #
# action-space corruption
# --------------------------------------------------------------------------- #


def robust_action_scale(action: np.ndarray) -> np.ndarray:
    """Per-dimension robust scale of the action deltas.

    Using the *delta* scale rather than the value scale keeps a "sigma=1"
    corruption comparable to one typical step of motion, whatever the units.
    """
    a = np.asarray(action, dtype=np.float64)
    if a.shape[0] < 2:
        return np.ones(a.shape[1])
    d = np.abs(np.diff(a, axis=0))
    med = np.median(d, axis=0)
    mad = np.median(np.abs(d - med), axis=0)
    scale = 1.4826 * mad
    fallback = np.maximum(np.std(a, axis=0), 1e-6)
    return np.where(scale > 1e-9, scale, fallback)


def action_range_scale(action: np.ndarray) -> np.ndarray:
    """Per-dimension value range ``P95 - P5``: the v1 Hub datasets' unit.

    Measured on the episode being corrupted. v1 measured it once on the whole
    clean training set; per-episode ranges are narrower for joints that barely
    move in one episode, so a v1-equivalent spec is slightly milder here.
    """
    a = np.asarray(action, dtype=np.float64)
    rng = np.percentile(a, 95, axis=0) - np.percentile(a, 5, axis=0)
    fallback = np.maximum(np.std(a, axis=0), 1e-6)
    return np.where(rng > 1e-9, rng, fallback)


def _op_scale(op: Mapping[str, Any], action: np.ndarray, delta_scale: np.ndarray) -> np.ndarray:
    return action_range_scale(action) if op.get("basis") == "range" else delta_scale


def apply_action_ops(
    episode: LowDimEpisode,
    ops: Sequence[Mapping[str, Any]],
    frames: np.ndarray,
    *,
    seed: int,
) -> tuple[LowDimEpisode, np.ndarray, dict[str, Any]]:
    """Apply action-space ops; returns the new episode and affected frame mask."""
    out = copy.deepcopy(episode)
    action = np.asarray(out.action, dtype=np.float64).copy()
    n, dim = action.shape
    selected = np.zeros(n, dtype=bool)
    if frames.size:
        selected[frames] = True
    # ``selected`` is the window the spec chose; ``modified`` accumulates the
    # frames an op actually changed. They differ for action_outlier, which
    # spikes only a fraction of the window -- and the label must follow what
    # changed, not what was merely eligible.
    modified = np.zeros(n, dtype=bool)
    scale = robust_action_scale(episode.action)
    detail: dict[str, Any] = {}
    rng = np.random.default_rng(seed)

    for op in ops:
        kind = op["type"]
        if kind == "action_noise":
            sigma = float(op["sigma"])
            op_scale = _op_scale(op, episode.action, scale)
            noise = rng.normal(0.0, 1.0, size=(int(selected.sum()), dim)) * (
                sigma * op_scale[None, :]
            )
            action[selected] += noise
            modified |= selected
            detail["action_noise"] = {
                "sigma_in_robust_units": sigma,
                "basis": op.get("basis", "delta"),
                "robust_scale": op_scale.tolist(),
                "frames": int(selected.sum()),
            }
        elif kind == "action_outlier":
            magnitude = float(op["magnitude"])
            fraction = float(op["fraction"])
            candidates = np.nonzero(selected)[0]
            if candidates.size:
                k = max(1, int(round(fraction * candidates.size)))
                hit = rng.choice(candidates, size=min(k, candidates.size), replace=False)
                op_scale = _op_scale(op, episode.action, scale)
                signs = rng.choice([-1.0, 1.0], size=(hit.size, dim))
                per_frame = op.get("joints_per_frame")
                if per_frame is not None:
                    # v1: each spiked frame changes only 1..joints_per_frame joints.
                    joint_mask = np.zeros((hit.size, dim), dtype=bool)
                    for row in range(hit.size):
                        k_j = int(rng.integers(1, min(int(per_frame), dim) + 1))
                        joint_mask[row, rng.choice(dim, size=k_j, replace=False)] = True
                    signs = np.where(joint_mask, signs, 0.0)
                action[hit] += signs * magnitude * op_scale[None, :]
                modified[hit] = True
                detail["action_outlier"] = {
                    "magnitude_in_robust_units": magnitude,
                    "basis": op.get("basis", "delta"),
                    "joints_per_frame": op.get("joints_per_frame"),
                    "n_spiked": int(hit.size),
                    "frames": sorted(int(i) for i in hit),
                }
        elif kind == "temporal_shift":
            shift = int(op["frames"])
            if shift == 0:
                detail["temporal_shift"] = {"frames": 0, "note": "no-op"}
                continue
            # Shift the whole action stream against the observations. Edge
            # frames are filled by edge replication, not wrap-around: a
            # wrap would splice the episode's end onto its beginning and
            # create a discontinuity that is an artefact, not a shift.
            shifted = np.empty_like(action)
            if shift > 0:
                shifted[shift:] = action[: n - shift]
                shifted[:shift] = action[0]
            else:
                k = -shift
                shifted[: n - k] = action[k:]
                shifted[n - k :] = action[-1]
            action = shifted
            modified[:] = True
            detail["temporal_shift"] = {
                "frames": shift,
                "edge_fill": "replicate",
                "note": "every transition of the episode is affected",
            }
        elif kind in IMAGE_OPS:
            continue
        else:  # pragma: no cover - validate_ops already rejected it
            raise CorruptionError(f"unhandled action op {kind!r}")

    out.action = action.astype(np.float32)
    return out, modified, detail


# --------------------------------------------------------------------------- #
# image-space corruption
# --------------------------------------------------------------------------- #


def apply_image_ops(
    images: np.ndarray,
    ops: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    frame_index: np.ndarray,
    affected: np.ndarray,
    camera_key: str | None = None,
) -> np.ndarray:
    """Apply pixel-space ops to the affected frames of a batch.

    An op with a ``cameras`` list touches only those cameras; ``camera_key`` is
    the camera this batch came from (``None`` means "apply every op").
    """
    import cv2

    out = np.asarray(images).copy()
    if not affected.any():
        return out
    height, width = out.shape[1], out.shape[2]

    for op in ops:
        kind = op["type"]
        if kind not in IMAGE_OPS:
            continue
        cams = op.get("cameras")
        if cams is not None and camera_key is not None and camera_key not in cams:
            continue
        for i in np.nonzero(affected)[0]:
            frame = out[i]
            # Seed per (op, frame) so a patch stays put across re-runs and
            # across batch boundaries.
            rng = np.random.default_rng(
                stable_seed(seed, int(frame_index[i]), kind)
            )
            if kind == "blur":
                sigma = float(op["sigma"])
                ksize = int(2 * round(3 * sigma) + 1)
                out[i] = cv2.GaussianBlur(frame, (ksize, ksize), sigma)
            elif kind == "exposure":
                gain = float(op["gain"])
                gamma = float(op["gamma"])
                offset = float(op["offset"])
                x = frame.astype(np.float32) / 255.0
                x = np.clip(x * gain + offset, 0.0, 1.0) ** gamma
                out[i] = np.clip(x * 255.0, 0, 255).astype(np.uint8)
            elif kind == "occlusion":
                frac = float(op["size_fraction"])
                mode = str(op["mode"])
                ph, pw = max(1, int(frac * height)), max(1, int(frac * width))
                if mode == "center":
                    y0 = (height - ph) // 2
                    x0 = (width - pw) // 2
                else:
                    y0 = int(rng.integers(0, max(1, height - ph + 1)))
                    x0 = int(rng.integers(0, max(1, width - pw + 1)))
                patch = out[i, y0 : y0 + ph, x0 : x0 + pw]
                # Occlude with mid-grey rather than black: a black box is also
                # an exposure change, which would confound the two conditions.
                out[i, y0 : y0 + ph, x0 : x0 + pw] = np.full_like(patch, 128)
            elif kind == "haze":
                out[i] = _haze(frame, op, seed=seed, frame_number=int(frame_index[i]))
    return out


def _haze(frame: np.ndarray, op: Mapping[str, Any], *, seed: int, frame_number: int) -> np.ndarray:
    """Blend a smooth white veil into one frame (a steam/smoke stand-in).

    The veil is a low-pass noise field fixed per episode (``seed``) that drifts
    slowly with the frame number, so consecutive frames look like one moving
    plume rather than independent flicker.
    """
    import cv2

    h, w = frame.shape[:2]
    blob = max(4, int(float(op["scale"]) * w))
    field_rng = np.random.default_rng(stable_seed(seed, "haze_field"))
    big_h, big_w = h + 2 * blob, w + 2 * blob
    coarse = field_rng.random((max(2, big_h // blob + 2), max(2, big_w // blob + 2)))
    field = cv2.resize(coarse.astype(np.float32), (big_w, big_h), interpolation=cv2.INTER_CUBIC)
    dx = int(frame_number * 0.5) % (2 * blob)
    dy = int(frame_number * 0.2) % (2 * blob)
    veil = field[dy : dy + h, dx : dx + w]
    veil = (veil - veil.min()) / max(float(veil.max() - veil.min()), 1e-6)
    alpha = (float(op["density"]) * veil)[..., None]
    x = frame.astype(np.float32)
    return np.clip((1.0 - alpha) * x + alpha * 235.0, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# the variant frame source
# --------------------------------------------------------------------------- #


@dataclass
class VariantRecord:
    """Everything needed to reproduce and evaluate one corrupted variant."""

    dataset_id: str
    parent_dataset_id: str
    spec_name: str
    seed: int
    ops: list[dict[str, Any]]
    frame_fraction: float
    episode_fraction: float
    #: variant episode -> parent episode (identity here, kept explicit)
    episode_parents: dict[int, int] = field(default_factory=dict)
    #: variant episode -> affected frame indices
    affected_frames: dict[int, list[int]] = field(default_factory=dict)
    #: Affected transition keys, the evaluation-only ground truth.
    affected_transitions: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "parent_dataset_id": self.parent_dataset_id,
            "spec_name": self.spec_name,
            "seed": self.seed,
            "ops": self.ops,
            "frame_fraction": self.frame_fraction,
            "episode_fraction": self.episode_fraction,
            "episode_parents": {str(k): v for k, v in sorted(self.episode_parents.items())},
            "affected_frames": {
                str(k): v for k, v in sorted(self.affected_frames.items())
            },
            "n_affected_transitions": len(self.affected_transitions),
            "affected_transitions": self.affected_transitions,
            "details": self.details,
            "label_usage": "evaluation ground truth only; never an input to any scorer",
        }


class CorruptedFrameSource(FrameSource):
    """A clean :class:`FrameSource` seen through a corruption.

    Only the episodes selected by the spec are exposed, so a variant contains
    exactly the corrupted copies -- the clean originals stay in the parent
    source and are scored there.
    """

    def __init__(
        self,
        base: FrameSource,
        spec: CorruptionSpec,
        *,
        episodes: Sequence[int] | None = None,
        force_episodes: Sequence[int] | None = None,
    ) -> None:
        """
        Args:
            episodes: candidate pool; ``spec.episode_fraction`` of it is selected.
            force_episodes: exact episode list, bypassing selection. This is how
                ``svdt score`` reproduces the variant a previous ``svdt corrupt``
                recorded: re-selecting from a different candidate pool would
                produce a different variant whose transitions no longer match
                the corruption manifest's labels.
        """
        self.base = base
        self.spec = spec
        self.ops = validate_ops(spec.ops)
        self.action_ops = [o for o in self.ops if o["type"] in ACTION_OPS]
        self.image_ops = [o for o in self.ops if o["type"] in IMAGE_OPS]

        if force_episodes is not None:
            self._episodes = sorted({int(e) for e in force_episodes})
            available = set(base.episode_indices())
            missing = [e for e in self._episodes if e not in available]
            if missing:
                raise CorruptionError(
                    f"variant {spec.name!r} needs episode(s) {missing}, which the "
                    "base source does not expose"
                )
        else:
            candidates = list(episodes) if episodes is not None else base.episode_indices()
            self._episodes = select_episodes(candidates, spec, salt=base.dataset_id)

        variant_id = variant_dataset_id(base.dataset_id, spec)
        self.schema = _rebrand_schema(base.schema, variant_id)
        #: frames the spec selected (drives image ops)
        self._selected: dict[int, np.ndarray] = {}
        #: frames an action op actually changed (set lazily on read_lowdim)
        self._action_modified: dict[int, np.ndarray] = {}
        self._details: dict[int, dict[str, Any]] = {}

    # -- selection --------------------------------------------------------- #

    def episode_indices(self) -> list[int]:
        return list(self._episodes)

    def _selected_mask(self, episode_index: int, num_frames: int) -> np.ndarray:
        """Frames the spec selected for corruption. Deterministic, cached."""
        if episode_index not in self._selected:
            frames = select_frames(num_frames, self.spec, episode_index)
            mask = np.zeros(num_frames, dtype=bool)
            if frames.size:
                mask[frames] = True
            if any(
                o["type"] == "temporal_shift" and int(o["frames"]) != 0 for o in self.ops
            ):
                # A shift displaces the whole action stream, so no frame of the
                # episode keeps its original action/observation pairing.
                mask[:] = True
            self._selected[episode_index] = mask
        return self._selected[episode_index]

    def _label_mask(self, episode_index: int) -> np.ndarray:
        """Transitions genuinely altered: the evaluation ground truth.

        Image ops alter every selected frame; action ops may alter only a subset
        (action_outlier), which is why the two are tracked separately.
        """
        total = self.base.episode_length(episode_index)
        selected = self._selected_mask(episode_index, total)
        mask = np.zeros(total, dtype=bool)
        if self.image_ops:
            mask |= selected
        if self.action_ops:
            if episode_index not in self._action_modified:
                # Materialise the action-op outcome for this episode.
                self.read_lowdim(episode_index)
            mask |= self._action_modified[episode_index]
        return mask

    def _op_seed(self, episode_index: int) -> int:
        return int((self.spec.seed * 100_003 + episode_index * 97 + 13) % (2**31))

    # -- reading ----------------------------------------------------------- #

    def read_lowdim(self, episode_index: int) -> LowDimEpisode:
        if episode_index not in self._episodes:
            raise KeyError(
                f"episode {episode_index} is not part of variant {self.dataset_id}"
            )
        clean = self.base.read_lowdim(episode_index)
        selected = self._selected_mask(episode_index, clean.num_frames)
        episode = copy.deepcopy(clean)
        episode.dataset_id = self.dataset_id
        if self.action_ops:
            episode, modified, detail = apply_action_ops(
                episode,
                self.action_ops,
                np.nonzero(selected)[0],
                seed=self._op_seed(episode_index),
            )
            episode.dataset_id = self.dataset_id
            self._action_modified[episode_index] = modified
            self._details[episode_index] = detail
        return episode

    def iter_image_batches(
        self,
        episode_index: int,
        camera_keys: Sequence[str],
        *,
        batch_size: int = 32,
        stride: int = 1,
        max_frames: int | None = None,
    ) -> Iterator[FrameBatch]:
        if episode_index not in self._episodes:
            raise KeyError(
                f"episode {episode_index} is not part of variant {self.dataset_id}"
            )
        total = self.base.episode_length(episode_index)
        mask = self._selected_mask(episode_index, total)
        seed = self._op_seed(episode_index)
        for batch in self.base.iter_image_batches(
            episode_index,
            camera_keys,
            batch_size=batch_size,
            stride=stride,
            max_frames=max_frames,
        ):
            affected = mask[np.clip(batch.frame_index, 0, total - 1)]
            images = {}
            for cam, arr in batch.images.items():
                images[cam] = (
                    apply_image_ops(
                        arr,
                        self.image_ops,
                        seed=seed,
                        frame_index=batch.frame_index,
                        affected=affected,
                        camera_key=cam,
                    )
                    if self.image_ops
                    else arr
                )
            yield FrameBatch(
                episode_index=episode_index, frame_index=batch.frame_index, images=images
            )

    def episode_length(self, episode_index: int) -> int:
        return self.base.episode_length(episode_index)

    # -- labels (evaluation only) ------------------------------------------ #

    def corruption_labels(self) -> dict[str, np.ndarray]:
        """``{transition_key: bool}`` as parallel arrays, for evaluation only.

        Deliberately *not* part of the frame payload: a scorer reading batches
        cannot see these, which is what keeps the injected labels out of the
        score computation.
        """
        keys: list[np.ndarray] = []
        flags: list[np.ndarray] = []
        for ep in self._episodes:
            mask = self._label_mask(ep)
            total = mask.size
            frame_index = np.arange(total, dtype=np.int64)
            keys.append(make_keys(self.dataset_id, np.full(total, ep), frame_index))
            flags.append(mask)
        if not keys:
            return {"keys": np.array([], dtype=object), "corrupted": np.array([], dtype=bool)}
        return {
            "keys": np.concatenate(keys),
            "corrupted": np.concatenate(flags),
        }

    def record(self) -> VariantRecord:
        """Reproducibility record for the corruption manifest."""
        labels = self.corruption_labels()
        affected_frames: dict[int, list[int]] = {}
        for ep in self._episodes:
            affected_frames[ep] = [int(i) for i in np.nonzero(self._label_mask(ep))[0]]
        affected_keys = [
            str(k) for k, flag in zip(labels["keys"], labels["corrupted"]) if flag
        ]
        return VariantRecord(
            dataset_id=self.dataset_id,
            parent_dataset_id=self.base.dataset_id,
            spec_name=self.spec.name,
            seed=self.spec.seed,
            ops=self.ops,
            frame_fraction=self.spec.frame_fraction,
            episode_fraction=self.spec.episode_fraction,
            episode_parents={ep: ep for ep in self._episodes},
            affected_frames=affected_frames,
            affected_transitions=affected_keys,
            details={str(ep): d for ep, d in self._details.items()},
        )

    def close(self) -> None:
        self.base.close()


def _rebrand_schema(schema: DatasetSchema, dataset_id: str) -> DatasetSchema:
    """Copy a schema under a new dataset_id, keeping every other fact."""
    new = copy.copy(schema)
    new.dataset_id = dataset_id
    new.warnings = list(schema.warnings)
    new.camera_keys = list(schema.camera_keys)
    new.tasks = list(schema.tasks)
    new.episode_lengths = dict(schema.episode_lengths)
    new.gripper_action_indices = list(schema.gripper_action_indices)
    return new


def build_variants(
    base: FrameSource,
    specs: Sequence[CorruptionSpec],
    *,
    episodes: Sequence[int] | None = None,
    manifest: Mapping[str, Any] | None = None,
) -> list[CorruptedFrameSource]:
    """Instantiate one variant source per spec.

    When ``manifest`` is a corruption manifest written by ``svdt corrupt``, each
    variant is rebuilt over exactly the episodes it recorded. That is what keeps
    the scored transitions and the stored corruption labels in agreement -- a
    fresh selection from a different candidate pool would silently produce a
    different variant.
    """
    names = [s.name for s in specs]
    if len(names) != len(set(names)):
        raise CorruptionError(f"duplicate corruption spec names: {names}")

    recorded: dict[str, list[int]] = {}
    if manifest:
        for entry in manifest.get("variants", []):
            recorded[str(entry.get("spec_name"))] = [
                int(e) for e in (entry.get("episode_parents") or {})
            ]

    out: list[CorruptedFrameSource] = []
    for spec in specs:
        forced = recorded.get(spec.name)
        out.append(
            CorruptedFrameSource(
                base,
                spec,
                episodes=episodes,
                force_episodes=forced,
            )
        )
    return out


def parent_of(transition_key: str) -> TransitionID:
    """Parent-dataset identity of a variant transition.

    ``dataset__blur_s2_seed0|000003|0000010`` -> ``dataset|000003|0000010``.
    """
    tid = TransitionID.parse(transition_key)
    base = tid.dataset_id.split("__")[0]
    return TransitionID(base, tid.episode_index, tid.frame_index)
