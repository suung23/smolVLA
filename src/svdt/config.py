"""Typed configuration: nested dataclasses, YAML files, dotted CLI overrides.

Design rules enforced here:

* Every number quoted in the project description is a *default*, not a
  hard-coded constant.
* Unknown keys are an error, never silently ignored (requirement: unsupported
  settings must not be quietly dropped).
* Weight coefficients are validated (``sum == 1``) at construction time.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping, get_args, get_origin

import yaml

# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #


@dataclass
class CameraSpec:
    """How one camera is used by the visibility scorer.

    ``key`` is the dataset feature key, verified against ``meta/info.json``;
    nothing is guessed from camera *names*.
    """

    key: str
    role: str = "scene"  # "scene" | "wrist" | "aux"
    weight: float = 1.0


@dataclass
class DatasetConfig:
    """Dataset identity plus the facts the pipeline must not guess."""

    repo_id: str = ""
    #: Pin the dataset content. Recorded in every manifest.
    revision: str | None = None
    #: Local LeRobotDataset root; ``None`` -> HF cache.
    root: str | None = None
    #: Short name used for ``dataset_id`` and output folders.
    name: str = "dataset"

    fps: float | None = None  # None -> read from meta/info.json
    cameras: list[CameraSpec] = field(default_factory=list)
    state_key: str = "observation.state"
    action_key: str = "action"

    #: What a recorded ``action`` row *means* physically. Drives the
    #: action/state consistency component. Verify this against the dataset.
    action_semantics: str = "absolute_position_target"
    #: Indices of the action vector that are gripper/aperture commands
    #: Empty when the robot has no gripper.
    gripper_action_indices: list[int] = field(default_factory=list)
    #: Indices of the state vector positionally comparable to the action.
    #: ``None`` -> identity mapping over ``min(state_dim, action_dim)``.
    state_to_action_indices: list[int] | None = None

    task_prompt: str | None = None  # None -> read from meta/tasks
    license: str | None = None
    homepage: str | None = None

    #: Where the train/val/test split comes from.
    #: "manifest" (default): one repo, split by ``svdt split`` into
    #:   ``outputs/split__<name>.json``.
    #: "repo": the repo *is* the training split (every episode trains), and
    #:   validation/test live in their own repos, named in ``eval_repos``. This
    #:   is how the team's ``robotvision-vla/aloha-cabinet-v1-*`` datasets are
    #:   published.
    split_source: str = "manifest"
    #: ``{"val": repo_id, "test": repo_id}`` for ``split_source: repo``.
    eval_repos: dict[str, str] = field(default_factory=dict)
    #: Corruption ground truth for datasets whose corruptions were made outside
    #: svdt (the v1 Hub datasets). Same format as ``svdt corrupt``'s
    #: ``corruption_manifest.json``; ``None`` -> ``<manifest_dir>/corruption_manifest.json``.
    #: Evaluation-only: no scorer or weighter reads it.
    corruption_manifest: str | None = None

    def validate(self) -> None:
        if self.split_source not in {"manifest", "repo"}:
            raise ValueError(
                f"dataset.split_source must be manifest|repo, got {self.split_source!r}"
            )
        unknown_splits = sorted(set(self.eval_repos) - {"val", "test"})
        if unknown_splits:
            raise ValueError(f"dataset.eval_repos accepts val/test only, got {unknown_splits}")
        known = {
            "absolute_position_target",
            "delta_position",
            "velocity",
            "unknown",
        }
        if self.action_semantics not in known:
            raise ValueError(
                f"unknown action_semantics {self.action_semantics!r}; expected {sorted(known)}"
            )


# --------------------------------------------------------------------------- #
# visibility
# --------------------------------------------------------------------------- #


@dataclass
class SegmentationConfig:
    """Which segmentation/tracking backend produces object evidence."""

    backend: str = "null"  # "null" | "mask_track" | "prompted"
    #: Backend-specific params, forwarded verbatim.
    params: dict[str, Any] = field(default_factory=dict)
    #: Prompts for the prompted backend, per target role.
    prompts: dict[str, list[str]] = field(default_factory=dict)
    #: Expected (unoccluded) object pixel area. ``None`` -> estimated from a
    #: robust per-episode percentile of observed area; if that is also
    #: unavailable the component is flagged ``missing_evidence`` rather than
    #: being handed a default high score.
    expected_area_px: dict[str, float] | None = None
    expected_area_percentile: float = 90.0
    #: Minimum number of frames with a detection before an episode-level
    #: expected area is trusted.
    min_frames_for_expected_area: int = 8


@dataclass
class ImageQualityConfig:
    """Sharpness / exposure / camera-motion sub-scores, each in [0, 1]."""

    w_sharpness: float = 0.4
    w_exposure: float = 0.3
    w_camera_motion: float = 0.3

    #: Laplacian variance at/above this robust reference scores 1.0.
    #: ``None`` -> per-dataset percentile of observed values.
    sharpness_reference: float | None = None
    sharpness_reference_percentile: float = 90.0
    #: Pixel fraction below/above these levels counts as clipped.
    exposure_dark_level: float = 0.02
    exposure_bright_level: float = 0.98
    #: Clipped fraction at/above this scores 0.
    exposure_clip_tolerance: float = 0.25
    #: Mean-brightness band that is not penalised.
    exposure_target_low: float = 0.25
    exposure_target_high: float = 0.75
    #: Normalised global frame-to-frame displacement that scores 0.
    camera_motion_tolerance: float = 0.15

    def weights(self) -> dict[str, float]:
        return {
            "sharpness": self.w_sharpness,
            "exposure": self.w_exposure,
            "camera_motion": self.w_camera_motion,
        }


@dataclass
class VisibilityConfig:
    """v_t = l_o*q_object + l_g*q_gripper + l_i*q_image (data properties only).

    The segmentation backend's own score is a *model* confidence, not a
    property of the recorded frame. It is kept as raw evidence in the sidecar
    and enters training only through label-free ``q_perception``. The default
    lambdas are the original 0.30/0.25/0.25 rescaled to sum to 1 without it.
    ``lambda_segmentation > 0`` reproduces the legacy v_t that mixed the raw
    score in (configs/visibility/legacy_seg_confidence.yaml); such a v_t must
    not be combined with q_perception, which reads the same scores.
    """

    lambda_object: float = 0.375
    lambda_gripper: float = 0.3125
    lambda_segmentation: float = 0.0
    lambda_image_quality: float = 0.3125

    #: What to do when a component has no evidence.
    #: "renormalize" (default) drops it and rescales the remaining lambdas;
    #: "floor" substitutes ``missing_value``; "error" refuses to score.
    missing_policy: str = "renormalize"
    missing_value: float = 0.0
    #: If every component is missing, v_t is undefined -> this value is stored
    #: together with ``missing_evidence=True``.
    all_missing_value: float = 0.0

    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    image_quality: ImageQualityConfig = field(default_factory=ImageQualityConfig)

    def lambdas(self) -> dict[str, float]:
        return {
            "object": self.lambda_object,
            "gripper": self.lambda_gripper,
            "segmentation": self.lambda_segmentation,
            "image_quality": self.lambda_image_quality,
        }

    def validate(self) -> None:
        total = sum(self.lambdas().values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"visibility lambdas must sum to 1, got {total:.6f}: {self.lambdas()}"
            )
        if any(v < 0 for v in self.lambdas().values()):
            raise ValueError(f"visibility lambdas must be non-negative: {self.lambdas()}")
        if self.missing_policy not in {"renormalize", "floor", "error"}:
            raise ValueError(f"unknown missing_policy: {self.missing_policy!r}")
        iq_total = sum(self.image_quality.weights().values())
        if abs(iq_total - 1.0) > 1e-6:
            raise ValueError(f"image-quality sub-weights must sum to 1, got {iq_total:.6f}")


@dataclass
class PerceptionEntityConfig:
    """One task-relevant entity and its weight in the frame-level q.

    ``prompt`` selects that prompt's score among the role's backend prompts
    (e.g. "the pot" under ``object``); without it the role's best detection
    score is used.
    """

    entity_id: str
    role: str
    output_type: str
    importance: float = 1.0
    critical: bool = False
    prompt: str | None = None

    def validate(self) -> None:
        if not self.entity_id or not self.role or not self.output_type:
            raise ValueError("perception entities need entity_id, role, and output_type")
        if self.importance < 0:
            raise ValueError(f"importance must be non-negative for {self.entity_id!r}")


@dataclass
class ConfidenceConfig:
    """Label-free perception confidence and its task-level aggregation.

    No manual labels are used: raw scores are normalised against a reference
    percentile of clean, non-test episodes (``normalization``), not calibrated.
    """

    enabled: bool = False
    #: "reference_percentile": clip(s / P_k(reference), 0, 1); "identity": clip(s, 0, 1).
    normalization: str = "reference_percentile"
    reference_percentile: float = 90.0
    min_reference_samples: int = 20
    #: "failure": a model that ran and found nothing counts as confidence 0;
    #: "unavailable": it is treated as unknown.
    miss_policy: str = "failure"
    camera_aggregation: str = "maximum"
    #: Unsampled transitions borrow the nearest sampled frame's q within this
    #: many frames. ``None`` -> stride - 1 (every frame of a strided pass); 0 off.
    alignment_max_frames: int | None = None
    model_id: str = "unknown"
    model_version: str = "unknown"
    predictions_path: str = "outputs/confidence/predictions__{dataset}.csv"
    observations_path: str = "outputs/confidence/observations__{dataset}.jsonl"
    entities: list[PerceptionEntityConfig] = field(default_factory=list)

    def validate(self) -> None:
        if self.normalization not in {"reference_percentile", "identity"}:
            raise ValueError("confidence.normalization must be 'reference_percentile' or 'identity'")
        if not 0.0 < self.reference_percentile <= 100.0:
            raise ValueError("confidence.reference_percentile must lie in (0, 100]")
        if self.min_reference_samples < 1:
            raise ValueError("confidence.min_reference_samples must be positive")
        if self.miss_policy not in {"failure", "unavailable"}:
            raise ValueError("confidence.miss_policy must be 'failure' or 'unavailable'")
        if self.camera_aggregation not in {"mean", "minimum", "maximum"}:
            raise ValueError("confidence.camera_aggregation must be mean/minimum/maximum")
        if self.alignment_max_frames is not None and self.alignment_max_frames < 0:
            raise ValueError("confidence.alignment_max_frames must be >= 0")
        ids = [entity.entity_id for entity in self.entities]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate perception entity ids: {ids}")
        for entity in self.entities:
            entity.validate()


# --------------------------------------------------------------------------- #
# reliability
# --------------------------------------------------------------------------- #


@dataclass
class ReliabilityConfig:
    """Components of the recorded-action reliability score c_t."""

    w_state_consistency: float = 0.35
    w_synchronization: float = 0.25
    w_residual_outlier: float = 0.30
    w_continuity: float = 0.10  # auxiliary cue only, deliberately small

    #: "arithmetic" (weighted mean) or "geometric" (weighted geometric mean,
    #: which lets a single near-zero component dominate).
    combine: str = "arithmetic"
    #: Mirrors ``VisibilityConfig.missing_policy`` for ``unavailable`` parts.
    missing_policy: str = "renormalize"
    missing_value: float = 0.0
    all_missing_value: float = 0.0

    #: Consistency: residual between the action at t and the realised state
    #: change, scaled by a robust (MAD) scale. ``consistency_tolerance``
    #: robust units map to score exp(-1) ~ 0.37.
    consistency_tolerance: float = 2.0
    #: Control latency in frames assumed between a command and its effect.
    #: ``1`` means action[t] drives state[t+1].
    control_delay_frames: int = 1

    #: Synchronisation: offsets searched, in frames.
    sync_max_offset_frames: int = 5
    sync_window_frames: int = 25
    #: Penalty per frame of detected mis-alignment.
    sync_offset_penalty: float = 0.25
    #: Correlation at/below this gives no synchronisation evidence.
    sync_min_correlation: float = 0.1
    #: What counts as "in sync". Real datasets are not aligned at offset 0:
    #: about 2 frames later, so penalising deviation from 0 would mark the
    #: whole clean dataset as desynchronised.
    #: "auto"  -- modal offset pooled over the whole scored population;
    #: "zero"  -- assume perfect alignment;
    #: "fixed" -- use ``sync_reference_offset``.
    sync_reference_mode: str = "auto"
    sync_reference_offset: float = 0.0

    #: Residual outlier: robust z above this scores 0.
    outlier_z_cutoff: float = 6.0
    #: Group residuals by these keys before computing the robust scale.
    outlier_group_by: list[str] = field(
        default_factory=lambda: ["task_phase", "state_bin"]
    )
    outlier_state_bins: int = 4
    outlier_min_group_size: int = 24

    #: Continuity: jerk tolerance in robust units. Sharp-but-explained actions
    #: (contact, direction reversal, release) are relieved when the observed
    #: state response matches, so a legitimate spike is not called an error.
    continuity_tolerance: float = 4.0
    continuity_explained_relief: float = 0.75

    def weights(self) -> dict[str, float]:
        return {
            "state_consistency": self.w_state_consistency,
            "synchronization": self.w_synchronization,
            "residual_outlier": self.w_residual_outlier,
            "continuity": self.w_continuity,
        }

    def validate(self) -> None:
        total = sum(self.weights().values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"reliability weights must sum to 1, got {total:.6f}")
        if any(v < 0 for v in self.weights().values()):
            raise ValueError("reliability weights must be non-negative")
        if self.combine not in {"arithmetic", "geometric"}:
            raise ValueError(f"unknown combine mode: {self.combine!r}")
        if self.missing_policy not in {"renormalize", "floor", "error"}:
            raise ValueError(f"unknown missing_policy: {self.missing_policy!r}")
        if self.control_delay_frames < 0:
            raise ValueError("control_delay_frames must be non-negative")
        if self.sync_reference_mode not in {"auto", "zero", "fixed"}:
            raise ValueError(f"unknown sync_reference_mode {self.sync_reference_mode!r}")
        if self.sync_max_offset_frames < 0:
            raise ValueError("sync_max_offset_frames must be non-negative")


# --------------------------------------------------------------------------- #
# vlm (optional)
# --------------------------------------------------------------------------- #


@dataclass
class VLMConfig:
    """Optional VLM metadata adapter. Never a label source for c_t."""

    enabled: bool = False
    adapter: str = "null"  # "null" | "replay"
    model_id: str | None = None
    prompt_version: str = "v1"
    #: Keyframe sampling stride in frames (sparse by design).
    keyframe_stride: int = 25
    cache_dir: str = "outputs/vlm_cache"
    #: Hard guard: VLM output may only feed task-phase grouping / event priors.
    allow_as_reliability_label: bool = False
    params: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# weighting
# --------------------------------------------------------------------------- #


@dataclass
class WeightingConfig:
    """w_t = clip(alpha*v_t + (1-alpha)*c_t, w_min, 1)."""

    #: Also supports perception_only, visibility_perception,
    #: perception_reliability, combined_three_way, and factorized
    #: (w[i,k] = w_obs(t) * w_act(t+k); see svdt.weighting.weights).
    method: str = "combined"
    alpha: float = 0.5
    beta_visibility: float = 0.34
    beta_perception: float = 0.33
    beta_reliability: float = 0.33
    w_min: float = 0.15
    w_max: float = 1.0
    #: hard_filter only: transitions with raw trust below this are dropped.
    hard_filter_threshold: float = 0.5

    #: How a per-transition score maps onto a policy's action chunk.
    #: "anchor" (default): the chunk inherits the score of its anchor
    #: transition t. "chunk_mean"/"chunk_min": aggregate over the chunk's
    #: non-padding steps. Documented in README.
    chunk_alignment: str = "anchor"
    #: How padding enters the outer average.
    #: "per_sample" (default) averages each sample's own mean, which is what
    #:   LeRobot's weighted path does.
    #: "per_element" additionally scales each sample weight by its number of
    #:   valid action steps, which makes the uniform case reduce *exactly* to
    #:   LeRobot's unweighted `reduction="mean"` loss even when samples have
    #:   different numbers of padded steps. See README "Chunk and padding
    #:   alignment".
    padding_normalization: str = "per_sample"
    #: What to do when one of v/c is unavailable for a transition.
    #: "renormalize" (default): use whichever score *is* available, with alpha
    #:   renormalised onto it -- the same rule the scorers use internally for
    #:   their own missing components. Flattening these to the floor instead
    #:   destroys all ranking information for them, which matters whenever
    #:   visibility is computed on a strided subset of frames.
    #: "w_min" | "one" | "drop" force a fixed outcome.
    missing_handling: str = "renormalize"
    #: Rescale batch weights to mean 1 before the weighted mean. Pure
    #: book-keeping: the normalised loss is invariant to it.
    normalize_batch_weights: bool = False
    #: Control: after the method's weights are computed, permute them across
    #: transitions with this seed. The weight *distribution* (and so the
    #: effective sample size) is unchanged; only which transition gets which
    #: weight is random. ``None`` = no shuffling.
    shuffle_seed: int | None = None
    #: ``small_loss`` only: fraction of each batch (the highest-loss samples)
    #: that is down-weighted to ``w_min``.
    small_loss_fraction: float = 0.2
    #: ``small_loss`` only: steps of plain uniform training before the
    #: down-weighting starts (early losses say little about label quality).
    small_loss_warmup_steps: int = 1000

    def validate(self) -> None:
        known = {
            "uniform",
            "visibility_only",
            "reliability_only",
            "combined",
            "hard_filter",
            "perception_only",
            "visibility_perception",
            "perception_reliability",
            "combined_three_way",
            "factorized",
            "selective",
            # Baselines / bounds (see EXPERIMENTS.md):
            "oracle",      # weights from the corruption manifest (upper bound)
            "small_loss",  # per-batch loss-based down-weighting (no scores)
        }
        if self.method not in known:
            raise ValueError(
                f"unknown weighting method {self.method!r}; expected one of {sorted(known)}"
            )
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"alpha must lie in [0,1], got {self.alpha}")
        if self.method in {"visibility_perception", "perception_reliability", "combined_three_way"}:
            betas = (self.beta_visibility, self.beta_perception, self.beta_reliability)
            if any(v < 0.0 or v > 1.0 for v in betas):
                raise ValueError("beta coefficients must lie in [0,1]")
            beta_sum = sum(betas)
            if abs(beta_sum - 1.0) > 1e-6:
                raise ValueError(f"beta coefficients must sum to 1, got {beta_sum:.6f}")
            if self.method == "visibility_perception" and self.beta_visibility + self.beta_perception <= 0:
                raise ValueError("visibility_perception requires a positive visibility or perception beta")
            if self.method == "perception_reliability" and self.beta_perception + self.beta_reliability <= 0:
                raise ValueError("perception_reliability requires a positive perception or reliability beta")
        if self.method == "factorized":
            # w[i,k] = w_obs(t) * w_act(t+k): the betas mix only the
            # observation side (v, q_perception); c is the action side alone.
            if not (0.0 <= self.beta_visibility <= 1.0 and 0.0 <= self.beta_perception <= 1.0):
                raise ValueError("beta_visibility and beta_perception must lie in [0,1]")
            if self.beta_visibility + self.beta_perception <= 0:
                raise ValueError("factorized needs a positive beta_visibility or beta_perception")
            if self.chunk_alignment != "anchor":
                raise ValueError(
                    "factorized weights every chunk step itself; chunk_alignment must stay 'anchor'"
                )
        if self.method in {"selective", "oracle"} and self.chunk_alignment != "anchor":
            raise ValueError(
                f"{self.method} weights every chunk step itself; chunk_alignment must stay 'anchor'"
            )
        if not 0.0 <= self.small_loss_fraction < 1.0:
            raise ValueError(
                f"small_loss_fraction must lie in [0, 1), got {self.small_loss_fraction}"
            )
        if self.small_loss_warmup_steps < 0:
            raise ValueError("small_loss_warmup_steps must be non-negative")
        if self.method in {"uniform", "small_loss"} and self.shuffle_seed is not None:
            raise ValueError(
                f"shuffle_seed permutes precomputed transition weights; method "
                f"{self.method!r} has none"
            )
        if not 0.0 <= self.w_min <= self.w_max <= 1.0:
            raise ValueError(
                f"require 0 <= w_min <= w_max <= 1, got {self.w_min}, {self.w_max}"
            )
        if self.chunk_alignment not in {"anchor", "chunk_mean", "chunk_min"}:
            raise ValueError(f"unknown chunk_alignment {self.chunk_alignment!r}")
        if self.missing_handling not in {"renormalize", "w_min", "one", "drop"}:
            raise ValueError(f"unknown missing_handling {self.missing_handling!r}")
        if self.padding_normalization not in {"per_sample", "per_element"}:
            raise ValueError(
                f"unknown padding_normalization {self.padding_normalization!r}; "
                "expected 'per_sample' or 'per_element'"
            )

    def effective_alpha(self) -> float:
        """Alpha implied by ``method`` (so ablations need one knob, not two)."""
        if self.method == "visibility_only":
            return 1.0
        if self.method == "reliability_only":
            return 0.0
        return self.alpha


# --------------------------------------------------------------------------- #
# selective input (contribution 3: camera-level selection)
# --------------------------------------------------------------------------- #


@dataclass
class SelectiveInputConfig:
    """Camera-level selective input: decide per camera, not per sample.

    Each camera ``c`` of transition ``t`` gets a trust score

        u_c(t) = (beta_iq * q_image_quality_c(t) + beta_p * q_perc_c(t)) / (beta_iq + beta_p)

    from the score sidecar (per-camera columns that ``svdt score`` already
    writes). ``gating`` then decides what the policy *sees*:

    * ``off``: every camera is fed as recorded (the existing behaviour).
    * ``trust``: camera ``c`` is masked in transition ``t`` when
      ``u_c(t) < threshold``. The action supervision is kept, so an occluded
      overhead view no longer costs the clean wrist views and the correct
      action label.
    * ``random``: the control. Cameras are masked at random with the *same*
      per-camera rate that ``trust`` gating produces on this sidecar (or
      ``random_drop_rate``). Separates "which views were dropped" from plain
      camera-dropout augmentation.

    ``weighting.method: selective`` pairs ``trust`` gating with the matching
    loss weights (see :mod:`svdt.weighting.selective`).
    """

    gating: str = "off"  # off | trust | random
    #: Cameras eligible for masking. Empty -> every camera in dataset.cameras.
    cameras: list[str] = field(default_factory=list)
    beta_image_quality: float = 0.5
    beta_perception: float = 0.5
    #: Roles whose per-camera detector score forms q_perc_c (best role wins).
    perception_roles: list[str] = field(default_factory=lambda: ["object", "gripper"])
    #: q_perc_c = clip(score / P<pct>(score of that camera over the sidecar), 0, 1).
    perception_reference_percentile: float = 90.0
    #: Where q_perc_c comes from. ``detector``: the box score
    #: ``seg_confidence__<role>__<camera>`` (normalised as above). ``visibility``:
    #: the time-aligned pot visible fraction ``seg_visibility__<role>__<camera>``
    #: written by ``svdt visual-trust`` (already in [0, 1]).
    perception_source: str = "detector"
    #: How q_iq_c and q_perc_c become u_c. ``mean``: beta-weighted mean.
    #: ``min``: the weaker of the two, so a camera is distrusted when *either*
    #: its image is degraded (steam) *or* its target is hidden (occluder);
    #: a mean lets the unaffected term hide the affected one.
    #: ``either``: like ``min``, but each term is thresholded on its own
    #: (with ``threshold_mode: robust``, against its own median and MAD), and
    #: the camera is masked when any term falls below its threshold. With
    #: robust thresholds this keeps the wide spread of one term (visibility)
    #: from loosening the threshold of the other (clarity).
    combine: str = "mean"
    threshold: float = 0.5
    #: ``absolute``: mask when u_c < threshold. ``robust``: mask when u_c falls
    #: below that camera's median - robust_k * 1.4826 * MAD over the sidecar,
    #: i.e. when the camera is unusually untrustworthy *for itself*. The
    #: time-aligned scores sit close to 1 with a narrow spread, where a fixed
    #: 0.5 would mask nothing.
    threshold_mode: str = "absolute"
    robust_k: float = 3.0
    #: Never mask every camera of a transition: the best one is always kept.
    keep_at_least_one: bool = True
    #: ``random`` gating only. ``None`` -> match the trust gate's per-camera rate.
    random_drop_rate: float | None = None
    #: What a masked camera shows the policy: ``zero`` (black) or ``gray`` (0.5).
    fill: str = "zero"
    seed: int = 0

    def __post_init__(self) -> None:
        # YAML 1.1 reads a bare ``off`` as boolean False (``-o selective_input.gating=off`` too).
        if self.gating is False or self.gating is None:
            self.gating = "off"

    def validate(self) -> None:
        if self.gating not in {"off", "trust", "random"}:
            raise ValueError(f"selective_input.gating must be off|trust|random, got {self.gating!r}")
        if self.beta_image_quality < 0 or self.beta_perception < 0:
            raise ValueError("selective_input betas must be non-negative")
        if self.beta_image_quality + self.beta_perception <= 0:
            raise ValueError("selective_input needs a positive beta_image_quality or beta_perception")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"selective_input.threshold must lie in [0,1], got {self.threshold}")
        if self.random_drop_rate is not None and not 0.0 <= self.random_drop_rate < 1.0:
            raise ValueError("selective_input.random_drop_rate must lie in [0, 1)")
        if self.fill not in {"zero", "gray"}:
            raise ValueError(f"selective_input.fill must be zero|gray, got {self.fill!r}")
        if self.perception_source not in {"detector", "visibility"}:
            raise ValueError(
                f"selective_input.perception_source must be detector|visibility, got {self.perception_source!r}"
            )
        if self.threshold_mode not in {"absolute", "robust"}:
            raise ValueError(f"selective_input.threshold_mode must be absolute|robust, got {self.threshold_mode!r}")
        if self.robust_k <= 0:
            raise ValueError("selective_input.robust_k must be positive")
        if self.combine not in {"mean", "min", "either"}:
            raise ValueError(f"selective_input.combine must be mean|min|either, got {self.combine!r}")
        if not 0.0 < self.perception_reference_percentile <= 100.0:
            raise ValueError("selective_input.perception_reference_percentile must lie in (0, 100]")


# --------------------------------------------------------------------------- #
# corruption / split
# --------------------------------------------------------------------------- #


@dataclass
class CorruptionSpec:
    """One controlled corruption condition, possibly compound."""

    name: str
    #: Each entry: ``{"type": "blur", "strength": 2, ...}``. A list longer than
    #: one entry is a *compound* condition applied in order.
    ops: list[dict[str, Any]] = field(default_factory=list)
    #: Fraction of a selected episode's frames that are affected.
    frame_fraction: float = 1.0
    #: Fraction of eligible episodes that receive a corrupted copy.
    episode_fraction: float = 0.5
    seed: int = 0


@dataclass
class SplitConfig:
    """Episode-level split. Always applied *before* corruption copies."""

    train: float = 0.7
    val: float = 0.15
    test: float = 0.15
    seed: int = 0
    #: Corruption copies are confined to these splits.
    corrupt_splits: list[str] = field(
        default_factory=lambda: ["train", "val", "test"]
    )
    #: Test corruption copies exist for evaluation only; clean test episodes are
    #: never used for training or threshold tuning.
    test_corruption_is_eval_only: bool = True

    def validate(self) -> None:
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split fractions must sum to 1, got {total:.6f}")
        for name, v in (("train", self.train), ("val", self.val), ("test", self.test)):
            if v < 0:
                raise ValueError(f"split fraction {name} must be non-negative")
        unknown = sorted(set(self.corrupt_splits) - {"train", "val", "test"})
        if unknown:
            raise ValueError(f"unknown split name(s) in corrupt_splits: {unknown}")


# --------------------------------------------------------------------------- #
# policy / training / eval
# --------------------------------------------------------------------------- #


@dataclass
class PolicyConfig:
    """Policy identity and the knobs we are allowed to touch.

    ``type`` is a LeRobot policy name. Weighted training supports ``smolvla``
    and ``act`` (see :mod:`svdt.train.policy_losses`). The policy's own
    preprocessing / normalisation / action-chunk handling is left to LeRobot's
    processor pipeline; we only read ``chunk_size`` to align weights with
    chunks.
    """

    type: str = "act"
    #: Checkpoint to fine-tune. ``None`` trains from scratch (ACT has no
    #: pretrained policy checkpoint; its ResNet backbone still starts from
    #: ImageNet weights). SmolVLA uses ``lerobot/smolvla_base``.
    pretrained_path: str | None = None
    revision: str | None = None
    #: 50 matches SmolVLA's horizon (ACT's own default is 100). ``None`` reads
    #: it from the checkpoint's ``config.json``; ``lerobot/smolvla_base`` is 50.
    chunk_size: int | None = 50
    n_action_steps: int | None = 50
    device: str = "auto"
    use_amp: bool = False
    #: Extra PreTrainedConfig overrides, forwarded to LeRobot verbatim.
    overrides: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainConfig:
    steps: int = 20_000
    batch_size: int = 8
    num_workers: int = 2
    lr: float | None = None  # None -> the policy's own default
    seed: int = 1000
    log_freq: int = 100
    save_freq: int = 5_000
    output_dir: str = "outputs/train"
    resume: bool = False
    #: Policy backend. "lerobot" is the real path; "reference" is the
    #: torch-free numpy trainer used by the smoke test.
    backend: str = "lerobot"
    wandb: bool = False

    def validate(self) -> None:
        if self.backend not in {"lerobot", "reference"}:
            raise ValueError(f"unknown train backend {self.backend!r}")


@dataclass
class EvalConfig:
    batch_size: int = 16
    num_workers: int = 0
    seeds: list[int] = field(default_factory=lambda: [1000])
    #: Rollout is opt-in and only for datasets with a verified simulator.
    rollout_enabled: bool = False
    rollout_env_id: str | None = None
    rollout_episodes: int = 20
    #: LeRobot env type for ``svdt rollout`` (``aloha``, ``libero``, ...).
    rollout_env_type: str | None = None
    #: Extra fields of that LeRobot EnvConfig, e.g. ``{task: AlohaInsertion-v0}``.
    rollout_env_kwargs: dict[str, Any] = field(default_factory=dict)
    #: First env seed; episode i uses ``rollout_start_seed + i``. Keep it fixed
    #: across every condition so all policies face the same initial states.
    rollout_start_seed: int = 100_000
    output_dir: str = "outputs/eval"


@dataclass
class PathsConfig:
    data_root: str = "data"
    outputs_root: str = "outputs"
    sidecar_root: str = "outputs/sidecars"
    manifest_dir: str = "outputs"
    cache_dir: str = ".cache/svdt"


@dataclass
class Config:
    """Top-level config."""

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    visibility: VisibilityConfig = field(default_factory=VisibilityConfig)
    reliability: ReliabilityConfig = field(default_factory=ReliabilityConfig)
    confidence: ConfidenceConfig = field(default_factory=ConfidenceConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    weighting: WeightingConfig = field(default_factory=WeightingConfig)
    selective_input: SelectiveInputConfig = field(default_factory=SelectiveInputConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    corruptions: list[CorruptionSpec] = field(default_factory=list)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    #: Free-form note stored in run manifests.
    note: str = ""

    def validate(self) -> "Config":
        self.dataset.validate()
        self.visibility.validate()
        self.reliability.validate()
        self.confidence.validate()
        self.weighting.validate()
        self.selective_input.validate()
        if self.weighting.method == "selective" and self.selective_input.gating != "trust":
            raise ValueError(
                "weighting.method=selective is the trust-gated method; set "
                "selective_input.gating: trust (use gating: random with another "
                "weighting method for the control)"
            )
        self.split.validate()
        self.train.validate()
        names = [c.name for c in self.corruptions]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate corruption names: {names}")
        return self

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------- #
# loading / merging
# --------------------------------------------------------------------------- #


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursive dict merge. Lists are replaced, not concatenated."""
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], Mapping) and isinstance(v, Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


_TYPE_TABLE: dict[str, Any] = {}


def _type_table() -> dict[str, Any]:
    if not _TYPE_TABLE:
        for obj in list(globals().values()):
            if isinstance(obj, type) and is_dataclass(obj):
                _TYPE_TABLE[obj.__name__] = obj
    return _TYPE_TABLE


def _resolve(annotation: Any) -> Any:
    """Resolve a (possibly stringified) annotation to something coercible."""
    if not isinstance(annotation, str):
        return annotation
    table = _type_table()
    text = annotation.strip()
    if text in table:
        return table[text]
    if text.startswith("list[") and text.endswith("]"):
        inner = text[5:-1].strip()
        if inner in table:
            return list[table[inner]]  # type: ignore[index]
    return Any


def _coerce(annotation: Any, value: Any, path: str) -> Any:
    """Build the annotated type from plain YAML data."""
    tp = _resolve(annotation)
    if isinstance(tp, type) and is_dataclass(tp) and isinstance(value, Mapping):
        return from_dict(tp, value, path=path)
    origin = get_origin(tp)
    if origin in (list, set, tuple) and isinstance(value, (list, tuple)):
        args = get_args(tp)
        inner = args[0] if args else Any
        seq = [_coerce(inner, v, f"{path}[{i}]") for i, v in enumerate(value)]
        return tuple(seq) if origin is tuple else origin(seq)
    return value


def from_dict(cls: type, data: Mapping[str, Any], *, path: str = "") -> Any:
    """Instantiate a dataclass from a mapping; unknown keys raise."""
    if not (isinstance(cls, type) and is_dataclass(cls)):  # pragma: no cover
        raise TypeError(f"{cls!r} is not a dataclass")
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        where = path or cls.__name__
        raise ValueError(
            f"unknown config key(s) at {where}: {unknown}. "
            f"Known keys: {sorted(known)}. "
            "Unsupported settings are rejected rather than silently ignored."
        )
    kwargs: dict[str, Any] = {}
    for name, f in known.items():
        if name not in data:
            continue
        child = f"{path}.{name}" if path else name
        kwargs[name] = _coerce(f.type, data[name], child)
    return cls(**kwargs)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load one YAML config, resolving its ``defaults:`` list first."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"config root must be a mapping: {p}")
    data = dict(data)
    defaults = data.pop("defaults", []) or []
    merged: dict[str, Any] = {}
    for d in defaults:
        merged = deep_merge(merged, load_yaml((p.parent / d).resolve()))
    return deep_merge(merged, data)


def parse_override(token: str) -> tuple[list[str], Any]:
    """``a.b.c=1`` -> (["a", "b", "c"], 1), values parsed as YAML scalars."""
    if "=" not in token:
        raise ValueError(f"override must be key=value, got {token!r}")
    key, raw = token.split("=", 1)
    keys = [k for k in key.strip().split(".") if k]
    if not keys:
        raise ValueError(f"empty override key in {token!r}")
    return keys, yaml.safe_load(raw)


def apply_overrides(data: Mapping[str, Any], overrides: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(json.dumps(dict(data), default=str)) if data else {}
    for token in overrides:
        keys, value = parse_override(token)
        node: dict[str, Any] = out
        for k in keys[:-1]:
            nxt = node.get(k)
            if not isinstance(nxt, dict):
                nxt = {}
                node[k] = nxt
            node = nxt
        node[keys[-1]] = value
    return out


def load_config(
    paths: list[str] | None = None,
    overrides: list[str] | None = None,
) -> Config:
    """Merge YAML files left-to-right, then apply dotted CLI overrides."""
    data: dict[str, Any] = {}
    for p in paths or []:
        data = deep_merge(data, load_yaml(p))
    data = apply_overrides(data, overrides or [])
    return from_dict(Config, data).validate()


def dump_config(cfg: Config, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False, allow_unicode=True)
    return p
