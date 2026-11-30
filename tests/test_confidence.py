"""Label-free perception confidence: normalisation, missing reasons, alignment."""

from __future__ import annotations

import json

import numpy as np
import pytest

from svdt.config import (
    PerceptionEntityConfig,
    ReliabilityConfig,
    VisibilityConfig,
    WeightingConfig,
    dump_config,
)
from svdt.data.splits import make_split, save_split
from svdt.eval.confidence import confidence_report, paired_condition_shift
from svdt.ids import TransitionID
from svdt.scoring.confidence import (
    INSUFFICIENT_REFERENCE,
    MODEL_NOT_RUN,
    NOT_DETECTED,
    NOT_SAMPLED,
    PerceptionObservation,
    aggregate_by_transition,
    align_unsampled,
    apply_normalizers,
    fit_normalizers,
    observations_from_score_sidecar,
)
from svdt.scoring.reliability import ReliabilityScorer
from svdt.scoring.segmentation.prompted import PROMPT_SCORES_KEY, PromptedSegmentationBackend
from svdt.scoring.sidecar import build_sidecar, load_sidecar, save_sidecar
from svdt.scoring.visibility import VisibilityScorer
from svdt.weighting.weights import compute_weights


def key(episode: int, frame: int, dataset: str = "d") -> str:
    return TransitionID(dataset, episode, frame).key


def obs(k, *, entity="pot", raw=0.5, camera="cam", reason="", condition="clean"):
    return PerceptionObservation(
        key=k,
        entity_id=entity,
        entity_role="object",
        output_type="detection",
        camera_id=camera,
        raw_confidence=raw,
        raw_score_type="prompt_score",
        model_id="m",
        model_version="1",
        condition_id=condition,
        missing_reason=reason,
    )


SPLITS = {0: "train", 1: "val", 2: "test"}


# --------------------------------------------------------------------------- #
# normalisation (no labels)
# --------------------------------------------------------------------------- #


def test_reference_comes_from_clean_non_test_scores_only():
    rows = [obs(key(0, f), raw=r) for f, r in enumerate([0.2, 0.3, 0.4])]
    rows += [obs(key(1, 0), raw=0.6)]
    rows += [obs(key(2, 0), raw=0.99)]  # test episode: must not set the scale
    rows += [obs(key(0, 0, "d__blur"), raw=0.01, condition="blur")]  # corrupted copy
    norms = fit_normalizers(
        rows, reference_episodes={0, 1}, percentile=100.0, min_reference_samples=1
    )
    (norm,) = norms.values()
    assert norm.reference == pytest.approx(0.6)
    assert norm.n_reference == 4
    out = apply_normalizers(rows, norms, episode_splits=SPLITS)
    assert out[1].normalized_confidence == pytest.approx(0.5)  # 0.3 / 0.6
    assert out[4].normalized_confidence == 1.0  # clipped, but still scored
    assert {r.outcome for r in out} == {"scored"}
    assert out[4].split == "test"


def test_too_few_reference_scores_leave_rows_unavailable():
    rows = [obs(key(0, 0), raw=0.4), obs(key(0, 1), raw=0.5)]
    norms = fit_normalizers(rows, reference_episodes={0}, min_reference_samples=5)
    assert norms == {}
    out = apply_normalizers(rows, norms, episode_splits=SPLITS)
    assert all(r.outcome == "unavailable" and r.normalized_confidence is None for r in out)
    assert {r.missing_reason for r in out} == {INSUFFICIENT_REFERENCE}


def test_identity_normalization_only_clips():
    rows = [obs(key(0, 0), raw=0.35)]
    norms = fit_normalizers(rows, reference_episodes={0}, method="identity")
    out = apply_normalizers(rows, norms, episode_splits=SPLITS)
    assert out[0].normalized_confidence == pytest.approx(0.35)


def test_each_entity_gets_its_own_scale():
    rows = [obs(key(0, f), entity="pot", raw=0.4) for f in range(3)]
    rows += [obs(key(0, f), entity="door", raw=0.8) for f in range(3)]
    norms = fit_normalizers(rows, reference_episodes={0}, min_reference_samples=1)
    assert len(norms) == 2
    out = apply_normalizers(rows, norms, episode_splits=SPLITS)
    assert all(r.normalized_confidence == pytest.approx(1.0) for r in out)


# --------------------------------------------------------------------------- #
# missing reasons
# --------------------------------------------------------------------------- #


def test_a_detector_miss_is_a_failure_but_unknowns_stay_unknown():
    rows = [
        obs(key(0, 0), raw=None, reason=NOT_DETECTED),
        obs(key(0, 1), raw=None, reason=NOT_SAMPLED),
        obs(key(0, 2), raw=None, reason=MODEL_NOT_RUN),
    ]
    out = apply_normalizers(rows, {}, episode_splits=SPLITS)
    assert [r.outcome for r in out] == ["failure", "unavailable", "unavailable"]
    assert out[0].normalized_confidence == 0.0 and out[0].available
    assert out[1].normalized_confidence is None and not out[1].available

    rows = [obs(key(0, 0), raw=None, reason=NOT_DETECTED)]
    out = apply_normalizers(rows, {}, episode_splits=SPLITS, miss_policy="unavailable")
    assert out[0].outcome == "unavailable" and out[0].normalized_confidence is None


def _normalized(rows):
    """Identity-normalised rows, so a raw score reads directly as its q."""
    return apply_normalizers(
        rows,
        fit_normalizers(rows, reference_episodes={0}, method="identity"),
        episode_splits=SPLITS,
    )


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #


def test_cameras_default_to_the_best_view():
    k = key(0, 0)
    rows = _normalized([obs(k, raw=0.2, camera="wrist"), obs(k, raw=0.8, camera="high")])
    assert aggregate_by_transition(rows)[k] == pytest.approx(0.8)
    assert aggregate_by_transition(rows, camera_aggregation="mean")[k] == pytest.approx(0.5)


def test_critical_entities_cap_or_void_the_frame():
    k = key(0, 0)
    rows = _normalized([obs(k, entity="pot", raw=0.8), obs(k, entity="door", raw=0.4)])
    q = aggregate_by_transition(rows, critical_entities=["pot"])[k]
    assert q == pytest.approx(np.sqrt(0.8 * 0.4))

    missed = _normalized([obs(k, entity="pot", raw=None, reason=NOT_DETECTED),
                          obs(k, entity="door", raw=0.9)])
    assert aggregate_by_transition(missed, critical_entities=["pot"])[k] < 1e-6

    unknown = _normalized([obs(k, entity="pot", raw=None, reason=MODEL_NOT_RUN),
                           obs(k, entity="door", raw=0.9)])
    assert np.isnan(aggregate_by_transition(unknown, critical_entities=["pot"])[k])
    # A non-critical unknown entity is dropped and the rest renormalised.
    assert aggregate_by_transition(unknown)[k] == pytest.approx(0.9)


# --------------------------------------------------------------------------- #
# stride alignment
# --------------------------------------------------------------------------- #


def test_unsampled_frames_borrow_the_nearest_sampled_frame():
    keys = [key(0, f) for f in range(6)] + [key(1, 0), key(0, 1, "d__blur")]
    scores = {key(0, 0): 0.2, key(0, 3): 0.8}
    sampled = {key(0, 0), key(0, 3)}
    filled, source = align_unsampled(keys, scores, sampled=sampled, max_frames=2)
    assert filled[key(0, 1)] == 0.2 and source[key(0, 1)] == 0
    assert filled[key(0, 2)] == 0.8 and source[key(0, 2)] == 3
    assert filled[key(0, 5)] == 0.8 and source[key(0, 5)] == 3
    # Other episodes and corrupted variants never borrow across identities.
    assert key(1, 0) not in filled and key(0, 1, "d__blur") not in filled

    filled, _ = align_unsampled(keys, scores, sampled=sampled, max_frames=1)
    assert key(0, 5) not in filled  # two frames away
    filled, _ = align_unsampled(
        [key(0, 1)], {key(0, 0): 0.1, key(0, 2): 0.9},
        sampled={key(0, 0), key(0, 2)}, max_frames=1,
    )
    assert filled[key(0, 1)] == 0.1  # tie -> earlier frame


# --------------------------------------------------------------------------- #
# sidecar adapter with a prompted backend
# --------------------------------------------------------------------------- #


class _AlternatingSegmenter:
    """Even calls: the pot is detected; odd calls: nothing above threshold.

    The door never clears the detection threshold but leaves a raw score; the
    gripper is never found.
    """

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, images, prompts):
        out = []
        for frame in images:
            found = self.calls % 2 == 0
            self.calls += 1
            mask = np.zeros(frame.shape[:2], dtype=bool)
            mask[10:20, 10:20] = True
            entry = {PROMPT_SCORES_KEY: {"object": {"the door": 0.1 if found else 0.05}}}
            if found:
                entry["object"] = {"mask": mask, "score": 0.7}
                entry[PROMPT_SCORES_KEY]["object"]["the pot"] = 0.7
            out.append(entry)
        return out


ENTITIES = [
    PerceptionEntityConfig("pot", "object", "detection", importance=1.0, critical=True,
                           prompt="the pot"),
    PerceptionEntityConfig("door", "object", "detection", importance=0.7, prompt="the door"),
    PerceptionEntityConfig("gripper", "gripper", "detection", importance=0.7),
]


def _prompted_sidecar(source, dataset_cfg, episodes, *, stride=2):
    backend = PromptedSegmentationBackend(
        _AlternatingSegmenter(),
        prompts={"object": ["the pot", "the door"], "gripper": ["the gripper"]},
    )
    scorer = VisibilityScorer(VisibilityConfig(), source.schema, backend=backend)
    visibility = scorer.score(scorer.collect(source, episodes, stride=stride))
    reliability = ReliabilityScorer(ReliabilityConfig(), source.schema, dataset_cfg).score(
        [source.read_lowdim(e) for e in episodes]
    )
    return build_sidecar(
        source.dataset_id, visibility=visibility, reliability=reliability, meta={"stride": stride}
    )


def test_sidecar_rows_keep_strided_missed_and_scored_apart(source, dataset_cfg):
    sidecar = _prompted_sidecar(source, dataset_cfg, [0])
    camera = dataset_cfg.cameras[0].key
    rows = observations_from_score_sidecar(sidecar, cameras=[camera], entities=ENTITIES)
    by = {(TransitionID.parse(r.key).frame_index, r.entity_id): r for r in rows}

    # Odd frames were never shown to the model (stride 2).
    assert all(by[(1, e.entity_id)].missing_reason == NOT_SAMPLED for e in ENTITIES)
    # Frame 0: pot detected; door below threshold but scored; gripper missed.
    assert by[(0, "pot")].raw_confidence == pytest.approx(0.7)
    assert by[(0, "door")].raw_confidence == pytest.approx(0.1)
    assert by[(0, "gripper")].missing_reason == NOT_DETECTED
    # Frame 2: the model ran and found no object at all.
    assert by[(2, "pot")].missing_reason == NOT_DETECTED
    assert by[(2, "door")].raw_confidence == pytest.approx(0.05)


def test_entities_must_not_share_a_score_column(source, dataset_cfg):
    sidecar = _prompted_sidecar(source, dataset_cfg, [0])
    camera = dataset_cfg.cameras[0].key
    twins = [
        PerceptionEntityConfig("a", "object", "detection"),
        PerceptionEntityConfig("b", "object", "detection"),
    ]
    with pytest.raises(ValueError, match="same role/prompt"):
        observations_from_score_sidecar(sidecar, cameras=[camera], entities=twins)
    unknown = [PerceptionEntityConfig("x", "object", "detection", prompt="a spoon")]
    with pytest.raises(ValueError, match="not among the backend prompts"):
        observations_from_score_sidecar(sidecar, cameras=[camera], entities=unknown)


def test_null_backend_scores_are_unknown_not_failures(source, dataset_cfg):
    scorer = VisibilityScorer(VisibilityConfig(), source.schema)  # null backend
    visibility = scorer.score(scorer.collect(source, [0], stride=1))
    sidecar = build_sidecar(source.dataset_id, visibility=visibility)
    camera = dataset_cfg.cameras[0].key
    rows = observations_from_score_sidecar(sidecar, cameras=[camera])
    assert {r.missing_reason for r in rows} == {MODEL_NOT_RUN}


# --------------------------------------------------------------------------- #
# label-free report
# --------------------------------------------------------------------------- #


def test_paired_shift_compares_each_variant_with_its_clean_twin():
    q = {
        key(1, 0): 0.8,
        key(1, 0, "d__blur"): 0.3,
        key(1, 0, "d__noise"): 0.8,
        key(1, 1, "d__blur"): float("nan"),
        key(0, 0, "d__blur"): 0.0,  # train split: excluded
        key(0, 0): 1.0,
    }
    splits = {k: ("train" if TransitionID.parse(k).episode_index == 0 else "val") for k in q}
    shift = paired_condition_shift(q, splits=splits)
    assert shift["blur"]["n_pairs"] == 1 and shift["blur"]["mean_delta"] == pytest.approx(-0.5)
    assert shift["blur"]["n_unpaired"] == 1
    assert shift["noise"]["mean_delta"] == pytest.approx(0.0)

    rows = _normalized([obs(key(1, 0), raw=0.8), obs(key(1, 1), raw=None, reason=NOT_DETECTED)])
    report = confidence_report(rows, q)
    assert report["labels_used"] is False
    assert report["coverage"]["overall"]["scored"] == 1
    assert report["coverage"]["overall"]["failure"] == 1


# --------------------------------------------------------------------------- #
# CLI end to end
# --------------------------------------------------------------------------- #


def test_confidence_score_command_attaches_aligned_label_free_q(
    tmp_path, config, source, dataset_cfg, capsys
):
    from svdt.cli import main

    config.paths.manifest_dir = str(tmp_path)
    config.paths.sidecar_root = str(tmp_path / "sidecars")
    config.eval.output_dir = str(tmp_path / "eval")
    config.confidence.observations_path = str(tmp_path / "obs__{dataset}.jsonl")
    config.confidence.predictions_path = str(tmp_path / "none__{dataset}.csv")
    config.confidence.min_reference_samples = 2
    config.confidence.entities = [ENTITIES[0], ENTITIES[1]]
    cfg_path = dump_config(config, tmp_path / "config.yaml")

    episodes = source.episode_indices()
    save_split(make_split(episodes, config.split, dataset_id=source.dataset_id), tmp_path)
    save_sidecar(_prompted_sidecar(source, dataset_cfg, episodes), tmp_path / "sidecars")

    assert main(["confidence-score", "-c", str(cfg_path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["labels_used"] is False
    assert payload["normalizers_fitted"] == 2
    assert payload["q_perception_aligned"] > 0

    sidecar = load_sidecar(tmp_path / "sidecars", source.dataset_id)
    frames = np.asarray(sidecar.frame_index)
    aligned = sidecar.flags["q_perception_aligned"]
    # Every odd (unsampled) frame borrowed from an even neighbour, and is flagged.
    assert aligned[frames % 2 == 1].all() and not aligned[frames % 2 == 0].any()
    src = sidecar.raw["q_perception_source_frame"][aligned]
    assert (np.abs(src - frames[aligned]) == 1).all()
    # The pot is critical: its misses (every other sampled frame) read as q = 0.
    q = sidecar.q_perception
    assert np.isfinite(q).all()
    assert (q[frames % 4 == 2] < 1e-6).all() and (q[frames % 4 == 0] > 0.5).all()

    result = compute_weights(
        WeightingConfig(method="perception_reliability"),
        keys=sidecar.keys, c=sidecar.c, q_perception=sidecar.q_perception,
    )
    assert result.meta["uses_perception"]
