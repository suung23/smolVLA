"""Paired comparison against the clean twin frame (E4). Numpy only."""

from __future__ import annotations

import numpy as np
import pytest

from svdt.eval.paired import (
    CONTROL_CLEAN_EPISODES,
    CONTROL_UNTOUCHED_FRAMES,
    match_to_clean,
    paired_score_report,
    paired_stats,
)
from svdt.ids import make_keys
from svdt.scoring.sidecar import ScoreSidecar

N_FR = 20


def _sidecar(dataset_id, episodes, v, q, frames=None):
    frames = np.arange(N_FR) if frames is None else np.asarray(frames)
    ep = np.repeat(np.asarray(episodes), frames.size)
    fr = np.tile(frames, len(episodes))
    return ScoreSidecar(
        dataset_id=dataset_id,
        keys=make_keys(dataset_id, ep, fr),
        episode_index=ep,
        frame_index=fr,
        v=np.asarray(v, dtype=np.float32),
        q_perception=np.asarray(q, dtype=np.float32),
        components={"q_image": np.asarray(v, dtype=np.float32)},
    )


def _setup():
    """Clean repo: sources 10..15 as episodes 0..5. Variant: the same sources in a
    different order; episodes 0-2 carry an occluder on frames 5..9."""
    clean_map = {str(i): {"source_episode_id": 10 + i, "source_start_frame": 5, "visual": None, "action": None} for i in range(6)}
    order = [13, 10, 15, 11, 12, 14]  # variant episode -> source
    variant_map = {
        str(i): {"source_episode_id": src, "source_start_frame": 5, "visual": "object" if i < 3 else None, "action": None}
        for i, src in enumerate(order)
    }
    rng = np.random.default_rng(0)
    base_v = rng.uniform(0.6, 0.9, (6, N_FR))  # indexed by clean episode
    base_q = rng.uniform(0.6, 0.9, (6, N_FR))
    clean = _sidecar("clean", range(6), base_v.ravel(), base_q.ravel())

    var_v = np.stack([base_v[src - 10] for src in order])
    var_q = np.stack([base_q[src - 10] for src in order])
    drops = np.array([0.30, 0.40, 0.50])
    var_q[:3, 5:10] -= drops[:, None]  # confidence reacts to the occluder
    var_v[:3, 5:10] -= 0.01  # image quality barely does
    variant = _sidecar("var", range(6), var_v.ravel(), var_q.ravel())
    keys = make_keys("var", np.repeat(np.arange(3), 5), np.tile(np.arange(5, 10), 3))
    manifest = {"variants": [{"spec_name": "v1_object_occlusion", "axis": "visual", "affected_transitions": [str(k) for k in keys]}]}
    return variant, clean, variant_map, clean_map, manifest


def test_matching_follows_the_source_episode_not_the_episode_index():
    variant, clean, vmap, cmap, _ = _setup()
    pos, counts = match_to_clean(variant, clean, vmap, cmap)
    assert counts["n_matched"] == len(variant)
    # variant episode 0 is source 13 = clean episode 3
    assert np.array_equal(clean.episode_index[pos[:N_FR]], np.full(N_FR, 3))
    assert np.array_equal(clean.frame_index[pos[:N_FR]], np.arange(N_FR))


def test_matching_respects_the_frame_offset():
    variant, clean, vmap, cmap, _ = _setup()
    cmap = {k: dict(v, source_start_frame=3) for k, v in cmap.items()}  # clean trimmed less
    pos, counts = match_to_clean(variant, clean, vmap, cmap)
    # variant frame f is source frame f+5 = clean frame f+2; the last two fall off the end
    assert clean.frame_index[pos[0]] == 2
    assert counts["n_frame_not_scored_in_clean"] == 6 * 2


def test_report_attributes_the_drop_to_the_right_score():
    variant, clean, vmap, cmap, manifest = _setup()
    rep = paired_score_report(variant, clean, variant_map=vmap, clean_map=cmap, manifest=manifest)
    occ = rep["groups"]["v1_object_occlusion"]
    assert occ["n_frames_matched"] == 15
    q, v = occ["scores"]["q_perception"], occ["scores"]["v"]
    assert q["mean_difference"] == pytest.approx(-0.4, abs=1e-5)
    assert q["n_episodes"] == 3 and q["excludes_zero"] is True
    assert q["fraction_frames_decreased"] == 1.0
    assert v["mean_difference"] == pytest.approx(-0.01, abs=1e-5)
    assert abs(q["mean_difference"]) > 10 * abs(v["mean_difference"])
    # controls: identical frames give no difference
    for group in (CONTROL_CLEAN_EPISODES, CONTROL_UNTOUCHED_FRAMES):
        stats = rep["groups"][group]["scores"]["q_perception"]
        assert stats["mean_difference"] == pytest.approx(0.0, abs=1e-6)
    assert rep["groups"][CONTROL_CLEAN_EPISODES]["n_frames_matched"] == 3 * N_FR
    assert rep["groups"][CONTROL_UNTOUCHED_FRAMES]["n_frames_matched"] == 3 * (N_FR - 5)
    assert rep["control_check"]["passed"] is True


def test_control_check_flags_irreproducible_scoring():
    variant, clean, vmap, cmap, manifest = _setup()
    variant.q_perception = variant.q_perception * 0.9  # e.g. a different normalisation scale
    rep = paired_score_report(variant, clean, variant_map=vmap, clean_map=cmap, manifest=manifest)
    assert rep["control_check"]["passed"] is False
    assert "q_perception" in rep["control_check"]["scores_differing_on_identical_episodes"]


def test_strided_sidecars_and_unscored_manifest_frames():
    variant, clean, vmap, cmap, manifest = _setup()
    keep_v = variant.frame_index % 5 == 0
    keep_c = clean.frame_index % 5 == 0
    rep = paired_score_report(
        variant.subset(keep_v), clean.subset(keep_c), variant_map=vmap, clean_map=cmap, manifest=manifest
    )
    occ = rep["groups"]["v1_object_occlusion"]
    assert occ["n_frames_matched"] == 3  # frame 5 of three episodes
    assert occ["n_manifest_frames_not_scored"] == 12


def test_errors_and_edge_cases():
    variant, clean, vmap, cmap, manifest = _setup()
    with pytest.raises(ValueError, match="not present in both"):
        paired_score_report(variant, clean, variant_map=vmap, clean_map=cmap, manifest=manifest, series=["nope"])
    other = {k: dict(v, source_episode_id=99) for k, v in cmap.items()}
    with pytest.raises(ValueError, match="no frame of the variant"):
        paired_score_report(variant, clean, variant_map=vmap, clean_map=other, manifest=manifest)
    assert paired_stats(np.array([np.nan]), np.array([0]))["status"] == "no_finite_pairs"
    one = paired_stats(np.array([-0.2, -0.4]), np.array([0, 0]))
    assert one["n_episodes"] == 1 and one["ci95_episode_bootstrap"] is None and one["excludes_zero"] is False
