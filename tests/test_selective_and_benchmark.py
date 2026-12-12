"""Camera-level selection (contribution 3), v1 recipe ops, rollout registry.

Nothing here needs torch, lerobot, a GPU or the network.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from svdt.config import Config, SelectiveInputConfig, WeightingConfig, from_dict
from svdt.data.corrupt import CorruptionError, apply_action_ops, apply_image_ops, validate_ops
from svdt.data.backends import LowDimEpisode
from svdt.ids import make_keys
from svdt.scoring.sidecar import ScoreSidecar
from svdt.weighting.sample_weighter import TrustSampleWeighter
from svdt.weighting.selective import (
    CameraGate,
    camera_trust,
    fill_nearest_within_episode,
    selective_weights,
    trust_keep_mask,
)

HIGH = "observation.images.cam_high"
LEFT = "observation.images.cam_left_wrist"


def _sidecar(n_ep: int = 2, n_fr: int = 10) -> ScoreSidecar:
    ep = np.repeat(np.arange(n_ep), n_fr)
    fr = np.tile(np.arange(n_fr), n_ep)
    n = ep.size
    iq_high = np.full(n, 0.9, dtype=np.float32)
    iq_high[(ep == 0) & (fr >= 5)] = 0.1  # overhead view ruined late in episode 0
    iq_left = np.full(n, 0.8, dtype=np.float32)
    return ScoreSidecar(
        dataset_id="toy",
        keys=make_keys("toy", ep, fr),
        episode_index=ep,
        frame_index=fr,
        v=np.full(n, 0.5, dtype=np.float32),
        c=np.where(fr == 3, 0.2, 1.0).astype(np.float32),
        raw={f"q_image_quality__{HIGH}": iq_high, f"q_image_quality__{LEFT}": iq_left},
    )


def _cfg(**kw) -> SelectiveInputConfig:
    base = {"gating": "trust", "threshold": 0.5, "beta_perception": 0.0}
    base.update(kw)
    return SelectiveInputConfig(**base)


def test_nearest_fill_stays_within_episode():
    vals = np.array([np.nan, 1.0, np.nan, np.nan, 5.0, np.nan, np.nan])
    ep = np.array([0, 0, 0, 0, 0, 1, 1])
    fr = np.array([0, 1, 2, 3, 4, 0, 1])
    out, filled = fill_nearest_within_episode(vals, ep, fr)
    assert out[:5].tolist() == [1.0, 1.0, 1.0, 5.0, 5.0]  # tie at frame 2 -> earlier frame
    assert np.isnan(out[5:]).all()  # episode 1 has no evidence: never borrowed across episodes
    assert filled.tolist() == [True, False, True, True, False, False, False]


def test_trust_gate_masks_only_the_bad_camera():
    sc = _sidecar()
    trust = camera_trust(sc, [HIGH, LEFT], _cfg())
    keep = trust_keep_mask(trust, _cfg())
    bad = (sc.episode_index == 0) & (sc.frame_index >= 5)
    assert (~keep[:, 0] == bad).all()
    assert keep[:, 1].all()


def test_strided_detector_frames_are_filled_not_zeroed():
    # `svdt score --stride 5` writes evidence -1 (not sampled) on the frames in
    # between; those must borrow the nearest scored frame, not count as misses.
    sc = _sidecar(n_ep=1, n_fr=10)
    n = len(sc)
    sampled = (sc.frame_index % 5) == 0
    nan = np.float32(np.nan)
    for cam in (HIGH, LEFT):
        sc.raw[f"q_image_quality__{cam}"] = np.where(sampled, 0.9, nan).astype(np.float32)
        sc.raw[f"seg_confidence__object__{cam}"] = np.where(sampled, 0.5, nan).astype(np.float32)
        sc.raw[f"seg_evidence__object__{cam}"] = np.where(sampled, 1.0, -1.0).astype(np.float32)
    # a genuine miss on a sampled frame stays evidence of absence
    sc.raw[f"seg_evidence__object__{HIGH}"][5] = 0.0
    cfg = _cfg(beta_perception=0.5, beta_image_quality=0.5)
    trust = camera_trust(sc, [HIGH, LEFT], cfg)
    assert np.isfinite(trust.u).all()
    assert np.allclose(trust.u[:, 1], 0.95)  # (0.9 + 1.0) / 2 on every frame
    # frames 0-2 are nearest to sampled frame 0, frames 3-9 to the miss at frame 5
    assert np.allclose(trust.u[:3, 0], 0.95)
    assert np.allclose(trust.u[3:, 0], 0.45)  # miss -> perception 0, image quality 0.9
    keep = trust_keep_mask(trust, cfg)
    assert keep[:, 1].all()
    assert keep[:, 0].tolist() == [True] * 3 + [False] * (n - 3)


def test_best_camera_is_always_kept():
    sc = _sidecar()
    sc.raw[f"q_image_quality__{LEFT}"] = np.full(len(sc), 0.05, dtype=np.float32)
    keep = trust_keep_mask(camera_trust(sc, [HIGH, LEFT], _cfg()), _cfg())
    assert keep.any(axis=1).all()


def test_selective_weights_use_kept_views_and_step_reliability():
    sc = _sidecar()
    cfg = _cfg()
    trust = camera_trust(sc, [HIGH, LEFT], cfg)
    res = selective_weights(WeightingConfig(method="selective", w_min=0.15), sc, trust, trust_keep_mask(trust, cfg))
    bad = (sc.episode_index == 0) & (sc.frame_index >= 5)
    # Occluded overhead view is masked, so w_obs comes from the wrist view alone (0.8),
    # not from the all-camera mean (0.45) that would penalise the whole sample.
    assert np.allclose(res.w[bad], 0.8)
    assert np.allclose(res.w[~bad], 0.85)
    assert np.allclose(res.w_action[sc.frame_index == 3], 0.2)
    assert res.meta["mask_rate_by_camera"][HIGH] == pytest.approx(bad.mean())


def test_weighter_and_gate_agree():
    sc = _sidecar()
    cfg = _cfg()
    weighter = TrustSampleWeighter(
        sc, WeightingConfig(method="selective"), chunk_size=4, selective=cfg, cameras=[HIGH, LEFT]
    )
    assert weighter.per_step
    gate = CameraGate(cfg, cameras=[HIGH, LEFT], sidecar=sc)
    batch = {
        "episode_index": np.array([0, 0, 1]),
        "frame_index": np.array([2, 7, 7]),
        "action_is_pad": np.zeros((3, 4), dtype=bool),
        HIGH: np.ones((3, 3, 4, 4), dtype=np.float32),
        LEFT: np.ones((3, 3, 4, 4), dtype=np.float32),
    }
    stats = gate.apply(batch)
    assert batch[HIGH][1].max() == 0.0  # ep0 frame7: overhead masked
    assert batch[HIGH][0].min() == 1.0 and batch[HIGH][2].min() == 1.0
    assert batch[LEFT].min() == 1.0
    assert stats["mask_rate__cam_high"] == pytest.approx(1 / 3, abs=1e-3)
    w, _ = weighter.compute_batch_weights(batch)
    w = np.asarray(w)
    assert w.shape == (3, 4)
    assert w[1, 0] == pytest.approx(0.8)


def test_random_gate_matches_trust_rate():
    sc = _sidecar(n_ep=4, n_fr=50)
    cfg = _cfg(gating="random", seed=3)
    gate = CameraGate(cfg, cameras=[HIGH, LEFT], sidecar=sc)
    keep = gate.keep_for(np.zeros(20000, dtype=int), np.zeros(20000, dtype=int))
    expected = gate.drop_rate[HIGH]
    assert expected == pytest.approx(45 / 200)
    assert (~keep[:, 0]).mean() == pytest.approx(expected, abs=0.02)
    assert gate.drop_rate[LEFT] == 0.0


def test_config_requires_trust_gate_for_selective_weighting():
    data = {"weighting": {"method": "selective"}, "selective_input": {"gating": "off"}}
    with pytest.raises(ValueError, match="gating: trust"):
        from_dict(Config, data).validate()
    data["selective_input"]["gating"] = "trust"
    from_dict(Config, data).validate()


def test_missing_camera_column_is_named():
    sc = _sidecar()
    with pytest.raises(ValueError, match="q_image_quality__observation.images.nope"):
        camera_trust(sc, ["observation.images.nope"], _cfg())


# --------------------------------------------------------------------------- #
# v1 recipe ops
# --------------------------------------------------------------------------- #


def test_new_op_params_are_optional_and_do_not_change_old_specs():
    assert validate_ops([{"type": "blur"}]) == [{"type": "blur", "sigma": 2.0}]
    with pytest.raises(CorruptionError, match="basis"):
        validate_ops([{"type": "action_noise", "basis": "weird"}])
    with pytest.raises(CorruptionError, match="cameras"):
        validate_ops([{"type": "blur", "cameras": "cam_high"}])


def test_image_op_respects_camera_scope():
    imgs = np.full((2, 32, 32, 3), 40, dtype=np.uint8)
    ops = validate_ops([{"type": "haze", "density": 0.3, "cameras": [HIGH]}])
    hit = apply_image_ops(imgs, ops, seed=1, frame_index=np.arange(2), affected=np.ones(2, bool), camera_key=HIGH)
    miss = apply_image_ops(imgs, ops, seed=1, frame_index=np.arange(2), affected=np.ones(2, bool), camera_key=LEFT)
    assert hit.mean() > imgs.mean()
    assert (miss == imgs).all()
    assert hit.max() <= int(40 + 0.3 * (235 - 40)) + 1  # alpha capped at density


def test_outlier_joints_per_frame_and_range_basis():
    rng = np.random.default_rng(0)
    action = rng.normal(size=(200, 14)).astype(np.float32)
    ep = LowDimEpisode(
        dataset_id="toy",
        episode_index=0,
        frame_index=np.arange(200),
        timestamp=np.arange(200) / 50.0,
        state=action.copy(),
        action=action.copy(),
    )
    ops = validate_ops([{"type": "action_outlier", "magnitude": 0.15, "fraction": 0.1, "basis": "range", "joints_per_frame": 2}])
    out, modified, detail = apply_action_ops(ep, ops, np.arange(200), seed=0)
    changed = np.abs(out.action - action) > 1e-6
    assert modified.sum() == 20
    per_row = changed[modified].sum(axis=1)
    assert per_row.min() >= 1 and per_row.max() <= 2
    rng_scale = np.percentile(action, 95, axis=0) - np.percentile(action, 5, axis=0)
    jumps = np.abs(out.action - action)[changed] / np.broadcast_to(rng_scale, action.shape)[changed]
    assert np.allclose(jumps, 0.15, atol=1e-4)
    assert detail["action_outlier"]["basis"] == "range"


# --------------------------------------------------------------------------- #
# benchmark registry
# --------------------------------------------------------------------------- #


def test_sim_benchmark_registered_and_cabinet_refused():
    from svdt.eval.rollout import check_rollout_support, resolve_rollout_env, wilson_interval

    env_type, kwargs = resolve_rollout_env("lerobot/aloha_sim_insertion_human", None, None)
    assert env_type == "aloha" and kwargs["task"] == "AlohaInsertion-v0"
    assert check_rollout_support("robotvision-vla/aloha-cabinet-v1-train_both").status == "not_available"
    with pytest.raises(RuntimeError, match="no rollout environment"):
        resolve_rollout_env("robotvision-vla/aloha-cabinet-v1-test", None, None)
    lo, hi = wilson_interval(0, 50)
    assert lo == 0.0 and 0.0 < hi < 0.1


def test_team_manifest_from_episode_map(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa

    from svdt.data.team_hub import build_team_manifest

    def repo(name, episode_map, actions, settings=None):
        root = tmp_path / name
        (root / "data" / "chunk-000").mkdir(parents=True)
        (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
        (root / "source_episode_map.json").write_text(json.dumps(episode_map))
        if settings is not None:
            (root / "build_settings.json").write_text(json.dumps(settings))
        eps, frs, acts = [], [], []
        for e, a in actions.items():
            eps += [e] * len(a)
            frs += list(range(len(a)))
            acts += [list(map(float, r)) for r in a]
        pq.write_table(
            pa.table({"episode_index": eps, "frame_index": frs, "action": acts}),
            root / "data" / "chunk-000" / "file-000.parquet",
        )
        pq.write_table(
            pa.table({"episode_index": list(actions), "length": [len(a) for a in actions.values()]}),
            root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
        )
        return root

    base = np.zeros((20, 2))
    noisy = base.copy()
    noisy[4:7] += 1.0
    clean = repo("clean", {"0": {"source_episode_id": 3, "source_start_frame": 5, "visual": None, "action": None}}, {0: base})
    variant = repo(
        "both",
        {
            "0": {"source_episode_id": 3, "source_start_frame": 5, "visual": "object", "action": "noise"},
        },
        {0: noisy},
        settings={"settings": {"visual_frames": 6}, "visual_anchors": {"3": {"start_frame": 10, "length": 6}}},
    )
    m = build_team_manifest(variant, dataset_id="toy_both", clean_root=clean)
    by = {v["spec_name"]: v for v in m["variants"]}
    assert by["v1_action_noise"]["affected_frames"]["0"] == [4, 5, 6]
    # anchor 10..16 in source frames -> 5..11 in dataset frames (5 trimmed)
    assert by["v1_object_occlusion"]["affected_frames"]["0"] == list(range(5, 11))
    assert m["warnings"] == []
