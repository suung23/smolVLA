"""Time-aligned visual trust and the min / visibility options of the camera gate."""

from __future__ import annotations

import numpy as np
import pytest

from svdt.config import SelectiveInputConfig
from svdt.ids import make_keys
from svdt.scoring.sidecar import ScoreSidecar
from svdt.scoring.visual_trust import apply_visual_trust, time_bin_ratio
from svdt.weighting.selective import camera_trust, trust_keep_mask

HIGH = "observation.images.cam_high"
LEFT = "observation.images.cam_left_wrist"


def _sidecar(n_ep: int = 6, n_fr: int = 40, stride: int = 2) -> ScoreSidecar:
    ep = np.repeat(np.arange(n_ep), n_fr)
    fr = np.tile(np.arange(n_fr), n_ep)
    n = ep.size
    sampled = fr % stride == 0
    # The scene itself changes over the task: late frames are naturally twice
    # as sharp. Episode 0 is hazy throughout (0.4x the sharpness score, twice as bright).
    base_lap = np.where(fr >= n_fr // 2, 200.0, 100.0)
    lap = base_lap * np.where(ep == 0, 0.16, 1.0)
    bright = np.where(ep == 0, 0.8, 0.4)
    nan = np.nan
    raw = {}
    for cam in (HIGH, LEFT):
        raw[f"raw_laplacian_var__{cam}"] = np.where(sampled, lap if cam == HIGH else base_lap, nan)
        raw[f"raw_mean_brightness__{cam}"] = np.where(sampled, bright if cam == HIGH else 0.4, nan)
        raw[f"q_image_quality__{cam}"] = np.where(sampled, 0.5, nan)
    comps = {
        "q_object": np.where(sampled, 0.8, nan),
        "q_gripper": np.where(sampled, 0.8, nan),
        "q_image_quality": np.where(sampled, 0.5, nan),
    }
    return ScoreSidecar(
        dataset_id="toy", keys=make_keys("toy", ep, fr), episode_index=ep, frame_index=fr,
        v=np.where(sampled, 0.6, nan), c=np.ones(n), q_perception=np.full(n, 0.9),
        components=comps, raw=raw,
    )


def _visibility(sc: ScoreSidecar) -> ScoreSidecar:
    # Episode 1 has an occluder in front of the pot for frames 10-19.
    vis = np.full(len(sc), 0.6)
    vis[(sc.episode_index == 1) & (sc.frame_index >= 10) & (sc.frame_index < 20)] = 0.15
    vis[sc.frame_index % 2 == 1] = np.nan
    return ScoreSidecar(
        dataset_id="toy__sam", keys=sc.keys, episode_index=sc.episode_index,
        frame_index=sc.frame_index, raw={f"seg_visible__object__{HIGH}": vis},
    )


LAMBDAS = {"q_object": 0.375, "q_gripper": 0.3125, "q_image_quality": 0.3125}


def test_time_bin_ratio_removes_scene_change():
    sc = _sidecar()
    r, meta = time_bin_ratio(sc.raw[f"raw_laplacian_var__{LEFT}"], sc.frame_index, bin_frames=10)
    ok = np.isfinite(r)
    assert np.allclose(r[ok], 1.0)  # the wrist view changes with the task, not with corruption
    assert meta["n_bins"] == 4


def test_clarity_flags_hazy_episode_only_and_fills_stride():
    out = apply_visual_trust(_sidecar(), [HIGH, LEFT], lambdas=LAMBDAS, bin_frames=10)
    q = out.raw[f"q_image_quality__{HIGH}"]
    assert np.isfinite(q).all()
    hazy = out.episode_index == 0
    assert q[hazy].max() < 0.5 and q[~hazy].min() == pytest.approx(1.0)
    assert np.allclose(out.raw[f"q_image_quality__{LEFT}"], 1.0)
    assert np.allclose(out.raw[f"q_image_quality_abs__{HIGH}"][::2], 0.5)
    assert np.isfinite(out.v).all() and out.v[hazy].max() < out.v[~hazy].min()


def test_visibility_becomes_perception_and_min_gate_masks_both_failures():
    sc = _sidecar()
    out = apply_visual_trust(
        sc, [HIGH, LEFT], lambdas=LAMBDAS, visibility=_visibility(sc),
        perception_camera=HIGH, bin_frames=10,
    )
    occl = (out.episode_index == 1) & (out.frame_index >= 10) & (out.frame_index < 20)
    q = out.q_perception
    assert np.isfinite(q).all() and q[occl].max() < 0.5 and q[~occl].min() == pytest.approx(1.0)
    assert np.allclose(out.raw["q_perception_detector"], 0.9)

    cfg = SelectiveInputConfig(gating="trust", threshold=0.5, perception_source="visibility", combine="min")
    trust = camera_trust(out, [HIGH, LEFT], cfg)
    keep = trust_keep_mask(trust, cfg)
    hazy = out.episode_index == 0
    assert (~keep[:, 0] == (hazy | occl)).all()  # steam or occluder -> overhead masked
    assert keep[:, 1].all()  # wrist never masked

    mean_cfg = SelectiveInputConfig(gating="trust", threshold=0.5, perception_source="visibility")
    mean_keep = trust_keep_mask(camera_trust(out, [HIGH, LEFT], mean_cfg), mean_cfg)
    assert mean_keep[occl, 0].all()  # a mean lets the clear image hide the occluder


def test_robust_threshold_masks_cameras_unusual_for_themselves():
    rng = np.random.default_rng(0)
    from svdt.weighting.selective import CameraTrust, camera_thresholds

    u = np.clip(rng.normal(0.95, 0.02, size=(1000, 2)), 0, 1)
    u[:50, 0] = 0.8  # a few clearly degraded overhead frames, still far above 0.5
    trust = CameraTrust(cameras=[HIGH, LEFT], u=u)
    absolute = SelectiveInputConfig(gating="trust", threshold=0.5)
    assert trust_keep_mask(trust, absolute).all()
    robust = SelectiveInputConfig(gating="trust", threshold_mode="robust", robust_k=3.0)
    th = camera_thresholds(trust, robust)
    assert 0.85 < th[0] < 0.95
    keep = trust_keep_mask(trust, robust)
    assert (~keep[:50, 0]).all() and keep[50:, 0].mean() > 0.99 and keep[:, 1].mean() > 0.99


def test_selective_config_rejects_unknown_options():
    with pytest.raises(ValueError):
        SelectiveInputConfig(combine="max").validate()
    with pytest.raises(ValueError):
        SelectiveInputConfig(perception_source="vlm").validate()
    with pytest.raises(ValueError):
        SelectiveInputConfig(threshold_mode="quantile").validate()


def test_either_thresholds_each_term_on_its_own():
    """A wide-spread term (visibility) must not loosen the other term's threshold."""
    n_ep, n_fr = 40, 20
    ep = np.repeat(np.arange(n_ep), n_fr)
    fr = np.tile(np.arange(n_fr), n_ep)
    rng = np.random.default_rng(1)
    clarity = np.clip(rng.normal(0.97, 0.01, ep.size), 0, 1)
    clarity[ep == 0] = 0.85  # steam: clearly unusual for clarity, still above the spread of visibility
    vis = np.clip(rng.uniform(0.5, 1.0, ep.size), 0, 1)
    vis[(ep == 1) & (fr < 5)] = 0.0  # occluder
    sc = ScoreSidecar(
        dataset_id="toy", keys=make_keys("toy", ep, fr), episode_index=ep, frame_index=fr,
        v=np.ones(ep.size), c=np.ones(ep.size), q_perception=np.ones(ep.size),
        raw={f"q_image_quality__{HIGH}": clarity, f"seg_visibility__object__{HIGH}": vis,
             f"q_image_quality__{LEFT}": np.clip(rng.normal(0.97, 0.01, ep.size), 0, 1)},
    )
    base = dict(gating="trust", perception_source="visibility", perception_roles=["object"],
                threshold_mode="robust", robust_k=3.0)
    steam, occl = ep == 0, (ep == 1) & (fr < 5)
    mn = SelectiveInputConfig(combine="min", **base)
    keep_min = trust_keep_mask(camera_trust(sc, [HIGH, LEFT], mn), mn)[:, 0]
    assert keep_min[steam].all()  # the min's threshold sits inside the visibility spread
    ei = SelectiveInputConfig(combine="either", **base)
    trust = camera_trust(sc, [HIGH, LEFT], ei)
    assert set(trust.terms) == {"image_quality", "perception"}
    keep = trust_keep_mask(trust, ei)[:, 0]
    assert (~keep[steam]).all() and (~keep[occl]).all()
    assert keep[~(steam | occl)].mean() > 0.97


def test_robust_threshold_survives_ties_at_the_clip():
    from svdt.weighting.selective import CameraTrust, camera_thresholds

    rng = np.random.default_rng(2)
    u = np.ones((1000, 1))
    u[:400, 0] = np.clip(rng.normal(0.9, 0.03, 400), 0, 1)  # 60% clipped at 1 -> MAD = 0
    th = camera_thresholds(CameraTrust(cameras=[HIGH], u=u),
                           SelectiveInputConfig(gating="trust", threshold_mode="robust"))
    assert 0.5 < th[0] < 0.9
