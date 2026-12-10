"""Oracle / shuffled / small-loss baselines and the offline policy-eval maths.

Nothing here needs torch, lerobot, a GPU or the network.
"""

from __future__ import annotations

import numpy as np
import pytest

from svdt.config import Config, WeightingConfig, from_dict
from svdt.eval.policy_eval import (
    ChunkErrorAccumulator,
    paired_episode_difference,
    resolve_eval_dataset,
)
from svdt.ids import make_keys
from svdt.scoring.sidecar import ScoreSidecar
from svdt.weighting.sample_weighter import TrustSampleWeighter
from svdt.weighting.weights import (
    compute_weights,
    oracle_weights,
    shuffle_weight_result,
    small_loss_batch_weights,
    weight_report,
)


def _sidecar(n_ep: int = 2, n_fr: int = 10) -> ScoreSidecar:
    ep = np.repeat(np.arange(n_ep), n_fr)
    fr = np.tile(np.arange(n_fr), n_ep)
    rng = np.random.default_rng(0)
    return ScoreSidecar(
        dataset_id="toy",
        keys=make_keys("toy", ep, fr),
        episode_index=ep,
        frame_index=fr,
        v=rng.uniform(0.2, 1.0, ep.size).astype(np.float32),
        c=rng.uniform(0.2, 1.0, ep.size).astype(np.float32),
    )


def _manifest(sc: ScoreSidecar) -> dict:
    keys = [str(k) for k in sc.keys]
    return {
        "variants": [
            {"spec_name": "v1_steam", "axis": "visual", "affected_transitions": keys[0:4]},
            # no axis field: derived from the ops (svdt corrupt / export manifests)
            {"spec_name": "noise", "ops": [{"type": "action_noise"}], "affected_transitions": keys[2:6] + ["other|000000|0000000"]},
        ]
    }


# --------------------------------------------------------------------------- #
# oracle
# --------------------------------------------------------------------------- #


def test_oracle_separates_observation_and_action_axes():
    sc = _sidecar()
    res = oracle_weights(WeightingConfig(method="oracle", w_min=0.1), keys=sc.keys, manifest=_manifest(sc))
    assert np.allclose(res.w[:4], 0.1) and np.allclose(res.w[4:], 1.0)
    assert np.allclose(res.w_action[2:6], 0.1)
    assert np.allclose(res.w_action[:2], 1.0) and np.allclose(res.w_action[6:], 1.0)
    assert res.meta["n_visual_corrupted"] == 4 and res.meta["n_action_corrupted"] == 4
    assert res.meta["n_manifest_keys_not_in_dataset"] == 1
    assert res.meta["uses_corruption_labels"] is True


def test_oracle_refuses_a_manifest_for_another_dataset():
    sc = _sidecar()
    other = {"variants": [{"spec_name": "x", "axis": "visual", "affected_transitions": ["else|000000|0000001"]}]}
    with pytest.raises(ValueError, match="marks no transition"):
        oracle_weights(WeightingConfig(method="oracle"), keys=sc.keys, manifest=other)


def test_oracle_weighter_is_per_step_and_needs_the_manifest():
    sc = _sidecar()
    cfg = WeightingConfig(method="oracle", w_min=0.1)
    with pytest.raises(ValueError, match="corruption manifest"):
        TrustSampleWeighter(sc, cfg, chunk_size=4)
    weighter = TrustSampleWeighter(sc, cfg, chunk_size=4, corruption_manifest=_manifest(sc))
    batch = {
        "episode_index": np.array([0, 0]),
        "frame_index": np.array([1, 5]),
        "action_is_pad": np.zeros((2, 4), dtype=bool),
    }
    w, _ = weighter.compute_batch_weights(batch)
    w = np.asarray(w)
    # frame 1: observation corrupted (0.1); actions at frames 1,2,3,4 -> 1, .1, .1, .1
    assert np.allclose(w[0], [0.1, 0.01, 0.01, 0.01])
    # frame 5: observation clean; actions at 5,6,7,8 -> .1, 1, 1, 1
    assert np.allclose(w[1], [0.1, 1.0, 1.0, 1.0])


def test_compute_weights_points_to_the_right_place_for_non_score_methods():
    with pytest.raises(ValueError, match="oracle needs the corruption manifest"):
        compute_weights(WeightingConfig(method="oracle"), keys=np.array(["a"], dtype=object))


# --------------------------------------------------------------------------- #
# shuffled control
# --------------------------------------------------------------------------- #


def test_shuffle_keeps_the_distribution_and_breaks_the_assignment():
    sc = _sidecar(n_ep=4, n_fr=50)
    cfg = WeightingConfig(method="factorized", beta_visibility=1.0, beta_perception=0.0)
    base = compute_weights(cfg, keys=sc.keys, v=sc.v, c=sc.c)
    shuf = shuffle_weight_result(base, seed=0)
    assert np.allclose(np.sort(base.w), np.sort(shuf.w))
    assert np.allclose(np.sort(base.w_action), np.sort(shuf.w_action))
    assert not np.allclose(base.w, shuf.w)
    a, b = weight_report(base), weight_report(shuf)
    assert a["effective_sample_size"] == b["effective_sample_size"]
    assert a["weight_sum"] == pytest.approx(b["weight_sum"])
    assert shuf.meta["shuffled"] and shuf.meta["method"].endswith("+shuffled")
    # the same seed gives the same control
    assert np.allclose(shuffle_weight_result(base, seed=0).w, shuf.w)


def test_weighter_applies_shuffle_seed():
    sc = _sidecar(n_ep=4, n_fr=50)
    plain = TrustSampleWeighter(sc, WeightingConfig(method="combined"))
    shuffled = TrustSampleWeighter(sc, WeightingConfig(method="combined", shuffle_seed=3))
    assert np.allclose(np.sort(plain.weights.w), np.sort(shuffled.weights.w))
    assert not np.allclose(plain.weights.w, shuffled.weights.w)
    assert shuffled.get_stats()["shuffle_seed"] == 3


def test_shuffle_is_refused_where_it_means_nothing():
    for method in ("uniform", "small_loss"):
        with pytest.raises(ValueError, match="shuffle_seed"):
            WeightingConfig(method=method, shuffle_seed=0).validate()


# --------------------------------------------------------------------------- #
# small-loss baseline
# --------------------------------------------------------------------------- #


def test_small_loss_down_weights_the_highest_losses():
    losses = np.array([0.1, 5.0, 0.3, 9.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8])
    w, info = small_loss_batch_weights(losses, fraction=0.2, w_min=0.15)
    assert info["n_down_weighted"] == 2
    assert w[1] == 0.15 and w[3] == 0.15
    assert np.allclose(np.delete(w, [1, 3]), 1.0)


def test_small_loss_edge_cases():
    w, info = small_loss_batch_weights(np.array([1.0, 2.0, 3.0]), fraction=0.0, w_min=0.1)
    assert np.allclose(w, 1.0) and info["n_down_weighted"] == 0  # warm-up
    w, info = small_loss_batch_weights(np.array([4.0]), fraction=0.9, w_min=0.1)
    assert np.allclose(w, 1.0)  # a batch is never down-weighted wholesale
    w, _ = small_loss_batch_weights(np.array([1.0, 2.0]), fraction=0.99, w_min=0.1)
    assert sorted(w.tolist()) == [0.1, 1.0]


def test_small_loss_plans_without_a_sidecar():
    from svdt.train.smolvla import make_weighter, needs_sidecar

    cfg = from_dict(Config, {"weighting": {"method": "small_loss"}}).validate()
    assert needs_sidecar(cfg) is False
    assert make_weighter(cfg, None, chunk_size=50) is None
    cfg = from_dict(Config, {"weighting": {"method": "oracle"}}).validate()
    assert needs_sidecar(cfg) is True


# --------------------------------------------------------------------------- #
# offline policy-eval maths
# --------------------------------------------------------------------------- #


def test_chunk_error_accumulator_matches_a_direct_computation():
    rng = np.random.default_rng(1)
    pred = rng.normal(size=(6, 5, 4))
    target = rng.normal(size=(6, 5, 4))
    pad = np.zeros((6, 5), dtype=bool)
    pad[1, 3:] = True
    pad[4, 1:] = True
    episodes = np.array([0, 0, 0, 1, 1, 1])

    acc = ChunkErrorAccumulator(action_dim=4, horizon=5, gripper_indices=[3])
    acc.update(pred[:2], target[:2], pad[:2], episodes[:2])  # streamed in two batches
    acc.update(pred[2:], target[2:], pad[2:], episodes[2:])
    out = acc.result()

    valid = ~pad
    err = np.abs(pred - target)
    assert out["action_mae"] == pytest.approx(err[valid].mean(), abs=1e-6)
    assert out["first_step_mae"] == pytest.approx(err[:, 0].mean(), abs=1e-6)
    assert out["per_step_mae"][4] == pytest.approx(err[valid[:, 4], 4].mean(), abs=1e-6)
    assert out["gripper_mae"] == pytest.approx(err[valid][:, 3].mean(), abs=1e-6)
    assert out["arm_mae"] == pytest.approx(err[valid][:, :3].mean(), abs=1e-6)
    ep1 = episodes == 1
    assert out["per_episode_mae"]["1"] == pytest.approx(err[ep1][valid[ep1]].mean(), abs=1e-6)
    assert out["n_chunks"] == 6 and out["n_valid_steps"] == int(valid.sum())
    assert out["episode_mae_ci95_bootstrap"][0] <= out["episode_mae_mean"] <= out["episode_mae_ci95_bootstrap"][1]


def test_padded_steps_never_count():
    pred = np.zeros((1, 3, 2))
    target = np.zeros((1, 3, 2))
    target[0, 2] = 100.0  # garbage in a padded step
    acc = ChunkErrorAccumulator(2, 3)
    acc.update(pred, target, np.array([[False, False, True]]), np.array([0]))
    assert acc.result()["action_mae"] == 0.0
    assert acc.result()["per_step_mae"][2] is None


def test_paired_difference_detects_a_consistent_gap():
    a = {str(i): 1.0 + 0.01 * i for i in range(10)}
    b = {str(i): 1.2 + 0.01 * i for i in range(10)}
    d = paired_episode_difference(a, b)
    assert d["mean_difference"] == pytest.approx(-0.2)
    assert d["excludes_zero"] is True
    noisy = {str(i): 1.0 + (0.3 if i % 2 else -0.3) for i in range(10)}
    flat = {str(i): 1.0 for i in range(10)}
    assert paired_episode_difference(noisy, flat)["excludes_zero"] is False
    assert paired_episode_difference({"0": 1.0}, {"0": 2.0})["ci95"] is None


def test_eval_dataset_resolution_for_repo_splits(tmp_path):
    train_root = tmp_path / "aloha-cabinet-v1-train_both"
    test_root = tmp_path / "aloha-cabinet-v1-test"
    train_root.mkdir()
    test_root.mkdir()
    cfg = from_dict(
        Config,
        {
            "dataset": {
                "repo_id": "robotvision-vla/aloha-cabinet-v1-train_both",
                "root": str(train_root),
                "revision": "v3.0",
                "split_source": "repo",
                "eval_repos": {"test": "robotvision-vla/aloha-cabinet-v1-test"},
            }
        },
    ).validate()
    target = resolve_eval_dataset(cfg, "test")
    assert target == {
        "repo_id": "robotvision-vla/aloha-cabinet-v1-test",
        "root": str(test_root),
        "episodes": None,
        "revision": "v3.0",
    }
    with pytest.raises(ValueError, match="no 'val' repo"):
        resolve_eval_dataset(cfg, "val")


def test_policy_eval_labels_come_from_the_trained_run(tmp_path):
    """The eval config says where to evaluate, not how the checkpoint was trained."""
    import json

    from svdt.cli import _trained_with

    run = tmp_path / "run"
    (run / "final").mkdir(parents=True)
    trained = {
        "dataset": {"name": "cabinet_v1_train_visual"},
        "weighting": {"method": "small_loss", "shuffle_seed": None},
        "selective_input": {"gating": "off"},
    }
    (run / "train_plan.json").write_text(json.dumps({"environment": {"config": trained}}))
    eval_cfg = from_dict(Config, {"weighting": {"method": "combined"}}).validate()
    labels = _trained_with(str(run / "final"), eval_cfg)
    assert labels["weighting_method"] == "small_loss"
    assert labels["train_condition"] == "cabinet_v1_train_visual"
    assert labels["selective_input_gating"] == "off"
    # no plan next to the checkpoint: fall back to the eval config, and say so
    labels = _trained_with(str(tmp_path / "elsewhere" / "final"), eval_cfg)
    assert labels["weighting_method"] == "combined" and labels["training_labels_from"] == "eval config"
