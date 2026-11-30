"""Factorized weights w[i,k] = w_obs(t_i) * w_act(t_i + k) and the step-weighted loss."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import requires_torch

from svdt.config import WeightingConfig
from svdt.ids import make_keys
from svdt.scoring.sidecar import ScoreSidecar
from svdt.weighting.loss import step_weighted_chunk_loss, uniform_chunk_loss
from svdt.weighting.sample_weighter import TrustSampleWeighter
from svdt.weighting.weights import compute_weights, weight_report


def _sidecar(n=8, *, q=True):
    rng = np.random.default_rng(1)
    return ScoreSidecar(
        dataset_id="d",
        keys=make_keys("d", [0] * n, range(n)),
        episode_index=np.zeros(n, dtype=np.int64),
        frame_index=np.arange(n, dtype=np.int64),
        v=rng.uniform(0.2, 1, n).astype(np.float32),
        c=rng.uniform(0.2, 1, n).astype(np.float32),
        q_perception=rng.uniform(0.2, 1, n).astype(np.float32) if q else None,
        meta={"fingerprint": "f", "v_meta": {"model_score_terms": []}},
    )


FACTORIZED = WeightingConfig(
    method="factorized", beta_visibility=0.5, beta_perception=0.5, w_min=0.1
)


# --------------------------------------------------------------------------- #
# transition weights
# --------------------------------------------------------------------------- #


def test_observation_and_action_weights_are_kept_apart():
    s = _sidecar()
    out = compute_weights(FACTORIZED, keys=s.keys, v=s.v, c=s.c, q_perception=s.q_perception)
    obs = np.clip(0.5 * s.v + 0.5 * s.q_perception, 0.1, 1.0)
    assert out.w == pytest.approx(obs, abs=1e-6)
    assert out.w_action == pytest.approx(np.clip(s.c, 0.1, 1.0), abs=1e-6)
    assert out.meta["method"] == "factorized"
    assert out.meta["observation_coefficients"] == {"v": 0.5, "q_perception": 0.5}
    report = weight_report(out)
    assert "action_weight_mean" in report and "anchor_step_weight_mean" in report


def test_factorized_with_perception_only_on_the_observation_side():
    s = _sidecar()
    cfg = WeightingConfig(method="factorized", beta_visibility=0.0, beta_perception=1.0, w_min=0.0)
    out = compute_weights(cfg, keys=s.keys, v=s.v, c=s.c, q_perception=s.q_perception)
    assert out.w == pytest.approx(s.q_perception, abs=1e-6)


def test_missing_observation_scores_fall_back_like_every_other_method():
    s = _sidecar()
    q = s.q_perception.copy()
    q[2] = np.nan
    v = s.v.copy()
    v[2] = np.nan
    out = compute_weights(FACTORIZED, keys=s.keys, v=v, c=s.c, q_perception=q)
    assert out.missing[2] and out.w[2] == pytest.approx(0.1)


def test_factorized_refuses_a_v_that_already_holds_model_scores():
    s = _sidecar()
    with pytest.raises(ValueError, match="counted once"):
        compute_weights(
            FACTORIZED, keys=s.keys, v=s.v, c=s.c, q_perception=s.q_perception,
            v_model_score_terms=["segmentation"],
        )


def test_factorized_config_validation():
    with pytest.raises(ValueError, match="positive beta_visibility or beta_perception"):
        WeightingConfig(method="factorized", beta_visibility=0.0, beta_perception=0.0).validate()
    with pytest.raises(ValueError, match="chunk_alignment must stay 'anchor'"):
        WeightingConfig(method="factorized", chunk_alignment="chunk_min").validate()


# --------------------------------------------------------------------------- #
# per-step batch weights
# --------------------------------------------------------------------------- #


def test_weighter_returns_obs_times_action_step_weights():
    s = _sidecar()
    weighter = TrustSampleWeighter(s, FACTORIZED, dataset_id="d", chunk_size=3)
    assert weighter.per_step
    pad = np.array([[False, False, False], [False, True, True]])
    batch = {
        "episode_index": np.array([0, 0]),
        "frame_index": np.array([1, 6]),
        "action_is_pad": pad,
    }
    w, stats = weighter.compute_batch_weights(batch)
    w = np.asarray(w)
    assert w.shape == (2, 3) and stats["per_step"]
    w_obs, w_act = weighter.weights.w, weighter.weights.w_action
    assert w[0] == pytest.approx(w_obs[1] * w_act[1:4], abs=1e-6)
    assert w[1, 0] == pytest.approx(w_obs[6] * w_act[6], abs=1e-6)
    assert (w[1, 1:] == 0).all()  # padding carries no weight


def test_standard_methods_still_return_sample_weights():
    weighter = TrustSampleWeighter(_sidecar(), WeightingConfig(method="combined"), dataset_id="d")
    assert not weighter.per_step
    w, _ = weighter.compute_batch_weights(
        {"episode_index": np.array([0]), "frame_index": np.array([2]),
         "action_is_pad": np.zeros((1, 3), dtype=bool)}
    )
    assert np.asarray(w).shape == (1,)


# --------------------------------------------------------------------------- #
# step-weighted loss
# --------------------------------------------------------------------------- #


def test_all_ones_step_weights_reproduce_the_unweighted_mean_exactly(chunk_batch):
    p, t, pad = chunk_batch["pred"], chunk_batch["target"], chunk_batch["pad"]
    ones = np.ones(pad.shape)
    assert step_weighted_chunk_loss(p, t, ones, pad).loss == uniform_chunk_loss(p, t, pad).loss


def test_a_zero_step_weight_removes_exactly_that_step(chunk_batch):
    p, t, pad = chunk_batch["pred"], chunk_batch["target"], chunk_batch["pad"]
    w = np.ones(pad.shape)
    w[1, 2] = 0.0
    dropped = pad.copy()
    dropped[1, 2] = True
    assert step_weighted_chunk_loss(p, t, w, pad).loss == pytest.approx(
        uniform_chunk_loss(p, t, dropped).loss, rel=1e-12
    )


def test_step_weighted_loss_is_scale_invariant(chunk_batch):
    p, t, pad = chunk_batch["pred"], chunk_batch["target"], chunk_batch["pad"]
    w = np.random.default_rng(3).uniform(0.1, 1.0, size=pad.shape)
    a = step_weighted_chunk_loss(p, t, w, pad).loss
    b = step_weighted_chunk_loss(p, t, 7.0 * w, pad).loss
    assert a == pytest.approx(b, rel=1e-12)


@requires_torch
def test_torch_step_weighted_loss_matches_numpy(chunk_batch):
    import torch

    from svdt.weighting.loss import torch_step_weighted_loss

    p, t, pad = chunk_batch["pred"], chunk_batch["target"], chunk_batch["pad"]
    w = np.random.default_rng(4).uniform(0.1, 1.0, size=pad.shape)
    elementwise = torch.tensor((p - t) ** 2) * torch.tensor(~pad).unsqueeze(-1)
    loss, _ = torch_step_weighted_loss(elementwise, torch.tensor(w), torch.tensor(pad))
    assert float(loss) == pytest.approx(step_weighted_chunk_loss(p, t, w, pad).loss, rel=1e-12)
    # All-ones weights equal SmolVLA's reduction="mean": sum / (valid steps * D).
    ones, _ = torch_step_weighted_loss(elementwise, torch.ones(pad.shape), torch.tensor(pad))
    expected = elementwise.sum() / ((~torch.tensor(pad)).sum() * p.shape[2]).clamp_min(1)
    assert float(ones) == float(expected)


# --------------------------------------------------------------------------- #
# reference trainer end to end
# --------------------------------------------------------------------------- #


def test_reference_training_runs_with_factorized_weights(config, source, dataset_cfg):
    from svdt.scoring.reliability import ReliabilityScorer
    from svdt.scoring.sidecar import build_sidecar
    from svdt.scoring.visibility import VisibilityScorer
    from svdt.train.reference import run_reference_training

    episodes = source.episode_indices()
    vis = VisibilityScorer(config.visibility, source.schema)
    visibility = vis.score(vis.collect(source, episodes))
    reliability = ReliabilityScorer(config.reliability, source.schema, dataset_cfg).score(
        [source.read_lowdim(e) for e in episodes]
    )
    sidecar = build_sidecar(source.dataset_id, visibility=visibility, reliability=reliability)
    config.weighting = WeightingConfig(method="factorized", beta_visibility=1.0, beta_perception=0.0)
    result = run_reference_training(config, source, episodes, sidecar=sidecar, chunk_size=4, steps=3)
    assert result["weighting_stats"]["method"] == "factorized"
    assert np.isfinite(result["final_loss"])
