"""ACT loss adapter: the unreduced loss must reproduce ``ACTPolicy.forward``.

The parity tests build a small ACT from scratch on CPU with no pretrained
backbone, so they need lerobot but neither a GPU nor the network. The plan and
dispatch tests at the bottom need neither torch nor lerobot.
"""

from __future__ import annotations

import pytest
from conftest import requires_lerobot

B, H, D, STATE = 3, 12, 14, 14
CAMS = ("observation.images.cam_high", "observation.images.cam_left_wrist")


def _policy(*, use_vae=True):
    import torch
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    inputs = {k: PolicyFeature(FeatureType.VISUAL, (3, 64, 80)) for k in CAMS}
    inputs["observation.state"] = PolicyFeature(FeatureType.STATE, (STATE,))
    cfg = ACTConfig(
        input_features=inputs,
        output_features={"action": PolicyFeature(FeatureType.ACTION, (D,))},
        chunk_size=H,
        n_action_steps=H,
        pretrained_backbone_weights=None,  # no download
        dim_model=64,
        n_heads=4,
        dim_feedforward=128,
        n_encoder_layers=2,
        n_vae_encoder_layers=2,
        use_vae=use_vae,
        device="cpu",
    )
    torch.manual_seed(0)
    return ACTPolicy(cfg).train()


def _batch():
    import torch

    g = torch.Generator().manual_seed(1)
    batch = {k: torch.rand((B, 3, 64, 80), generator=g) for k in CAMS}
    batch["observation.state"] = torch.randn((B, STATE), generator=g)
    batch["action"] = torch.randn((B, H, D), generator=g)
    pad = torch.zeros((B, H), dtype=torch.bool)
    pad[0, 7:] = True  # uneven padding separates the reductions
    pad[2, 2:] = True
    batch["action_is_pad"] = pad
    return batch


def _same_rng(fn):
    """ACT samples its latent and applies dropout: seed both calls identically."""
    import torch

    torch.manual_seed(123)
    return fn()


@pytest.fixture(scope="module")
def act():
    pytest.importorskip("lerobot")
    return _policy(), _batch()


@requires_lerobot
def test_all_ones_step_weights_equal_policy_forward(act):
    import torch

    from svdt.train.policy_losses import elementwise_losses
    from svdt.weighting.loss import torch_step_weighted_loss

    policy, batch = act
    with torch.no_grad():
        reference, ref_info = _same_rng(lambda: policy.forward(dict(batch)))
        terms = _same_rng(lambda: elementwise_losses(policy, dict(batch)))
        weighted, _ = torch_step_weighted_loss(
            terms.losses, torch.ones((B, H)), terms.action_is_pad
        )
        ours = terms.add_regularizer(weighted)
    assert terms.losses.shape == (B, H, D)
    assert terms.regularizer is not None
    assert terms.info["kld_loss"] == pytest.approx(ref_info["kld_loss"], rel=1e-6)
    torch.testing.assert_close(weighted, torch.tensor(ref_info["l1_loss"]), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(ours, reference, rtol=1e-6, atol=1e-7)


@requires_lerobot
def test_padded_steps_carry_no_loss(act):
    import torch

    from svdt.train.policy_losses import elementwise_losses

    policy, batch = act
    with torch.no_grad():
        terms = _same_rng(lambda: elementwise_losses(policy, dict(batch)))
    assert torch.all(terms.losses[batch["action_is_pad"]] == 0)
    assert torch.all(terms.losses[~batch["action_is_pad"]] > 0)


@requires_lerobot
def test_per_sample_view_with_per_element_padding_equals_forward(act):
    """Per-sample weights of 1 with per-element padding pool like ACT does."""
    import torch

    from svdt.train.policy_losses import per_sample_losses
    from svdt.weighting.loss import torch_weighted_per_sample_loss

    policy, batch = act
    with torch.no_grad():
        reference, _ = _same_rng(lambda: policy.forward(dict(batch)))
        per_sample, valid_steps, terms = _same_rng(lambda: per_sample_losses(policy, dict(batch)))
        weighted, _ = torch_weighted_per_sample_loss(
            per_sample, torch.ones(B), valid_steps=valid_steps, padding_normalization="per_element"
        )
    assert per_sample.shape == (B,)
    assert valid_steps.tolist() == [7, H, 2]
    torch.testing.assert_close(terms.add_regularizer(weighted), reference, rtol=1e-6, atol=1e-7)


@requires_lerobot
def test_step_weights_scale_only_the_l1_term(act):
    import torch

    from svdt.train.policy_losses import elementwise_losses
    from svdt.weighting.loss import torch_step_weighted_loss

    policy, batch = act
    with torch.no_grad():
        terms = _same_rng(lambda: elementwise_losses(policy, dict(batch)))
    weights = torch.ones((B, H))
    weights[1, :4] = 0.0  # drop the first four steps of sample 1
    l1, info = torch_step_weighted_loss(terms.losses, weights, terms.action_is_pad)
    kept = (~terms.action_is_pad) & (weights > 0)
    expected = (terms.losses * kept.unsqueeze(-1)).sum() / (kept.sum() * D)
    torch.testing.assert_close(l1, expected)
    torch.testing.assert_close(terms.add_regularizer(l1) - l1, terms.regularizer)
    assert info["n_contributing_samples"] == B


@requires_lerobot
def test_weighted_loss_backpropagates(act):
    import torch

    from svdt.train.policy_losses import elementwise_losses
    from svdt.weighting.loss import torch_step_weighted_loss

    policy, batch = act
    policy.zero_grad()
    terms = _same_rng(lambda: elementwise_losses(policy, dict(batch)))
    loss, _ = torch_step_weighted_loss(terms.losses, torch.rand((B, H)), terms.action_is_pad)
    terms.add_regularizer(loss).backward()
    grads = [p.grad for p in policy.parameters() if p.requires_grad and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    policy.zero_grad()


@requires_lerobot
def test_without_vae_there_is_no_regularizer():
    import torch

    from svdt.train.policy_losses import elementwise_losses

    policy, batch = _policy(use_vae=False), _batch()
    with torch.no_grad():
        reference, _ = _same_rng(lambda: policy.forward(dict(batch)))
        terms = _same_rng(lambda: elementwise_losses(policy, dict(batch)))
    assert terms.regularizer is None and terms.info == {}
    pooled = terms.losses.sum() / ((~terms.action_is_pad).sum() * D)
    torch.testing.assert_close(terms.add_regularizer(pooled), reference, rtol=1e-6, atol=1e-7)


# --------------------------------------------------------------------------- #
# torch-free: dispatch and the training plan
# --------------------------------------------------------------------------- #


def test_unsupported_policy_is_refused_by_name():
    from svdt.train.policy_losses import check_supported

    check_supported("act")
    check_supported("smolvla")
    with pytest.raises(ValueError, match="diffusion"):
        check_supported("diffusion")


def test_act_plan_trains_from_scratch_without_reading_a_checkpoint(config):
    from svdt.train.smolvla import build_training_plan

    config.policy.type = "act"
    config.policy.pretrained_path = None
    config.policy.chunk_size = None  # unset: must not fall back to a checkpoint read
    plan = build_training_plan(config, train_episodes=[0, 1])
    assert plan.chunk_size is None
    assert any("trained from scratch" in note for note in plan.notes)

    config.policy.chunk_size = 50
    assert build_training_plan(config, train_episodes=[0]).chunk_size == 50


def test_weighting_an_unsupported_policy_fails_before_planning(config):
    from svdt.train.smolvla import build_training_plan

    config.policy.type = "diffusion"
    config.weighting.method = "combined"
    with pytest.raises(ValueError, match="no loss adapter"):
        build_training_plan(config, train_episodes=[0])
    config.weighting.method = "uniform"  # the baseline uses the policy's own loss
    build_training_plan(config, train_episodes=[0])


def test_default_policy_is_act_from_scratch():
    from pathlib import Path

    from svdt.config import Config, load_config

    root = Path(__file__).resolve().parents[1]
    for policy in (Config().policy, load_config([root / "configs/base.yaml"]).policy):
        assert (policy.type, policy.pretrained_path, policy.chunk_size) == ("act", None, 50)
    smolvla = load_config([root / "configs/train/cabinet_smolvla.yaml"]).policy
    assert (smolvla.type, smolvla.pretrained_path, smolvla.chunk_size) == (
        "smolvla",
        "lerobot/smolvla_base",
        None,
    )


def test_cabinet_act_config_loads():
    from pathlib import Path

    from svdt.config import load_config

    root = Path(__file__).resolve().parents[1]
    cfg = load_config([root / "configs/train/cabinet_act.yaml"])
    assert cfg.policy.type == "act"
    assert cfg.policy.pretrained_path is None
    assert cfg.policy.chunk_size == 50
