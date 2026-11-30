"""Real-checkpoint parity for the step-weighted SmolVLA loss (lerobot 0.6.1).

svdt re-implements the first half of ``SmolVLAPolicy.forward`` to get the
element-wise ``(B, H, D)`` loss. These tests pin that re-implementation to the
real policy: for the same noise and flow time, all-ones step weights must give
``policy.forward(batch)`` and the per-sample view must give
``policy.forward(batch, reduction="none")``.

Opt-in, because it downloads ``lerobot/smolvla_base`` and its VLM (~2 GB):

    SVDT_SMOLVLA_PARITY=1 pytest tests/test_smolvla_parity.py
"""

from __future__ import annotations

import os

import pytest
from conftest import requires_lerobot

pytestmark = [
    requires_lerobot,
    pytest.mark.needs_network,
    pytest.mark.skipif(
        os.environ.get("SVDT_SMOLVLA_PARITY") != "1",
        reason="set SVDT_SMOLVLA_PARITY=1 to download lerobot/smolvla_base",
    ),
]


@pytest.fixture(scope="module")
def setup():
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").to(device).eval()
    cfg = policy.config
    g = torch.Generator().manual_seed(0)
    b, h = 3, cfg.chunk_size
    batch = {
        key: torch.rand((b, *feature.shape), generator=g)
        for key, feature in cfg.image_features.items()
    }
    batch["observation.state"] = torch.randn((b, cfg.robot_state_feature.shape[0]), generator=g)
    batch["action"] = torch.randn((b, h, cfg.action_feature.shape[0]), generator=g)
    pad = torch.zeros((b, h), dtype=torch.bool)
    pad[0, 30:] = True  # uneven padding is what separates the two reductions
    pad[2, 5:] = True
    batch["action_is_pad"] = pad
    length = cfg.tokenizer_max_length
    batch["observation.language.tokens"] = torch.randint(0, 1000, (b, length), generator=g)
    mask = torch.ones((b, length), dtype=torch.bool)
    mask[:, 20:] = False
    batch["observation.language.attention_mask"] = mask
    batch = {k: v.to(device) for k, v in batch.items()}
    noise = torch.randn((b, h, cfg.max_action_dim), generator=g).to(device)
    time = (torch.rand((b,), generator=g) * 0.98 + 0.01).to(device)
    return policy, batch, noise, time


def test_all_ones_step_weights_equal_policy_forward_mean(setup):
    import torch

    from svdt.train.smolvla import smolvla_elementwise_losses
    from svdt.weighting.loss import torch_step_weighted_loss

    policy, batch, noise, time = setup
    with torch.no_grad():
        reference, _ = policy.forward(dict(batch), noise=noise, time=time)
        losses, pad = smolvla_elementwise_losses(policy, dict(batch), noise=noise, time=time)
        ours, _ = torch_step_weighted_loss(losses, torch.ones(pad.shape, device=pad.device), pad)
    assert losses.shape == (*pad.shape, policy.config.action_feature.shape[0])
    torch.testing.assert_close(ours, reference, rtol=1e-5, atol=1e-7)


def test_elementwise_losses_give_policy_per_sample_losses(setup):
    import torch

    from svdt.train.smolvla import smolvla_elementwise_losses

    policy, batch, noise, time = setup
    with torch.no_grad():
        reference, _ = policy.forward(dict(batch), noise=noise, time=time, reduction="none")
        losses, pad = smolvla_elementwise_losses(policy, dict(batch), noise=noise, time=time)
    count = ((~pad).sum(dim=1) * losses.shape[-1]).clamp_min(1)
    torch.testing.assert_close(losses.sum(dim=(1, 2)) / count, reference, rtol=1e-5, atol=1e-7)


def test_step_weights_change_the_gradient_only_where_they_differ(setup):
    import torch

    from svdt.train.smolvla import smolvla_elementwise_losses
    from svdt.weighting.loss import torch_step_weighted_loss

    policy, batch, noise, time = setup
    losses, pad = smolvla_elementwise_losses(policy, dict(batch), noise=noise, time=time)
    weights = torch.ones(pad.shape, device=pad.device)
    weights[1, :10] = 0.0  # drop the first ten steps of sample 1
    loss, info = torch_step_weighted_loss(losses, weights, pad)
    kept = (~pad) & (weights > 0)
    expected = (losses * kept.unsqueeze(-1)).sum() / (kept.sum() * losses.shape[-1])
    torch.testing.assert_close(loss, expected)
    assert info["n_contributing_samples"] == 3
