"""Unreduced action losses per LeRobot policy, so svdt can weight them.

svdt's weighting needs the action loss *before* the policy reduces it:
``(B, H, D)`` for per-step (``factorized``) weights, ``(B,)`` for per-sample
weights. LeRobot policies expose this unevenly in 0.6.1:

* ``SmolVLAPolicy.forward`` takes ``reduction="none"`` and returns ``(B,)``;
  the ``(B, H, D)`` view comes from
  :func:`svdt.train.smolvla.smolvla_elementwise_losses`.
* ``ACTPolicy.forward`` takes no ``reduction`` argument and always returns a
  scalar. :func:`act_elementwise_losses` repeats its computation up to the
  point where it reduces.

ACT's loss has two terms, ``l1 + kl_weight * kld``. Only the L1 action term is
weighted. The KL term regularises the CVAE latent towards the prior; it is not
a fit to the recorded actions, so it is added unweighted, averaged over the
batch exactly as ACT does. With every weight 1 the total therefore equals
``ACTPolicy.forward(batch)[0]`` (checked by ``tests/test_act_loss_adapter.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: Policies whose unreduced loss svdt can weight.
SUPPORTED_POLICIES = ("smolvla", "act")


@dataclass
class ElementwiseLoss:
    """A policy's loss split into the part svdt weights and the part it does not."""

    #: ``(B, H, D)`` action error, zero on padded steps.
    losses: Any
    #: ``(B, H)`` True on padded steps, or None.
    action_is_pad: Any
    #: Scalar added to the weighted action loss without any weight, or None.
    regularizer: Any = None
    #: Scalars for logging.
    info: dict[str, float] = field(default_factory=dict)

    def add_regularizer(self, weighted_action_loss):
        if self.regularizer is None:
            return weighted_action_loss
        return weighted_action_loss + self.regularizer

    def per_sample(self):
        """``(per_sample_loss, valid_steps)``: mean over each sample's valid (step, dim).

        The same reduction as SmolVLA's ``reduction="none"``, so padding never
        pulls a sample's loss towards zero.
        """
        import torch

        losses = self.losses
        batch_size, horizon, action_dim = losses.shape
        if self.action_is_pad is None:
            valid_steps = torch.full((batch_size,), horizon, dtype=torch.long, device=losses.device)
        else:
            valid_steps = (~self.action_is_pad).sum(dim=1)
        count = (valid_steps * action_dim).clamp_min(1)
        return losses.sum(dim=(1, 2)) / count, valid_steps


def policy_name(policy) -> str:
    """LeRobot's registered policy name (``ACTPolicy.name == "act"``)."""
    name = getattr(policy, "name", None) or getattr(getattr(policy, "config", None), "type", None)
    if name is None:
        raise TypeError(f"cannot tell which policy {type(policy).__name__} is")
    return str(name)


def check_supported(policy_type: str) -> None:
    if policy_type not in SUPPORTED_POLICIES:
        raise ValueError(
            f"svdt has no loss adapter for policy.type={policy_type!r}; weighted "
            f"training supports {list(SUPPORTED_POLICIES)}. The uniform baseline "
            "uses the policy's own loss and is not affected."
        )


def act_elementwise_losses(policy, batch) -> ElementwiseLoss:
    """ACT's ``(B, H, D)`` L1 error and its unweighted KL term, before reduction.

    Mirrors ``ACTPolicy.forward`` of lerobot 0.6.1 line for line up to the
    reduction: the same image list, the same model call (the VAE encoder runs
    only in training mode, as upstream), the same element-wise L1 with padded
    steps zeroed, and the same KL ``sum over latent dims, mean over batch``.
    """
    import torch.nn.functional as F
    from lerobot.utils.constants import ACTION, OBS_IMAGES

    config = policy.config
    if config.image_features:
        batch = dict(batch)  # shallow copy, as upstream
        batch[OBS_IMAGES] = [batch[key] for key in config.image_features]

    actions_hat, (mu_hat, log_sigma_x2_hat) = policy.model(batch)
    abs_err = F.l1_loss(batch[ACTION], actions_hat, reduction="none")
    action_is_pad = batch["action_is_pad"]
    losses = abs_err * (~action_is_pad).unsqueeze(-1)

    regularizer = None
    info: dict[str, float] = {}
    if config.use_vae and log_sigma_x2_hat is not None:
        kld = (-0.5 * (1 + log_sigma_x2_hat - mu_hat.pow(2) - log_sigma_x2_hat.exp())).sum(-1)
        mean_kld = kld.mean()
        regularizer = mean_kld * config.kl_weight
        info["kld_loss"] = float(mean_kld.detach().item())
    return ElementwiseLoss(losses, action_is_pad, regularizer, info)


def smolvla_elementwise(policy, batch) -> ElementwiseLoss:
    from .smolvla import smolvla_elementwise_losses

    losses, action_is_pad = smolvla_elementwise_losses(policy, batch)
    return ElementwiseLoss(losses, action_is_pad)


def elementwise_losses(policy, batch) -> ElementwiseLoss:
    """Dispatch to the adapter for ``policy``."""
    name = policy_name(policy)
    check_supported(name)
    if name == "act":
        return act_elementwise_losses(policy, batch)
    return smolvla_elementwise(policy, batch)


def per_sample_losses(policy, batch):
    """``(per_sample_loss (B,), valid_steps (B,) or None, ElementwiseLoss or None)``.

    SmolVLA keeps its own ``forward(reduction="none")``, the path svdt has
    always used. ACT has no such argument, so its per-sample loss is reduced
    from :func:`act_elementwise_losses`, and the returned
    :class:`ElementwiseLoss` carries the KL term the caller must add.
    """
    name = policy_name(policy)
    check_supported(name)
    if name == "smolvla":
        per_sample, _ = policy.forward(batch, reduction="none")
        valid_steps = None
        if batch.get("action_is_pad") is not None:
            valid_steps = (~batch["action_is_pad"]).sum(dim=1)
        return per_sample, valid_steps, None
    terms = elementwise_losses(policy, batch)
    per_sample, valid_steps = terms.per_sample()
    return per_sample, valid_steps, terms
