"""SmolVLA fine-tuning with trust-weighted samples.

How this hooks into LeRobot 0.6.1 (verified against its source, not assumed):

* ``SmolVLAPolicy.forward(batch, reduction="none")`` already returns per-sample
  losses -- the API exists upstream for exactly this purpose.
* ``lerobot.scripts.lerobot_train.update_policy`` accepts a ``sample_weighter``
  and computes ``(per_sample_loss * w).sum() / (w.sum() + eps)``.
* SmolVLA's own preprocessing, normalisation and action-chunk handling stay
  entirely with LeRobot's ``PolicyProcessorPipeline``; nothing here reimplements
  or bypasses them.

Two consequences worth stating plainly:

1. ``weighting.method="uniform"`` installs **no** weighter at all, so training
   takes LeRobot's original ``reduction="mean"`` path and is bit-identical to
   the unweighted baseline. Routing a uniform run through the weighted path
   would change the padding reduction (see ``weighting.padding_normalization``).
2. The dataloader must keep ``episode_index`` and ``frame_index`` in the batch,
   since weights are addressed by stable transition identity.

svdt runs its own loop (``_run_with_lerobot``) that mirrors ``lerobot_train``'s
optimisation: processors refit to the dataset statistics, uint8 frames scaled to
[0, 1], ``EpisodeAwareSampler``, the policy's AdamW + cosine-warmup presets,
gradient clipping and mixed precision. ``weighting.method="factorized"`` needs
this loop: it weights SmolVLA's element-wise ``(B, H, D)`` loss per chunk step
(:func:`smolvla_elementwise_losses`), which LeRobot's (B,) hook cannot express.

The same loop also trains ACT (``policy.type: act``, ``pretrained_path: null``;
see ``configs/train/cabinet_act.yaml``). Its unreduced loss comes from
:mod:`svdt.train.policy_losses`: the L1 action term is weighted, the CVAE KL
term is added unweighted, and ACT's missing scheduler preset means a constant
learning rate, as in ``lerobot_train``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import Config
from ..env_info import collect, probe_import, resolve_device
from ..io_utils import ensure_dir, write_json
from ..scoring.sidecar import ScoreSidecar, load_sidecar
from ..weighting.sample_weighter import TrustSampleWeighter, register_with_lerobot
from .policy_losses import check_supported


class TrainingUnavailable(RuntimeError):
    """SmolVLA training cannot run here; the message names what is missing."""


@dataclass
class SmolVLATrainingPlan:
    """Everything the run needs, resolved and recorded before anything starts.

    Built and written out even when training cannot run locally, so the exact
    configuration is reviewable (and reproducible elsewhere) from a machine
    without torch.
    """

    config: Config
    policy_path: str
    policy_revision: str | None
    chunk_size: int | None
    device: str
    train_episodes: list[int]
    val_episodes: list[int]
    weighting_method: str
    sidecar_dataset_ids: list[str] = field(default_factory=list)
    uses_weighter: bool = True
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": {
                "type": self.config.policy.type,
                "pretrained_path": self.policy_path,
                "revision": self.policy_revision,
                "chunk_size": self.chunk_size,
                "device": self.device,
                "overrides": self.config.policy.overrides,
            },
            "dataset": {
                "repo_id": self.config.dataset.repo_id,
                "revision": self.config.dataset.revision,
                "root": self.config.dataset.root,
                "n_train_episodes": len(self.train_episodes),
                "n_val_episodes": len(self.val_episodes),
                "train_episodes": self.train_episodes,
                "val_episodes": self.val_episodes,
            },
            "weighting": {
                "method": self.weighting_method,
                "uses_weighter": self.uses_weighter,
                "alpha": self.config.weighting.effective_alpha(),
                "beta_visibility": self.config.weighting.beta_visibility,
                "beta_perception": self.config.weighting.beta_perception,
                "beta_reliability": self.config.weighting.beta_reliability,
                "w_min": self.config.weighting.w_min,
                "chunk_alignment": self.config.weighting.chunk_alignment,
                "padding_normalization": self.config.weighting.padding_normalization,
                "hard_filter_threshold": self.config.weighting.hard_filter_threshold,
                "sidecar_dataset_ids": self.sidecar_dataset_ids,
            },
            "train": {
                "steps": self.config.train.steps,
                "batch_size": self.config.train.batch_size,
                "seed": self.config.train.seed,
                "lr": self.config.train.lr,
                "output_dir": self.config.train.output_dir,
            },
            "notes": self.notes,
        }


def read_checkpoint_chunk_size(
    pretrained_path: str, revision: str | None = None
) -> int | None:
    """Read ``chunk_size`` from the checkpoint's own ``config.json``.

    Preferred over hard-coding 50: the value belongs to the checkpoint, and a
    future SmolVLA release may change it.
    """
    local = Path(pretrained_path) / "config.json"
    if local.exists():
        data = json.loads(local.read_text(encoding="utf-8"))
        return data.get("chunk_size")
    try:
        from ..data.hub import download_file

        path = download_file(
            pretrained_path, "config.json", repo_type="model", revision=revision
        )
    except Exception:
        return None
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")).get("chunk_size")
    except (OSError, json.JSONDecodeError):
        return None


def build_training_plan(
    cfg: Config,
    *,
    train_episodes: list[int],
    val_episodes: list[int] | None = None,
    sidecar: ScoreSidecar | None = None,
) -> SmolVLATrainingPlan:
    """Resolve the run configuration without starting it."""
    notes: list[str] = []
    if cfg.weighting.method != "uniform":
        # Fail before anything is written: weighting needs svdt's loss adapter.
        check_supported(cfg.policy.type)
    chunk_size = cfg.policy.chunk_size
    if chunk_size is None and not cfg.policy.pretrained_path:
        notes.append(
            "no pretrained_path: the policy is trained from scratch and chunk_size "
            "is LeRobot's default for this policy type; set policy.chunk_size to "
            "record it here"
        )
    elif chunk_size is None:
        chunk_size = read_checkpoint_chunk_size(
            cfg.policy.pretrained_path, cfg.policy.revision
        )
        if chunk_size is None:
            notes.append(
                "chunk_size could not be read from the checkpoint; set "
                "policy.chunk_size explicitly if a chunk-aggregating alignment "
                "is used"
            )
        else:
            notes.append(f"chunk_size={chunk_size} read from the checkpoint config")

    uniform = cfg.weighting.method == "uniform"
    if uniform:
        notes.append(
            "uniform weighting installs no sample weighter, so training follows "
            "LeRobot's original reduction='mean' loss and is bit-identical to the "
            "unweighted baseline"
        )

    device = resolve_device(cfg.policy.device)
    if device == "cpu":
        notes.append(
            f"no accelerator detected; {cfg.policy.type} training on CPU is "
            "impractically slow and is intended only as a smoke test"
        )

    return SmolVLATrainingPlan(
        config=cfg,
        policy_path=cfg.policy.pretrained_path,
        policy_revision=cfg.policy.revision,
        chunk_size=chunk_size,
        device=device,
        train_episodes=sorted(train_episodes),
        val_episodes=sorted(val_episodes or []),
        weighting_method=cfg.weighting.method,
        sidecar_dataset_ids=[sidecar.dataset_id] if sidecar is not None else [],
        uses_weighter=not uniform,
        notes=notes,
    )


def make_weighter(
    cfg: Config,
    sidecar: ScoreSidecar,
    *,
    chunk_size: int | None,
    device: Any = None,
) -> TrustSampleWeighter | None:
    """Build the sample weighter, or ``None`` for the uniform baseline."""
    if cfg.weighting.method in {"uniform", "small_loss"}:
        # small_loss has no precomputed weights: the loop ranks each batch.
        return None
    register_with_lerobot()
    manifest = None
    if cfg.weighting.method == "oracle":
        from ..io_utils import read_json

        path = Path(
            cfg.dataset.corruption_manifest
            or Path(cfg.paths.manifest_dir) / "corruption_manifest.json"
        )
        manifest = read_json(path)
        if not isinstance(manifest, dict):
            raise FileNotFoundError(
                f"weighting.method=oracle: no corruption manifest at {path}. Run "
                "`svdt team-manifest` (v1 Hub repos) or `svdt corrupt` first."
            )
    return TrustSampleWeighter(
        sidecar,
        cfg.weighting,
        dataset_id=sidecar.dataset_id,
        chunk_size=chunk_size,
        device=device,
        selective=cfg.selective_input,
        cameras=[c.key for c in cfg.dataset.cameras],
        corruption_manifest=manifest,
    )


def make_camera_gate(cfg: Config, sidecar: ScoreSidecar | None):
    """The camera-level input gate, or ``None`` when ``gating: off``."""
    if cfg.selective_input.gating == "off":
        return None
    from ..weighting.selective import CameraGate

    return CameraGate(
        cfg.selective_input,
        cameras=[c.key for c in cfg.dataset.cameras],
        sidecar=sidecar,
        dataset_id=sidecar.dataset_id if sidecar is not None else cfg.dataset.name,
    )


def needs_sidecar(cfg: Config) -> bool:
    """Weighting or trust-matched camera gating reads the score sidecar."""
    gating = cfg.selective_input
    return (
        cfg.weighting.method not in {"uniform", "small_loss"}
        or gating.gating == "trust"
        or (gating.gating == "random" and gating.random_drop_rate is None)
    )


def check_training_requirements() -> dict[str, Any]:
    """Report whether the real training path can run, and why not if it cannot."""
    torch_info = probe_import("torch")
    lerobot_info = probe_import("lerobot")
    blockers: list[str] = []
    if not torch_info.get("importable"):
        blockers.append(
            f"torch is not importable ({torch_info.get('error_type')}: "
            f"{str(torch_info.get('error'))[:160]})"
        )
    if not lerobot_info.get("importable"):
        blockers.append(
            "lerobot is not importable; install with pip install 'svdt[lerobot]'"
        )
    return {
        "can_train": not blockers,
        "blockers": blockers,
        "torch": torch_info,
        "lerobot": lerobot_info,
    }


def run_lerobot_training(
    cfg: Config,
    *,
    train_episodes: list[int],
    val_episodes: list[int] | None = None,
    sidecar_root: str | Path | None = None,
    sidecar_dataset_id: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fine-tune SmolVLA through LeRobot, with trust weighting if configured.

    Always writes a plan + run manifest first, so a run that cannot start on
    this machine still leaves a complete, reproducible record. ``dry_run`` stops
    after that.
    """
    sidecar: ScoreSidecar | None = None
    if needs_sidecar(cfg):
        root = sidecar_root or cfg.paths.sidecar_root
        dataset_id = sidecar_dataset_id or cfg.dataset.name
        sidecar = load_sidecar(root, dataset_id)

    plan = build_training_plan(
        cfg,
        train_episodes=train_episodes,
        val_episodes=val_episodes,
        sidecar=sidecar,
    )
    out_dir = ensure_dir(Path(cfg.train.output_dir))
    requirements = check_training_requirements()
    manifest = {
        "kind": "train_run",
        "plan": plan.to_dict(),
        "requirements": requirements,
        "environment": collect(
            command="train", config=cfg.to_dict(), seed=cfg.train.seed
        ),
    }
    write_json(out_dir / "train_plan.json", manifest)

    if dry_run:
        return {"status": "dry_run", "plan": plan.to_dict(), "output_dir": str(out_dir)}
    if not requirements["can_train"]:
        raise TrainingUnavailable(
            "SmolVLA training cannot run here:\n  - "
            + "\n  - ".join(requirements["blockers"])
            + "\nThe resolved plan was still written to "
            f"{out_dir / 'train_plan.json'}; run `svdt train` on a machine with an "
            "importable torch and lerobot, or use --backend reference for the "
            "torch-free smoke test."
        )

    return _run_with_lerobot(cfg, plan, sidecar, out_dir)


def smolvla_elementwise_losses(policy, batch, *, noise=None, time=None):
    """SmolVLA's ``(B, H, D)`` flow-matching loss before any reduction.

    Mirrors ``SmolVLAPolicy.forward`` of lerobot 0.6.1 step for step up to the
    point where it reduces: the same input preparation and ``model.forward``,
    cropped to the real action dimensions, with out-of-episode steps zeroed.
    Returns ``(losses, action_is_pad)``. The version pin matters:
    ``tests/test_smolvla_parity.py`` checks on the real checkpoint that
    all-ones step weights reproduce ``policy.forward`` exactly.
    """
    from lerobot.utils.constants import (
        ACTION,
        OBS_LANGUAGE_ATTENTION_MASK,
        OBS_LANGUAGE_TOKENS,
        OBS_STATE,
    )

    config = policy.config
    if getattr(config, "adapt_to_pi_aloha", False):
        batch[OBS_STATE] = policy._pi_aloha_decode_state(batch[OBS_STATE])
        batch[ACTION] = policy._pi_aloha_encode_actions_inv(batch[ACTION])
    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    lang_tokens = batch[OBS_LANGUAGE_TOKENS]
    lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
    actions = policy.prepare_action(batch)
    actions_is_pad = batch.get("action_is_pad")
    losses = policy.model.forward(
        images, img_masks, lang_tokens, lang_masks, state, actions, noise, time
    )
    losses = losses[:, :, : config.action_feature.shape[0]]
    if actions_is_pad is not None:
        losses = losses * (~actions_is_pad).unsqueeze(-1)
    return losses, actions_is_pad


def _make_processors(cfg: Config, policy, policy_cfg, dataset, device):
    """Processors as lerobot 0.6.1's training script builds them for a fresh
    fine-tune of a pretrained checkpoint: the checkpoint's pipeline, with the
    (un)normaliser re-fitted to *this* dataset's features and statistics.

    Loading the checkpoint pipeline as-is would normalise with the statistics
    of the data ``smolvla_base`` was trained on (a 6-D arm), not this dataset.
    """
    from lerobot.policies.factory import make_pre_post_processors

    stats = dataset.meta.stats
    norm_map = policy.config.normalization_mapping
    preprocessor_overrides = {
        "device_processor": {"device": device.type},
        "normalizer_processor": {
            "features": {**policy.config.input_features, **policy.config.output_features},
            "norm_map": norm_map,
            "stats": stats,
        },
        "rename_observations_processor": {"rename_map": {}},
    }
    postprocessor_overrides = {
        "unnormalizer_processor": {
            "features": policy.config.output_features,
            "norm_map": norm_map,
            "stats": stats,
        },
    }
    return make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=cfg.policy.pretrained_path,
        pretrained_revision=cfg.policy.revision,
        dataset_stats=stats,
        preprocessor_overrides=preprocessor_overrides,
        postprocessor_overrides=postprocessor_overrides,
    )


def _autocast_settings(policy_cfg, device):
    """``(autocast dtype or None, needs GradScaler)`` following lerobot 0.6.1.

    A policy config with a ``dtype`` field drives mixed precision from it;
    otherwise ``use_amp`` enables torch's default autocast dtype for the
    device. SmolVLA has no ``dtype`` field, so it trains in float32 unless
    ``policy.use_amp`` is set.
    """
    import torch

    if device.type == "cpu" and not hasattr(policy_cfg, "dtype"):
        return None, False
    dtype = None
    if hasattr(policy_cfg, "dtype"):
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(
            str(getattr(policy_cfg, "dtype"))
        )
    elif getattr(policy_cfg, "use_amp", False):
        dtype = torch.get_autocast_dtype(device.type)
    return dtype, dtype == torch.float16


def _run_with_lerobot(
    cfg: Config,
    plan: SmolVLATrainingPlan,
    sidecar: ScoreSidecar | None,
    out_dir: Path,
) -> dict[str, Any]:
    """The real fine-tuning loop. Only reached when torch and lerobot import.

    Mirrors lerobot 0.6.1's ``lerobot_train`` for everything that changes the
    optimisation: dataset-fitted processors, uint8 -> [0, 1] camera frames,
    ``EpisodeAwareSampler``, the policy's own AdamW + cosine-with-warmup
    presets, gradient clipping and mixed precision. Only the loss reduction
    differs, and only when a weighter is installed.
    """
    from contextlib import nullcontext

    import torch
    from lerobot.datasets import EpisodeAwareSampler
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_policy
    from lerobot.utils.collate import lerobot_collate_fn

    from ..weighting.loss import torch_step_weighted_loss, torch_weighted_per_sample_loss
    from ..weighting.weights import small_loss_batch_weights
    from .policy_losses import elementwise_losses, per_sample_losses

    small_loss = cfg.weighting.method == "small_loss"

    device = torch.device(plan.device)
    torch.manual_seed(cfg.train.seed)

    policy_cls_cfg = _make_policy_config(cfg)
    if cfg.train.lr is not None:
        # One knob for both presets, as `--policy.optimizer_lr` is in lerobot.
        policy_cls_cfg.optimizer_lr = float(cfg.train.lr)
    # An empty episode list means "every episode of the repo": the team's v1
    # Hub datasets publish the training split as its own repo.
    episodes = plan.train_episodes or None
    dataset = LeRobotDataset(
        cfg.dataset.repo_id,
        root=cfg.dataset.root,
        episodes=episodes,
        revision=cfg.dataset.revision,
        delta_timestamps=None,
    )
    delta = resolve_delta_timestamps(policy_cls_cfg, dataset.meta)
    if delta is not None:
        dataset = LeRobotDataset(
            cfg.dataset.repo_id,
            root=cfg.dataset.root,
            episodes=episodes,
            revision=cfg.dataset.revision,
            delta_timestamps=delta,
        )

    policy = make_policy(policy_cls_cfg, ds_meta=dataset.meta)
    preprocessor, postprocessor = _make_processors(cfg, policy, policy_cls_cfg, dataset, device)
    policy.to(device)
    policy.train()

    weighter = make_weighter(
        cfg, sidecar, chunk_size=plan.chunk_size, device=device
    ) if sidecar is not None else None
    camera_gate = make_camera_gate(cfg, sidecar)

    optimizer_cfg = policy_cls_cfg.get_optimizer_preset()
    optimizer = optimizer_cfg.build(policy.get_optim_params())
    # ACT has no scheduler preset (constant lr), as in lerobot_train.
    scheduler_cfg = policy_cls_cfg.get_scheduler_preset()
    lr_scheduler = (
        scheduler_cfg.build(optimizer, cfg.train.steps) if scheduler_cfg is not None else None
    )
    grad_clip_norm = float(optimizer_cfg.grad_clip_norm)
    amp_dtype, needs_scaler = _autocast_settings(policy_cls_cfg, device)
    scaler = torch.amp.GradScaler(device.type) if needs_scaler else None

    def autocast():
        if amp_dtype is None:
            return nullcontext()
        return torch.autocast(device_type=device.type, dtype=amp_dtype)

    sampler = EpisodeAwareSampler(
        dataset.meta.episodes["dataset_from_index"],
        dataset.meta.episodes["dataset_to_index"],
        episode_indices_to_use=dataset.episodes,
        drop_n_last_frames=getattr(policy_cls_cfg, "drop_n_last_frames", 0),
        shuffle=True,
        seed=cfg.train.seed,
        absolute_to_relative_idx=dataset.absolute_to_relative_idx,
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=cfg.train.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        collate_fn=lerobot_collate_fn if dataset.meta.has_language_columns else None,
    )
    camera_keys = list(dataset.meta.camera_keys)
    trainable = [p for p in policy.parameters() if p.requires_grad]

    history: list[dict[str, Any]] = []
    step = 0
    done = False
    while not done:
        for batch in loader:
            if step >= cfg.train.steps:
                done = True
                break
            for cam_key in camera_keys:
                if cam_key in batch and batch[cam_key].dtype == torch.uint8:
                    batch[cam_key] = batch[cam_key].to(dtype=torch.float32) / 255.0
            # The weighter needs the *raw* identity columns (frame_index),
            # which the preprocessor drops.
            weights, weight_stats = (
                weighter.compute_batch_weights(batch) if weighter is not None else (None, {"type": "uniform"})
            )
            if camera_gate is not None:
                # Camera-level selection: masked views are blanked in [0, 1]
                # pixel space, before the policy's normaliser sees them.
                weight_stats.update(camera_gate.apply(batch))
            processed = preprocessor(batch)
            with autocast():
                if small_loss:
                    # Loss-based baseline: rank this batch by its own detached
                    # per-sample loss; no score sidecar is involved.
                    per_sample, valid_steps, terms = per_sample_losses(policy, processed)
                    active = step >= cfg.weighting.small_loss_warmup_steps
                    w_np, sl_info = small_loss_batch_weights(
                        per_sample.detach().float().cpu().numpy(),
                        fraction=cfg.weighting.small_loss_fraction if active else 0.0,
                        w_min=cfg.weighting.w_min,
                    )
                    weights = torch.as_tensor(w_np, device=per_sample.device)
                    loss, info = torch_weighted_per_sample_loss(
                        per_sample,
                        weights,
                        valid_steps=valid_steps,
                        padding_normalization=cfg.weighting.padding_normalization,
                    )
                    if terms is not None:
                        loss = terms.add_regularizer(loss)
                        weight_stats.update(terms.info)
                    weight_stats.update(info)
                    weight_stats.update(sl_info)
                    weight_stats["type"] = "small_loss"
                    weight_stats["mean_weight"] = round(float(w_np.mean()), 6)
                elif weighter is None:
                    loss, _ = policy.forward(processed)
                elif weighter.per_step:
                    terms = elementwise_losses(policy, processed)
                    loss, info = torch_step_weighted_loss(
                        terms.losses, weights, terms.action_is_pad
                    )
                    loss = terms.add_regularizer(loss)
                    weight_stats.update(info)
                    weight_stats.update(terms.info)
                else:
                    per_sample, valid_steps, terms = per_sample_losses(policy, processed)
                    loss, info = torch_weighted_per_sample_loss(
                        per_sample,
                        weights,
                        valid_steps=valid_steps,
                        padding_normalization=cfg.weighting.padding_normalization,
                    )
                    if terms is not None:
                        loss = terms.add_regularizer(loss)
                        weight_stats.update(terms.info)
                    weight_stats.update(info)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable, grad_clip_norm if grad_clip_norm > 0 else float("inf")
            )
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if lr_scheduler is not None:
                lr_scheduler.step()
            step += 1

            if step % max(1, cfg.train.log_freq) == 0 or step == 1:
                record = {
                    "step": step,
                    "loss": float(loss.detach().item()),
                    "grad_norm": float(grad_norm),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    **{
                        k: v
                        for k, v in weight_stats.items()
                        if isinstance(v, (int, float, str, bool))
                    },
                }
                history.append(record)
                print(json.dumps(record))
            if cfg.train.save_freq and step % cfg.train.save_freq == 0:
                _save(policy, preprocessor, postprocessor, out_dir / f"step_{step:08d}")

    final_dir = out_dir / "final"
    _save(policy, preprocessor, postprocessor, final_dir)
    result = {
        "status": "trained",
        "steps": step,
        "output_dir": str(out_dir),
        "checkpoint": str(final_dir),
        "history": history,
        "optimisation": {
            "optimizer": type(optimizer).__name__,
            "peak_lr": float(policy_cls_cfg.optimizer_lr),
            "scheduler": type(scheduler_cfg).__name__ if scheduler_cfg is not None else None,
            "grad_clip_norm": grad_clip_norm,
            "autocast_dtype": str(amp_dtype) if amp_dtype is not None else None,
            "processors": (
                "checkpoint pipeline, normaliser refit to dataset.meta.stats"
                if cfg.policy.pretrained_path
                else "fresh pipeline fitted to dataset.meta.stats"
            ),
        },
        "weighting": (
            weighter.get_stats()
            if weighter is not None
            else {
                "type": "small_loss",
                "small_loss_fraction": cfg.weighting.small_loss_fraction,
                "small_loss_warmup_steps": cfg.weighting.small_loss_warmup_steps,
                "w_min": cfg.weighting.w_min,
            }
            if small_loss
            else {"type": "uniform"}
        ),
        "selective_input": camera_gate.get_stats() if camera_gate is not None else {"gating": "off"},
        "plan": plan.to_dict(),
    }
    write_json(out_dir / "train_result.json", result)
    return result


def _make_policy_config(cfg: Config):
    """Build the LeRobot policy config for the configured checkpoint."""
    from lerobot.policies.factory import make_policy_config

    overrides = dict(cfg.policy.overrides)
    if cfg.policy.chunk_size is not None:
        overrides.setdefault("chunk_size", cfg.policy.chunk_size)
    if cfg.policy.n_action_steps is not None:
        overrides.setdefault("n_action_steps", cfg.policy.n_action_steps)
    policy_cfg = make_policy_config(cfg.policy.type, **overrides)
    policy_cfg.pretrained_path = cfg.policy.pretrained_path
    policy_cfg.device = resolve_device(cfg.policy.device)
    policy_cfg.use_amp = cfg.policy.use_amp
    return policy_cfg


def _save(policy, preprocessor, postprocessor, path: Path) -> None:
    ensure_dir(path)
    policy.save_pretrained(path)
    preprocessor.save_pretrained(path)
    postprocessor.save_pretrained(path)
