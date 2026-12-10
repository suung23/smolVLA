"""Offline evaluation of a trained checkpoint on held-out episodes.

``svdt policy-eval`` answers "how far are this policy's action chunks from the
recorded ones on clean episodes it never trained on". For the cabinet data,
which has no simulator, this is the policy-quality number (EXPERIMENTS.md E2,
E5, E7); for the sim benchmark it sits beside the rollout success rate.

What is compared, exactly: for each evaluated frame ``t`` the policy predicts
its whole chunk from the observation at ``t`` (``predict_action_chunk``, the
same call ``select_action`` makes), the policy's own saved postprocessor maps
it back to dataset units, and it is compared with the recorded actions
``t .. t+H-1``, padded steps excluded. Errors are therefore in the dataset's
action units (joint radians for ALOHA), comparable across weighting methods.

The accumulation is plain numpy (:class:`ChunkErrorAccumulator`) and unit
tested without torch; :func:`run_policy_eval` is the thin lerobot driver.

Caveats that belong next to every number this produces:

* Offline action error is a proxy. It does not measure closed-loop success,
  and a lower MAE need not mean a higher success rate.
* ACT evaluates with its VAE latent at the prior mean (deterministic).
  SmolVLA *samples* its chunk; the torch seed is fixed so a run is
  reproducible, but the number carries sampling noise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


class ChunkErrorAccumulator:
    """Streaming absolute-error statistics over ``(B, H, D)`` chunk batches."""

    def __init__(self, action_dim: int, horizon: int, gripper_indices: Sequence[int] = ()) -> None:
        self.dim = int(action_dim)
        self.horizon = int(horizon)
        self.gripper = [int(i) for i in gripper_indices if 0 <= int(i) < self.dim]
        self._abs_dim = np.zeros(self.dim)  # sum |err| per joint
        self._sq = 0.0
        self._abs_step = np.zeros(self.horizon)  # sum over joints of |err|, per horizon step
        self._steps_at = np.zeros(self.horizon, dtype=np.int64)  # valid chunks per horizon step
        self._n_steps = 0
        self._episode: dict[int, list[float]] = {}  # episode -> [sum |err|, n elements]
        self.n_chunks = 0

    def update(
        self,
        pred: np.ndarray,
        target: np.ndarray,
        pad_mask: np.ndarray | None,
        episode_index: np.ndarray,
    ) -> None:
        p = np.asarray(pred, dtype=np.float64)
        t = np.asarray(target, dtype=np.float64)
        if p.ndim != 3 or p.shape != t.shape:
            raise ValueError(f"expected matching (B, H, D) chunks, got {p.shape} and {t.shape}")
        if p.shape[1] != self.horizon or p.shape[2] != self.dim:
            raise ValueError(
                f"chunk {p.shape[1:]} does not match accumulator ({self.horizon}, {self.dim})"
            )
        valid = (
            np.ones(p.shape[:2], dtype=bool)
            if pad_mask is None
            else ~np.asarray(pad_mask, dtype=bool)
        )
        err = np.abs(p - t) * valid[..., None]
        self._abs_dim += err.sum(axis=(0, 1))
        self._sq += float((((p - t) ** 2) * valid[..., None]).sum())
        self._abs_step += err.sum(axis=(0, 2))
        self._steps_at += valid.sum(axis=0)
        self._n_steps += int(valid.sum())
        per_sample = err.sum(axis=(1, 2))
        per_count = valid.sum(axis=1) * self.dim
        for e, s, c in zip(np.asarray(episode_index).reshape(-1), per_sample, per_count):
            acc = self._episode.setdefault(int(e), [0.0, 0])
            acc[0] += float(s)
            acc[1] += int(c)
        self.n_chunks += p.shape[0]

    def result(self) -> dict[str, Any]:
        n_el = max(self._n_steps * self.dim, 1)
        per_dim = self._abs_dim / max(self._n_steps, 1)
        per_step = [
            round(float(self._abs_step[h] / (self._steps_at[h] * self.dim)), 6)
            if self._steps_at[h] > 0
            else None
            for h in range(self.horizon)
        ]
        per_episode = {
            str(e): round(s / max(c, 1), 6) for e, (s, c) in sorted(self._episode.items())
        }
        episode_values = np.asarray(list(per_episode.values()), dtype=np.float64)
        out: dict[str, Any] = {
            "action_mae": round(float(self._abs_dim.sum() / n_el), 6),
            "action_rmse": round(float(np.sqrt(self._sq / n_el)), 6),
            "first_step_mae": per_step[0] if per_step else None,
            "per_dim_mae": [round(float(x), 6) for x in per_dim],
            "per_step_mae": per_step,
            "per_episode_mae": per_episode,
            "n_chunks": int(self.n_chunks),
            "n_valid_steps": int(self._n_steps),
            "n_episodes": len(per_episode),
            "chunk_size": self.horizon,
        }
        if self.gripper:
            out["gripper_mae"] = round(float(per_dim[self.gripper].mean()), 6)
            arm = [i for i in range(self.dim) if i not in self.gripper]
            out["arm_mae"] = round(float(per_dim[arm].mean()), 6) if arm else None
        if episode_values.size:
            out["episode_mae_mean"] = round(float(episode_values.mean()), 6)
            out["episode_mae_ci95_bootstrap"] = bootstrap_ci(episode_values)
        return out


def bootstrap_ci(values: np.ndarray, *, n_boot: int = 2000, seed: int = 0) -> list[float] | None:
    """95 % percentile bootstrap of the mean over episodes (the sampling unit)."""
    v = np.asarray(values, dtype=np.float64)
    if v.size < 2:
        return None
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def paired_episode_difference(
    a: Mapping[str, float], b: Mapping[str, float], *, n_boot: int = 5000, seed: int = 0
) -> dict[str, Any]:
    """Paired bootstrap of ``mean(a - b)`` over the episodes both runs evaluated.

    ``a``/``b`` are two reports' ``per_episode_mae``. A CI that excludes 0 is
    the criterion EXPERIMENTS.md uses to call one method better.
    """
    common = sorted(set(a) & set(b), key=lambda k: int(k))
    if len(common) < 2:
        return {"n_episodes": len(common), "mean_difference": None, "ci95": None}
    d = np.asarray([float(a[k]) - float(b[k]) for k in common])
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n_episodes": len(common),
        "mean_difference": round(float(d.mean()), 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "excludes_zero": bool(lo > 0 or hi < 0),
    }


def resolve_eval_dataset(cfg, split: str) -> dict[str, Any]:
    """Which repo/root/episodes hold ``split`` for this config.

    ``split_source: repo`` -> the split's own repo (``dataset.eval_repos``),
    looked up next to the training repo's local root. ``manifest`` -> the same
    repo, restricted to the split's episodes from ``svdt split``.
    """
    ds = cfg.dataset
    if ds.split_source == "repo":
        repo_id = ds.eval_repos.get(split)
        if repo_id is None:
            raise ValueError(
                f"dataset.eval_repos has no {split!r} repo; known: {sorted(ds.eval_repos)}"
            )
        root = None
        if ds.root:
            candidate = Path(ds.root).parent / repo_id.split("/")[-1]
            root = str(candidate) if candidate.exists() else None
        return {"repo_id": repo_id, "root": root, "episodes": None, "revision": ds.revision}

    from ..data.splits import load_split

    episodes = load_split(cfg.paths.manifest_dir, ds.name).episodes(split)
    if not episodes:
        raise ValueError(f"split {split!r} of {ds.name!r} has no episodes")
    return {
        "repo_id": ds.repo_id,
        "root": ds.root,
        "episodes": sorted(int(e) for e in episodes),
        "revision": ds.revision,
    }


def load_checkpoint(checkpoint: str, device: str = "auto"):
    """``(policy, policy_cfg, preprocessor, postprocessor, device)`` from ``svdt train`` output."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies import get_policy_class, make_pre_post_processors

    from ..env_info import resolve_device

    dev = resolve_device(device)
    policy_cfg = PreTrainedConfig.from_pretrained(checkpoint)
    policy_cfg.pretrained_path = checkpoint
    policy_cfg.device = dev
    policy = get_policy_class(policy_cfg.type).from_pretrained(checkpoint, config=policy_cfg)
    policy.to(dev)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=checkpoint,
        preprocessor_overrides={"device_processor": {"device": str(dev)}},
    )
    return policy, policy_cfg, preprocessor, postprocessor, dev


def run_policy_eval(
    checkpoint: str,
    *,
    repo_id: str,
    root: str | None = None,
    episodes: Sequence[int] | None = None,
    revision: str | None = None,
    batch_size: int = 16,
    num_workers: int = 0,
    stride: int = 1,
    device: str = "auto",
    seed: int = 0,
    gripper_indices: Sequence[int] = (),
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Action-chunk error of ``checkpoint`` on a held-out LeRobot dataset.

    ``stride`` evaluates every ``stride``-th frame (chunks from neighbouring
    frames overlap almost entirely, so a stride of 5-10 loses little).
    """
    import torch
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.collate import lerobot_collate_fn

    if stride < 1:
        raise ValueError("stride must be >= 1")
    torch.manual_seed(seed)
    policy, policy_cfg, preprocessor, postprocessor, dev = load_checkpoint(checkpoint, device)

    eps = list(episodes) if episodes is not None else None
    dataset = LeRobotDataset(repo_id, root=root, episodes=eps, revision=revision, delta_timestamps=None)
    delta = resolve_delta_timestamps(policy_cfg, dataset.meta)
    if delta is not None:
        dataset = LeRobotDataset(repo_id, root=root, episodes=eps, revision=revision, delta_timestamps=delta)
    indices = list(range(0, len(dataset), stride))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=lerobot_collate_fn if dataset.meta.has_language_columns else None,
    )
    camera_keys = list(dataset.meta.camera_keys)

    acc: ChunkErrorAccumulator | None = None
    n_batches = 0
    for batch in loader:
        if max_batches is not None and n_batches >= max_batches:
            break
        for cam in camera_keys:
            if cam in batch and batch[cam].dtype == torch.uint8:
                batch[cam] = batch[cam].to(dtype=torch.float32) / 255.0
        target = batch["action"].detach().cpu().numpy()
        if target.ndim == 2:
            target = target[:, None, :]
        pad = batch.get("action_is_pad")
        pad_np = pad.detach().cpu().numpy().astype(bool) if pad is not None else None
        episode_index = batch["episode_index"].detach().cpu().numpy().reshape(-1)

        processed = preprocessor(batch)
        policy.reset()  # no state may leak between unrelated frames
        with torch.no_grad():
            chunk = policy.predict_action_chunk(processed)
        pred = postprocessor(chunk).detach().float().cpu().numpy()

        horizon = min(pred.shape[1], target.shape[1])
        pred, target = pred[:, :horizon], target[:, :horizon]
        if pad_np is not None:
            pad_np = pad_np[:, :horizon]
        if acc is None:
            acc = ChunkErrorAccumulator(pred.shape[2], horizon, gripper_indices)
        acc.update(pred, target, pad_np, episode_index)
        n_batches += 1

    if acc is None:
        raise RuntimeError(f"no batches were evaluated from {repo_id!r}")
    return {
        "kind": "policy_eval",
        "checkpoint": str(checkpoint),
        "policy_type": str(policy_cfg.type),
        "eval_repo": repo_id,
        "eval_root": root,
        "eval_episodes": None if eps is None else len(eps),
        "stride": stride,
        "seed": seed,
        "truncated_at_max_batches": bool(max_batches is not None and n_batches >= max_batches),
        "stochastic_policy": str(policy_cfg.type) != "act",
        **acc.result(),
    }
