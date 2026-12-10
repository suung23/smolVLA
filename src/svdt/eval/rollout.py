"""Optional rollout evaluation, with an explicit refusal when it is not valid.

The project description is specific about this, and so is this module: rollout
success rate is reported **only** when a verified simulator matching the dataset
exists. Otherwise the metric is recorded as ``not_available`` with the reason.

State of the registry, checked against the upstream packages:

``lerobot/aloha_mobile_cabinet``
    ``gym-aloha`` registers only ``AlohaInsertion-v0`` and
    ``AlohaTransferCube-v0``. Neither is the mobile-cabinet task (open the top
    cabinet, store the pot, close it), and the dataset is a real-robot Mobile
    ALOHA recording with no released simulator. So rollout success rate for this
    dataset is ``not_available`` -- offline action metrics come first, and no
    real-robot evaluation is part of any default path. The same holds for the
    team's ``robotvision-vla/aloha-cabinet-v1-*`` repos derived from it.

``lerobot/aloha_sim_insertion_human`` / ``lerobot/aloha_sim_transfer_cube_human``
(and the ``_scripted`` twins)
    Recorded *in* ``gym_aloha/AlohaInsertion-v0`` / ``AlohaTransferCube-v0``:
    same 14-D joint-position action as the cabinet data, 50 fps, one ``top``
    camera. These are the closed-loop benchmark (``svdt rollout``). Variants
    built from them with ``svdt export-variants`` inherit the environment.

``svdt rollout`` drives a trained checkpoint through LeRobot's own evaluator
(``lerobot.scripts.lerobot_eval.eval_policy_all``), so the observation
handling, action chunking and success criterion are exactly LeRobot's.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

#: Datasets with a verified simulator, and the env id to use.
VERIFIED_ENVIRONMENTS: dict[str, dict[str, Any]] = {
    "lerobot/aloha_sim_insertion_human": {
        "env_id": "gym_aloha/AlohaInsertion-v0",
        "package": "gym_aloha",
        "obs_type": "pixels_agent_pos",
        "lerobot_env_type": "aloha",
        "lerobot_env_kwargs": {"task": "AlohaInsertion-v0", "episode_length": 400},
    },
    "lerobot/aloha_sim_insertion_scripted": {
        "env_id": "gym_aloha/AlohaInsertion-v0",
        "package": "gym_aloha",
        "obs_type": "pixels_agent_pos",
        "lerobot_env_type": "aloha",
        "lerobot_env_kwargs": {"task": "AlohaInsertion-v0", "episode_length": 400},
    },
    "lerobot/aloha_sim_transfer_cube_human": {
        "env_id": "gym_aloha/AlohaTransferCube-v0",
        "package": "gym_aloha",
        "obs_type": "pixels_agent_pos",
        "lerobot_env_type": "aloha",
        "lerobot_env_kwargs": {"task": "AlohaTransferCube-v0", "episode_length": 400},
    },
    "lerobot/aloha_sim_transfer_cube_scripted": {
        "env_id": "gym_aloha/AlohaTransferCube-v0",
        "package": "gym_aloha",
        "obs_type": "pixels_agent_pos",
        "lerobot_env_type": "aloha",
        "lerobot_env_kwargs": {"task": "AlohaTransferCube-v0", "episode_length": 400},
    },
}

#: Datasets explicitly known to have no validated simulator, with the reason.
KNOWN_UNAVAILABLE: dict[str, str] = {
    "lerobot/aloha_mobile_cabinet": (
        "gym-aloha registers only AlohaInsertion-v0 and AlohaTransferCube-v0; "
        "neither matches the mobile-cabinet task, and this dataset is a "
        "real-robot Mobile ALOHA recording with no released simulator"
    ),
}
for _cond in ("train_clean", "train_visual", "train_action", "train_both", "validation", "test"):
    KNOWN_UNAVAILABLE[f"robotvision-vla/aloha-cabinet-v1-{_cond}"] = (
        "derived from lerobot/aloha_mobile_cabinet (real robot, no simulator); "
        "use offline action metrics, and the aloha_sim_* benchmark for rollouts"
    )


@dataclass
class RolloutSupport:
    """Whether rollout evaluation is valid and runnable for a dataset."""

    status: str  # "available" | "not_available" | "missing_dependency"
    dataset: str
    env_id: str | None = None
    reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def runnable(self) -> bool:
        return self.status == "available"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rollout_success_rate_status": self.status,
            "dataset": self.dataset,
            "env_id": self.env_id,
            "reason": self.reason,
            **self.details,
        }


def check_rollout_support(
    repo_id: str, *, env_id: str | None = None
) -> RolloutSupport:
    """Decide whether a rollout number may be produced at all."""
    if repo_id in KNOWN_UNAVAILABLE and env_id is None:
        return RolloutSupport(
            status="not_available",
            dataset=repo_id,
            reason=KNOWN_UNAVAILABLE[repo_id],
            details={
                "guidance": (
                    "report offline action metrics (action MAE, action chunk "
                    "error) for this dataset; do not claim a rollout success rate"
                )
            },
        )

    entry = VERIFIED_ENVIRONMENTS.get(repo_id)
    resolved_env = env_id or (entry or {}).get("env_id")
    if resolved_env is None:
        return RolloutSupport(
            status="not_available",
            dataset=repo_id,
            reason=(
                f"no verified simulator is registered for {repo_id!r}. Pass "
                "eval.rollout_env_id explicitly only if you have confirmed the "
                "environment matches this dataset's task and action space."
            ),
        )

    package = (entry or {}).get("package", resolved_env.split("/")[0])
    if "/" in str(package):
        package = str(package).split("/")[0]
    try:
        import gymnasium  # noqa: F401
    except Exception as exc:
        return RolloutSupport(
            status="missing_dependency",
            dataset=repo_id,
            env_id=resolved_env,
            reason=f"gymnasium is not installed ({exc})",
        )
    try:
        __import__(package)
    except Exception as exc:
        return RolloutSupport(
            status="missing_dependency",
            dataset=repo_id,
            env_id=resolved_env,
            reason=(
                f"{package} is not installed ({exc}); "
                f"install the simulator package for {repo_id!r}"
            ),
        )
    return RolloutSupport(
        status="available",
        dataset=repo_id,
        env_id=resolved_env,
        details={k: v for k, v in (entry or {}).items() if k not in {"env_id", "package"}},
    )


def run_rollout(
    repo_id: str,
    policy_fn: Any,
    *,
    env_id: str | None = None,
    episodes: int = 20,
    seed: int = 0,
    max_steps: int | None = None,
    obs_type: str | None = None,
) -> dict[str, Any]:
    """Run closed-loop episodes and report the success rate.

    ``policy_fn(observation) -> action`` keeps this decoupled from any specific
    policy class, so the same adapter serves a SmolVLA policy and a scripted
    control used to sanity-check the harness.

    Returns a ``not_available`` record rather than raising when the dataset has
    no validated environment: a missing metric must be visible in the report,
    not an exception that hides the whole evaluation.
    """
    support = check_rollout_support(repo_id, env_id=env_id)
    if not support.runnable:
        return {
            "rollout_success_rate": None,
            **support.to_dict(),
        }

    import gymnasium as gym

    kwargs: dict[str, Any] = {}
    resolved_obs = obs_type or support.details.get("obs_type")
    if resolved_obs:
        kwargs["obs_type"] = resolved_obs
    env = gym.make(support.env_id, **kwargs)

    successes: list[bool] = []
    rewards: list[float] = []
    lengths: list[int] = []
    for episode in range(episodes):
        observation, info = env.reset(seed=seed + episode)
        done = False
        total = 0.0
        steps = 0
        success = bool(info.get("is_success", False))
        limit = max_steps or getattr(env.spec, "max_episode_steps", None) or 300
        while not done and steps < limit:
            action = policy_fn(observation)
            observation, reward, terminated, truncated, info = env.step(
                np.asarray(action).reshape(-1)
            )
            total += float(reward)
            steps += 1
            success = success or bool(info.get("is_success", False))
            done = bool(terminated or truncated)
        successes.append(success)
        rewards.append(total)
        lengths.append(steps)
    env.close()

    return {
        "rollout_success_rate": round(float(np.mean(successes)), 6),
        "rollout_success_rate_status": "available",
        "dataset": repo_id,
        "env_id": support.env_id,
        "episodes": episodes,
        "seed": seed,
        "mean_return": round(float(np.mean(rewards)), 6),
        "mean_episode_length": round(float(np.mean(lengths)), 3),
        "successes": int(np.sum(successes)),
    }


def rollout_placeholder(repo_id: str, *, env_id: str | None = None) -> dict[str, Any]:
    """The record an evaluation writes when rollout is skipped or impossible."""
    support = check_rollout_support(repo_id, env_id=env_id)
    return {"rollout_success_rate": None, **support.to_dict()}


def summarize_support(datasets: Mapping[str, str | None]) -> dict[str, Any]:
    """Support table for the README / manifest, one row per dataset."""
    return {
        repo_id: check_rollout_support(repo_id, env_id=env_id).to_dict()
        for repo_id, env_id in datasets.items()
    }


# --------------------------------------------------------------------------- #
# closed-loop evaluation of a trained checkpoint (svdt rollout)
# --------------------------------------------------------------------------- #


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95 % Wilson score interval for a success rate (sound at 0 % and 100 %)."""
    if n <= 0:
        return None
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * float(np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return round(max(0.0, centre - half), 6), round(min(1.0, centre + half), 6)


def resolve_rollout_env(
    repo_id: str, env_type: str | None, env_kwargs: Mapping[str, Any] | None
) -> tuple[str, dict[str, Any]]:
    """LeRobot env type + kwargs: explicit config first, then the registry."""
    entry = VERIFIED_ENVIRONMENTS.get(repo_id, {})
    resolved_type = env_type or entry.get("lerobot_env_type")
    if resolved_type is None:
        support = check_rollout_support(repo_id)
        raise RuntimeError(
            f"no rollout environment for {repo_id!r}: {support.reason or 'not registered'}. "
            "Set eval.rollout_env_type (and eval.rollout_env_kwargs) only for an "
            "environment that matches this dataset's task and action space."
        )
    kwargs = dict(entry.get("lerobot_env_kwargs", {})) if env_type is None else {}
    kwargs.update(dict(env_kwargs or {}))
    return resolved_type, kwargs


def run_checkpoint_rollout(
    checkpoint: str,
    *,
    repo_id: str,
    env_type: str | None = None,
    env_kwargs: Mapping[str, Any] | None = None,
    episodes: int = 50,
    start_seed: int = 100_000,
    n_envs: int = 1,
    device: str = "auto",
    videos_dir: str | None = None,
    max_episodes_rendered: int = 0,
) -> dict[str, Any]:
    """Closed-loop success rate of a checkpoint saved by ``svdt train``.

    Everything that defines the measurement is LeRobot's: the env config
    (``make_env_config``), env processors, the policy's own saved pre/post
    processors, ``select_action`` chunk execution, and ``eval_policy_all``'s
    success criterion (``info["is_success"]``; for gym-aloha, reward == 4).
    Seeds ``start_seed .. start_seed + episodes - 1`` give every condition
    the same initial states, so conditions are compared on paired episodes.
    """
    import torch
    from lerobot.envs import make_env, make_env_config, make_env_pre_post_processors
    from lerobot.policies import get_policy_class, make_pre_post_processors
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.scripts.lerobot_eval import eval_policy_all

    from ..env_info import resolve_device

    resolved_type, kwargs = resolve_rollout_env(repo_id, env_type, env_kwargs)
    env_cfg = make_env_config(resolved_type, **kwargs)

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
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
    envs = make_env(env_cfg, n_envs=n_envs)
    try:
        with torch.no_grad():
            info = eval_policy_all(
                envs=envs,
                policy=policy,
                env_preprocessor=env_pre,
                env_postprocessor=env_post,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                n_episodes=episodes,
                max_episodes_rendered=max_episodes_rendered,
                videos_dir=None if videos_dir is None else __import__("pathlib").Path(videos_dir),
                start_seed=start_seed,
            )
    finally:
        for group in envs.values():
            for vec in group.values():
                vec.close()

    successes: list[bool] = []
    for task in info.get("per_task", []):
        successes.extend(bool(x) for x in (task.get("metrics", {}).get("successes") or []))
    n = len(successes)
    k = int(sum(successes))
    overall = {k_: v for k_, v in info.get("overall", {}).items() if "video" not in k_}
    return {
        "kind": "rollout",
        "checkpoint": str(checkpoint),
        "dataset": repo_id,
        "env_type": resolved_type,
        "env_kwargs": kwargs,
        "episodes": n,
        "start_seed": start_seed,
        "successes": k,
        "rollout_success_rate": round(k / n, 6) if n else None,
        "rollout_success_rate_status": "available",
        "success_rate_ci95_wilson": wilson_interval(k, n),
        "per_episode_success": [int(x) for x in successes],
        "lerobot_overall": overall,
    }
