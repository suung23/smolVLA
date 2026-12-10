"""Run many (condition x method x seed) trainings and their evaluations.

A sweep plan is a small YAML file (see ``configs/sweeps/``)::

    name: e2_priority1
    output_root: outputs/sweeps
    base: [configs/train/cabinet_v1_act.yaml]      # applied first, to every run
    overrides: []                                  # -o overrides for every run
    conditions:
      both: {configs: [configs/dataset/cabinet_v1_train_both.yaml]}
    methods:
      uniform: {configs: [configs/weighting/uniform.yaml], overrides: [selective_input.gating=off]}
      factorized: {configs: [configs/weighting/factorized.yaml], overrides: [selective_input.gating=off]}
    seeds: [1000, 1001, 1002]
    eval: {splits: [test], stride: 5}              # policy-eval after each run
    rollout: null                                  # or {episodes: 50} for sim tasks
    exclude: [{condition: clean, method: oracle}]

Every run lives in ``<output_root>/<name>/<condition>__<method>__s<seed>/``:
``run.json`` (what was asked and its status), ``train.log``, the training
outputs, ``eval_<split>.json`` and optionally ``rollout.json``. A finished
step is never redone, so an interrupted sweep is resumed by running it again.

Runs are spread over the GPUs given with ``--gpus``, one run per GPU at a time
(``CUDA_VISIBLE_DEVICES``). On a shared server, list only GPUs that are free.
"""

from __future__ import annotations

import itertools
import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .io_utils import ensure_dir, read_json, write_json


@dataclass
class RunSpec:
    sweep: str
    condition: str
    method: str
    seed: int
    configs: list[str]
    overrides: list[str]
    run_dir: Path
    eval_splits: list[str] = field(default_factory=list)
    eval_stride: int = 5
    rollout: dict[str, Any] | None = None

    @property
    def name(self) -> str:
        return self.run_dir.name

    def _cli(self) -> list[str]:
        return [sys.executable, "-m", "svdt.cli"]

    def _config_args(self) -> list[str]:
        out: list[str] = []
        for c in self.configs:
            out += ["-c", c]
        return out

    def train_command(self) -> list[str]:
        cmd = self._cli() + ["train"] + self._config_args()
        for o in self.overrides + [f"train.seed={self.seed}", f"train.output_dir={self.run_dir.as_posix()}"]:
            cmd += ["-o", o]
        return cmd

    def eval_command(self, split: str) -> list[str]:
        cmd = self._cli() + ["policy-eval"] + self._config_args()
        for o in self.overrides:
            cmd += ["-o", o]
        return cmd + [
            (self.run_dir / "final").as_posix(),
            "--split", split,
            "--stride", str(self.eval_stride),
            "--out", (self.run_dir / f"eval_{split}.json").as_posix(),
        ]

    def rollout_command(self) -> list[str]:
        cmd = self._cli() + ["rollout"] + self._config_args()
        for o in self.overrides:
            cmd += ["-o", o]
        cmd += [(self.run_dir / "final").as_posix(), "--out", (self.run_dir / "rollout.json").as_posix()]
        if self.rollout and self.rollout.get("episodes"):
            cmd += ["--episodes", str(int(self.rollout["episodes"]))]
        return cmd

    # -- what is already done -------------------------------------------- #

    def trained(self) -> bool:
        result = read_json(self.run_dir / "train_result.json", {}) or {}
        return result.get("status") == "trained" and (self.run_dir / "final").exists()

    def evaluated(self, split: str) -> bool:
        return (self.run_dir / f"eval_{split}.json").exists()

    def rolled_out(self) -> bool:
        return (self.run_dir / "rollout.json").exists()

    def pending_steps(self) -> list[str]:
        steps = [] if self.trained() else ["train"]
        steps += [f"eval:{s}" for s in self.eval_splits if not self.evaluated(s)]
        if self.rollout and not self.rolled_out():
            steps.append("rollout")
        return steps


def load_plan(path: str | Path) -> dict[str, Any]:
    import yaml

    plan = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for key in ("name", "conditions", "methods", "seeds"):
        if not plan.get(key):
            raise ValueError(f"sweep plan {path} needs '{key}'")
    plan.setdefault("output_root", "outputs/sweeps")
    plan.setdefault("base", [])
    plan.setdefault("overrides", [])
    plan.setdefault("eval", {"splits": ["test"], "stride": 5})
    plan.setdefault("exclude", [])
    return plan


def _excluded(plan: Mapping[str, Any], condition: str, method: str, seed: int) -> bool:
    for rule in plan.get("exclude") or []:
        if all(
            str(rule[k]) == str(v)
            for k, v in (("condition", condition), ("method", method), ("seed", seed))
            if k in rule
        ):
            return True
    return False


def expand_plan(plan: Mapping[str, Any], *, only: Sequence[str] | None = None) -> list[RunSpec]:
    """All runs of a plan, in condition -> method -> seed order.

    ``only``: keep runs whose name contains any of these substrings.
    """
    root = Path(plan["output_root"]) / str(plan["name"])
    ev = plan.get("eval") or {}
    runs: list[RunSpec] = []
    for (cond, cspec), (meth, mspec), seed in itertools.product(
        plan["conditions"].items(), plan["methods"].items(), plan["seeds"]
    ):
        if _excluded(plan, cond, meth, int(seed)):
            continue
        cspec, mspec = cspec or {}, mspec or {}
        run = RunSpec(
            sweep=str(plan["name"]),
            condition=str(cond),
            method=str(meth),
            seed=int(seed),
            configs=list(plan["base"]) + list(cspec.get("configs", [])) + list(mspec.get("configs", [])),
            overrides=list(plan["overrides"]) + list(cspec.get("overrides", [])) + list(mspec.get("overrides", [])),
            run_dir=root / f"{cond}__{meth}__s{int(seed)}",
            eval_splits=list(ev.get("splits", [])),
            eval_stride=int(ev.get("stride", 5)),
            rollout=plan.get("rollout") or None,
        )
        if only and not any(o in run.name for o in only):
            continue
        runs.append(run)
    return runs


def _run_step(cmd: list[str], log: Path, env: Mapping[str, str]) -> int:
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n")
        fh.flush()
        return subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=dict(env))


def execute_run(run: RunSpec, gpu: str | None) -> dict[str, Any]:
    """Train (if needed), then evaluate; record everything in run.json."""
    ensure_dir(run.run_dir)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    info: dict[str, Any] = {
        "sweep": run.sweep,
        "condition": run.condition,
        "method": run.method,
        "seed": run.seed,
        "configs": run.configs,
        "overrides": run.overrides,
        "gpu": gpu,
        "train_command": run.train_command(),
        "steps": {},
    }
    previous = read_json(run.run_dir / "run.json", {}) or {}
    info["steps"] = dict(previous.get("steps", {}))

    plan: list[tuple[str, list[str]]] = []
    if not run.trained():
        plan.append(("train", run.train_command()))
    plan += [(f"eval:{s}", run.eval_command(s)) for s in run.eval_splits if not run.evaluated(s)]
    if run.rollout and not run.rolled_out():
        plan.append(("rollout", run.rollout_command()))

    status = "done"
    for step, cmd in plan:
        info["status"] = f"running {step}"
        write_json(run.run_dir / "run.json", info)
        t0 = time.time()
        code = _run_step(cmd, run.run_dir / "train.log", env)
        info["steps"][step] = {"exit_code": code, "seconds": round(time.time() - t0, 1)}
        if code != 0:
            status = f"failed at {step}"
            break  # evaluating a run whose training failed means nothing
    info["status"] = status
    write_json(run.run_dir / "run.json", info)
    return {"run": run.name, "status": status, "gpu": gpu}


def run_sweep(runs: Sequence[RunSpec], gpus: Sequence[str | None]) -> list[dict[str, Any]]:
    """Run ``runs`` with one worker per GPU; returns one status per run."""
    todo: "queue.Queue[RunSpec]" = queue.Queue()
    for r in runs:
        if r.pending_steps():
            todo.put(r)
    results: list[dict[str, Any]] = [
        {"run": r.name, "status": "already done", "gpu": None} for r in runs if not r.pending_steps()
    ]
    lock = threading.Lock()

    def worker(gpu: str | None) -> None:
        while True:
            try:
                run = todo.get_nowait()
            except queue.Empty:
                return
            res = execute_run(run, gpu)
            with lock:
                results.append(res)
                print(json.dumps(res), flush=True)

    threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in (gpus or [None])]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results
