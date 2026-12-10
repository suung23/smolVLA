"""Sweep runner and result aggregation. A fake CLI stands in for training."""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from svdt.eval.aggregate import aggregate_runs, collect_runs, crossed_bootstrap_ci, markdown_tables, mcnemar_exact
from svdt.sweep import RunSpec, expand_plan, run_sweep

FAKE_CLI = textwrap.dedent(
    """
    import json, os, sys
    from pathlib import Path
    args = sys.argv[1:]
    cmd = args[0]
    def opt(name):
        return args[args.index(name) + 1] if name in args else None
    overrides = [args[i + 1] for i, a in enumerate(args) if a == "-o"]
    if cmd == "train":
        out = Path([o.split("=", 1)[1] for o in overrides if o.startswith("train.output_dir=")][0])
        if any("weighting.method=broken" in o for o in overrides):
            print("simulated failure"); sys.exit(3)
        (out / "final").mkdir(parents=True, exist_ok=True)
        (out / "train_result.json").write_text(json.dumps({"status": "trained"}))
        log = Path(os.environ["FAKE_LOG"]); log.write_text(log.read_text() + f"train {out.name} gpu={os.environ.get('CUDA_VISIBLE_DEVICES')}\\n" if log.exists() else f"train {out.name}\\n")
    elif cmd == "policy-eval":
        run = Path(args[[i for i, a in enumerate(args) if a.endswith("/final")][0]]).parent
        bonus = 0.05 if "factorized" in run.name else 0.0
        seed = int(run.name.rsplit("s", 1)[1])
        per_ep = {str(e): 1.0 + 0.01 * e + 0.001 * (seed - 1000) - bonus for e in range(10)}
        Path(opt("--out")).write_text(json.dumps({"per_episode_mae": per_ep, "action_mae": sum(per_ep.values()) / 10}))
    """
)


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    script = tmp_path / "fake_cli.py"
    script.write_text(FAKE_CLI)
    monkeypatch.setattr(RunSpec, "_cli", lambda self: [sys.executable, str(script)])
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "calls.log"))
    return tmp_path / "calls.log"


def _plan(tmp_path, methods=None):
    return {
        "name": "toy",
        "output_root": str(tmp_path / "sweeps"),
        "base": ["base.yaml"],
        "overrides": ["train.steps=10"],
        "conditions": {"both": {"configs": ["both.yaml"]}, "clean": {"configs": ["clean.yaml"]}},
        "methods": methods or {
            "uniform": {"configs": ["u.yaml"], "overrides": ["selective_input.gating=off"]},
            "factorized": {"configs": ["f.yaml"]},
        },
        "seeds": [1000, 1001],
        "eval": {"splits": ["test"], "stride": 5},
        "exclude": [{"condition": "clean", "method": "factorized"}],
    }


def test_plan_expansion_orders_configs_and_excludes(tmp_path):
    runs = expand_plan(_plan(tmp_path))
    assert [r.name for r in runs] == [
        "both__uniform__s1000", "both__uniform__s1001", "both__factorized__s1000",
        "both__factorized__s1001", "clean__uniform__s1000", "clean__uniform__s1001",
    ]
    r = runs[0]
    assert r.configs == ["base.yaml", "both.yaml", "u.yaml"]
    assert r.overrides == ["train.steps=10", "selective_input.gating=off"]
    cmd = r.train_command()
    assert "train.seed=1000" in cmd and any(c.startswith("train.output_dir=") for c in cmd)
    assert r.eval_command("test")[-2:] == ["--out", (r.run_dir / "eval_test.json").as_posix()]
    assert [x.name for x in expand_plan(_plan(tmp_path), only=["clean"])] == ["clean__uniform__s1000", "clean__uniform__s1001"]


def test_sweep_runs_on_gpus_resumes_and_isolates_failures(tmp_path, fake_cli):
    plan = _plan(tmp_path)
    plan["methods"]["broken"] = {"configs": ["b.yaml"], "overrides": ["weighting.method=broken"]}
    runs = expand_plan(plan)
    results = run_sweep(runs, ["0", "1"])
    status = {r["run"]: r["status"] for r in results}
    assert status["both__uniform__s1000"] == "done"
    assert status["both__broken__s1000"] == "failed at train"
    assert not (runs[0].run_dir.parent / "both__broken__s1000" / "eval_test.json").exists()
    info = json.loads((runs[0].run_dir / "run.json").read_text())
    assert info["status"] == "done" and info["gpu"] in {"0", "1"} and info["steps"]["train"]["exit_code"] == 0
    assert {"gpu=0", "gpu=1"} <= {line.split()[-1] for line in fake_cli.read_text().splitlines()}

    trained_before = len(fake_cli.read_text().splitlines())
    again = run_sweep(expand_plan(plan), ["0"])
    again_status = {r["run"]: r["status"] for r in again}
    assert again_status["both__uniform__s1000"] == "already done"
    assert again_status["both__broken__s1000"] == "failed at train"  # retried, still failing
    assert len(fake_cli.read_text().splitlines()) == trained_before  # nothing retrained


def test_aggregate_tables_from_a_sweep(tmp_path, fake_cli):
    plan = _plan(tmp_path)
    plan["methods"]["oracle"] = {"configs": ["o.yaml"]}
    run_sweep(expand_plan(plan), ["0"])
    runs = collect_runs(Path(plan["output_root"]) / "toy")
    report = aggregate_runs(runs, n_boot=500)
    both = report["offline"]["both"]
    assert both["uniform"]["n_seeds"] == 2 and both["uniform"]["n_episodes"] == 10
    vs = both["factorized"]["vs_baseline"]
    assert vs["mean_difference"] == pytest.approx(-0.05, abs=1e-9)
    assert vs["better_than_baseline"] is True
    assert both["oracle"]["vs_baseline"]["better_than_baseline"] is False  # oracle == uniform in the fake
    assert "clean" in report["offline"] and "factorized" not in report["offline"]["clean"]
    md = markdown_tables(report, conditions=["both", "clean"])
    assert "| factorized |" in md and "*" in md


def test_crossed_bootstrap_and_mcnemar():
    m = np.array([[1.0, 2.0, 3.0], [1.1, 2.1, 3.1]])
    lo, hi = crossed_bootstrap_ci(m, n_boot=2000)
    assert lo < m.mean() < hi
    assert crossed_bootstrap_ci(np.array([[1.0]])) is None
    # 10 discordant pairs all favouring A: p = 2 * 0.5**10
    a = [1] * 10 + [1] * 5 + [0] * 5
    b = [0] * 10 + [1] * 5 + [0] * 5
    res = mcnemar_exact(a, b)
    assert res["only_a_succeeded"] == 10 and res["only_b_succeeded"] == 0
    assert res["p_value"] == pytest.approx(2 * 0.5**10, abs=1e-6)
    assert mcnemar_exact([1, 0], [1, 0])["p_value"] == 1.0


def test_rollout_aggregation_pairs_by_seed():
    runs = [
        {"run": "a", "condition": "both", "method": "uniform", "seed": 1, "per_episode_success": [0] * 10},
        {"run": "b", "condition": "both", "method": "factorized", "seed": 1, "per_episode_success": [1] * 10},
    ]
    report = aggregate_runs(runs)
    fac = report["rollout"]["both"]["factorized"]
    assert fac["success_rate"] == 1.0 and fac["mcnemar_vs_baseline"]["p_value"] < 0.01
    assert report["runs_without_results"] == []
