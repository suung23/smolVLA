"""Turn a finished sweep into the result tables of EXPERIMENTS.md.

Offline (E2, E5, E7): per (condition, method) the test action MAE over seeds x
test episodes, with a 95 % CI from a *crossed* bootstrap (seeds and episodes
resampled independently: both are sampling units), and the paired difference
to a baseline method on the same seeds and episodes. A method is called better
only when that paired CI excludes 0 (the rule in EXPERIMENTS.md section 2).

Closed loop (E2-sim, E3): success rate pooled over seeds with a Wilson CI, and
an exact McNemar test against the baseline on episodes paired by (seed, rollout
seed), which share their initial state.

With three training seeds the seed level of the bootstrap is coarse; the
report states the number of seeds next to every CI.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..io_utils import read_json


def collect_runs(sweep_dir: str | Path, *, split: str = "test") -> list[dict[str, Any]]:
    """One record per run directory that has a ``run.json``."""
    out = []
    for run_json in sorted(Path(sweep_dir).glob("*/run.json")):
        info = read_json(run_json, {}) or {}
        run_dir = run_json.parent
        ev = read_json(run_dir / f"eval_{split}.json", None)
        ro = read_json(run_dir / "rollout.json", None)
        out.append(
            {
                "run": run_dir.name,
                "condition": info.get("condition"),
                "method": info.get("method"),
                "seed": info.get("seed"),
                "status": info.get("status"),
                "per_episode_mae": (ev or {}).get("per_episode_mae"),
                "action_mae": (ev or {}).get("action_mae"),
                "per_episode_success": (ro or {}).get("per_episode_success"),
            }
        )
    return out


def _matrix(by_seed: Mapping[int, Mapping[str, float]], episodes: Sequence[str]) -> np.ndarray:
    seeds = sorted(by_seed)
    return np.array([[float(by_seed[s][e]) for e in episodes] for s in seeds], dtype=np.float64)


def crossed_bootstrap_ci(
    m: np.ndarray, *, n_boot: int = 4000, seed: int = 0
) -> list[float] | None:
    """95 % CI of ``m.mean()`` resampling rows (seeds) and columns (episodes)."""
    m = np.asarray(m, dtype=np.float64)
    if m.ndim != 2 or m.shape[1] < 2:
        return None
    rng = np.random.default_rng(seed)
    n_s, n_e = m.shape
    means = np.empty(n_boot)
    for b in range(n_boot):
        rows = rng.integers(0, n_s, n_s)
        cols = rng.integers(0, n_e, n_e)
        means[b] = m[np.ix_(rows, cols)].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def mcnemar_exact(a: Sequence[int], b: Sequence[int]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary outcomes."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"paired outcomes differ in length: {a.shape} vs {b.shape}")
    only_a = int((a & ~b).sum())
    only_b = int((~a & b).sum())
    n = only_a + only_b
    if n == 0:
        p = 1.0
    else:
        k = min(only_a, only_b)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0**n)
    return {"n_pairs": int(a.size), "only_a_succeeded": only_a, "only_b_succeeded": only_b, "p_value": round(p, 6)}


def _wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 6), round(c + h, 6)]


def aggregate_runs(
    runs: Sequence[Mapping[str, Any]], *, baseline: str = "uniform", oracle: str = "oracle", n_boot: int = 4000
) -> dict[str, Any]:
    """Offline and rollout tables, per condition and method."""
    offline: dict[str, dict[str, dict[int, Mapping[str, float]]]] = {}
    rollout: dict[str, dict[str, dict[int, list[int]]]] = {}
    incomplete = []
    for r in runs:
        cond, meth, seed = r.get("condition"), r.get("method"), r.get("seed")
        if cond is None or meth is None or seed is None:
            continue
        if r.get("per_episode_mae"):
            offline.setdefault(cond, {}).setdefault(meth, {})[int(seed)] = r["per_episode_mae"]
        if r.get("per_episode_success") is not None:
            rollout.setdefault(cond, {}).setdefault(meth, {})[int(seed)] = list(r["per_episode_success"])
        if not r.get("per_episode_mae") and r.get("per_episode_success") is None:
            incomplete.append({"run": r.get("run"), "status": r.get("status")})

    table: dict[str, Any] = {}
    for cond, methods in offline.items():
        table[cond] = {}
        for meth, by_seed in methods.items():
            episodes = sorted(set.intersection(*(set(v) for v in by_seed.values())), key=int)
            m = _matrix(by_seed, episodes)
            table[cond][meth] = {
                "mean_mae": round(float(m.mean()), 6),
                "ci95": crossed_bootstrap_ci(m, n_boot=n_boot),
                "n_seeds": m.shape[0],
                "n_episodes": m.shape[1],
                "per_seed_mae": {str(s): round(float(v), 6) for s, v in zip(sorted(by_seed), m.mean(axis=1))},
            }
        base = methods.get(baseline)
        orc = methods.get(oracle)
        for meth, by_seed in methods.items():
            if base is None or meth == baseline:
                continue
            seeds = sorted(set(by_seed) & set(base))
            if not seeds:
                continue
            episodes = sorted(
                set.intersection(*(set(by_seed[s]) & set(base[s]) for s in seeds)), key=int
            )
            d = _matrix({s: by_seed[s] for s in seeds}, episodes) - _matrix({s: base[s] for s in seeds}, episodes)
            ci = crossed_bootstrap_ci(d, n_boot=n_boot)
            entry = {
                "baseline": baseline,
                "mean_difference": round(float(d.mean()), 6),
                "ci95": ci,
                "better_than_baseline": bool(ci is not None and ci[1] < 0),
                "worse_than_baseline": bool(ci is not None and ci[0] > 0),
                "paired_seeds": seeds,
                "n_episodes": len(episodes),
            }
            if orc is not None and meth != oracle:
                gap = table[cond][baseline]["mean_mae"] - table[cond][oracle]["mean_mae"]
                if abs(gap) > 1e-12:
                    entry["oracle_gap_closed"] = round(-float(d.mean()) / gap, 4)
            table[cond][meth]["vs_baseline"] = entry

    closed: dict[str, Any] = {}
    for cond, methods in rollout.items():
        closed[cond] = {}
        base = methods.get(baseline)
        for meth, by_seed in methods.items():
            flat = [x for s in sorted(by_seed) for x in by_seed[s]]
            k, n = int(sum(flat)), len(flat)
            entry: dict[str, Any] = {
                "success_rate": round(k / n, 6) if n else None,
                "ci95_wilson": _wilson(k, n),
                "n_seeds": len(by_seed),
                "episodes": n,
            }
            if base is not None and meth != baseline:
                seeds = sorted(set(by_seed) & set(base))
                a = [x for s in seeds for x in by_seed[s][: len(base[s])]]
                b = [x for s in seeds for x in base[s][: len(by_seed[s])]]
                if a:
                    entry["mcnemar_vs_baseline"] = mcnemar_exact(a, b) | {"baseline": baseline}
            closed[cond][meth] = entry

    return {
        "kind": "sweep_aggregate",
        "metric": "test action MAE (lower is better)",
        "rule": "a method beats the baseline only if the paired crossed-bootstrap CI of (method - baseline) lies below 0",
        "offline": table,
        "rollout": closed,
        "runs_without_results": incomplete,
    }


def markdown_tables(report: Mapping[str, Any], *, conditions: Sequence[str] | None = None) -> str:
    """The E2-style tables: MAE with CI, and the paired difference to the baseline."""
    off = report.get("offline", {})
    conds = list(conditions or off.keys())
    methods: list[str] = []
    for c in conds:
        for m in off.get(c, {}):
            if m not in methods:
                methods.append(m)
    lines = ["| method \\ condition | " + " | ".join(conds) + " |", "|---" * (len(conds) + 1) + "|"]
    for m in methods:
        cells = []
        for c in conds:
            e = off.get(c, {}).get(m)
            if not e:
                cells.append("")
                continue
            ci = e["ci95"]
            cells.append(f"{e['mean_mae']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] (s={e['n_seeds']})" if ci else f"{e['mean_mae']:.4f} (s={e['n_seeds']})")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += ["", "Paired difference to the baseline (negative = lower error; * = CI excludes 0):", ""]
    lines += ["| method \\ condition | " + " | ".join(conds) + " |", "|---" * (len(conds) + 1) + "|"]
    for m in methods:
        cells = []
        for c in conds:
            v = (off.get(c, {}).get(m) or {}).get("vs_baseline")
            if not v or not v.get("ci95"):
                cells.append("")
                continue
            star = "*" if v["better_than_baseline"] or v["worse_than_baseline"] else ""
            gap = f", oracle gap closed {v['oracle_gap_closed']:.0%}" if "oracle_gap_closed" in v else ""
            cells.append(f"{v['mean_difference']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]{star}{gap}")
        if any(cells):
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
    ro = report.get("rollout", {})
    if ro:
        lines += ["", "Closed loop (success rate, Wilson 95 % CI; McNemar p vs baseline):", ""]
        for c, methods_ro in ro.items():
            for m, e in methods_ro.items():
                p = (e.get("mcnemar_vs_baseline") or {}).get("p_value")
                ci = e.get("ci95_wilson") or [float("nan"), float("nan")]
                lines.append(f"- {c} / {m}: {e['success_rate']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}], n={e['episodes']}" + (f", p={p}" if p is not None else ""))
    return "\n".join(lines) + "\n"
