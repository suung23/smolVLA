"""``svdt`` command line: one independently runnable command per stage.

    svdt env                      capability report for this machine
    svdt download                 fetch a dataset (dry-run by default)
    svdt inspect                  write outputs/dataset_manifest.json
    svdt split                    episode-level train/val/test split
    svdt corrupt                  generate corruption variants + manifest
    svdt score                    compute v_t / c_t and write a score sidecar
    svdt weights                  derive w_t and report the weight distribution
    svdt train                    ACT / SmolVLA training (or the reference trainer)
    svdt eval                     offline metrics, score AUROC, rollout support
    svdt team-manifest            corruption ground truth for the team's v1 Hub repos
    svdt export-variants          write a corruption mixture as a LeRobot dataset
    svdt rollout                  closed-loop success rate of a checkpoint (gym-aloha)
    svdt policy-eval              offline action-chunk error of a checkpoint on val/test
    svdt compare                  paired per-episode comparison of two policy-eval reports
    svdt paired-eval              score change vs the clean copy of the same frame (v1 repos)
    svdt detector-check           run the prompted detector on a few frames per camera, save overlays
    svdt sweep PLAN               train + evaluate every (condition x method x seed) of a plan
    svdt aggregate PLAN           result tables of a sweep (mean, CI, paired difference to baseline)
    svdt viz                      mask overlays and score timelines
    svdt check-leakage            prove no episode leaks across splits

Every command is idempotent: artifacts carry the fingerprint of the inputs that
produced them, so re-running is a no-op unless something actually changed, and
changed inputs rewrite rather than append. ``--force`` recomputes regardless.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import __version__
from .config import Config, dump_config, load_config
from .env_info import collect, summarize
from .io_utils import ensure_dir, fingerprint, read_json, write_json

# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-c",
        "--config",
        action="append",
        default=[],
        metavar="PATH",
        help="YAML config file; repeatable, merged left to right",
    )
    parser.add_argument(
        "-o",
        "--set",
        action="append",
        default=[],
        dest="overrides",
        metavar="KEY=VALUE",
        help="dotted override, e.g. -o weighting.alpha=0.7",
    )


def _load(args: argparse.Namespace) -> Config:
    return load_config(args.config, args.overrides)


def _dataset_path(path: str, dataset_name: str) -> Path:
    return Path(path.format(dataset=dataset_name))


def _emit(payload: Any, *, pretty: bool = True) -> None:
    print(json.dumps(payload, indent=2 if pretty else None, ensure_ascii=False, default=str))


def _episodes_arg(value: str | None) -> list[int] | None:
    """``0-5,9`` -> [0,1,2,3,4,5,9]; ``None`` means "whatever the config says"."""
    if not value:
        return None
    out: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part[1:]:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def _make_source(
    cfg: Config,
    *,
    backend: str,
    episodes: Sequence[int] | None,
    max_frames: int | None = None,
    synthetic_episodes: int = 4,
    synthetic_length: int = 24,
):
    from .data.backends import make_frame_source

    return make_frame_source(
        cfg.dataset,
        backend=backend,
        episodes=episodes,
        max_frames_per_episode=max_frames,
        cache_dir=cfg.paths.cache_dir,
        synthetic_kwargs={
            "num_episodes": synthetic_episodes,
            "episode_length": synthetic_length,
        },
    )


def _corruption_manifest_path(cfg: Config) -> Path:
    """Evaluation ground truth: dataset.corruption_manifest, else svdt corrupt's."""
    if cfg.dataset.corruption_manifest:
        return Path(cfg.dataset.corruption_manifest)
    return Path(cfg.paths.manifest_dir) / "corruption_manifest.json"


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #


def cmd_env(args: argparse.Namespace) -> int:
    if args.refresh:
        from .env_info import clear_probe_cache

        clear_probe_cache()
    if args.json:
        _emit(collect(command="env"))
    else:
        print(summarize())
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    from .data.hub import (
        estimate_download_size,
        fetch_repo_metadata,
        human_bytes,
        snapshot,
        token_present,
    )

    cfg = _load(args)
    repo_id = args.repo_id or cfg.dataset.repo_id
    include_videos = not args.no_videos
    include_data = not args.metadata_only

    meta = fetch_repo_metadata(repo_id, revision=cfg.dataset.revision)
    size = estimate_download_size(
        repo_id,
        revision=cfg.dataset.revision,
        include_videos=include_videos,
        include_data=include_data,
    )
    plan = {
        "repo_id": repo_id,
        "requested_revision": cfg.dataset.revision or "main",
        "resolved_sha": meta.sha,
        "license": meta.license,
        "homepage": meta.homepage,
        "paper": meta.paper,
        "destination": args.local_dir or "huggingface cache",
        "mode": (
            "metadata_only"
            if args.metadata_only
            else ("sample" if args.sample else "full")
        ),
        "include_videos": include_videos,
        "selected_size": human_bytes(size["selected_bytes"]),
        "selected_bytes": size["selected_bytes"],
        "bytes_by_class": size["bytes_by_class"],
        "hf_token_present": token_present(),
    }

    if args.dry_run:
        plan["status"] = "dry_run"
        plan["note"] = "nothing downloaded; re-run without --dry-run to fetch"
        _emit(plan)
        return 0

    if (
        not args.yes
        and not args.metadata_only
        and size["selected_bytes"] > args.confirm_above_bytes
    ):
        plan["status"] = "refused"
        plan["reason"] = (
            f"{human_bytes(size['selected_bytes'])} exceeds the "
            f"{human_bytes(args.confirm_above_bytes)} auto-download limit. "
            "Re-run with --yes to confirm, or --metadata-only / --no-videos "
            "to fetch less."
        )
        _emit(plan)
        return 2

    patterns = ["meta/**"]
    if include_data:
        patterns.append("data/**")
    if include_videos and not args.metadata_only:
        patterns.append("videos/**")

    path = snapshot(
        repo_id,
        revision=cfg.dataset.revision,
        local_dir=args.local_dir,
        cache_dir=cfg.paths.cache_dir if args.local_dir is None else None,
        allow_patterns=patterns,
    )
    plan["status"] = "downloaded"
    plan["path"] = path
    plan["patterns"] = patterns
    out = Path(cfg.paths.manifest_dir) / f"download__{repo_id.replace('/', '__')}.json"
    write_json(out, {"kind": "download", "fingerprint": fingerprint(plan), **plan})
    plan["manifest"] = str(out)
    _emit(plan)
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    from .data.hub import fetch_dataset_info_json, fetch_repo_metadata, fetch_tasks_best_effort
    from .data.schema import schema_from_info, state_action_index_map
    from .eval.rollout import check_rollout_support

    cfg = _load(args)
    repo_id = args.repo_id or cfg.dataset.repo_id
    dataset_cfg = cfg.dataset
    if args.repo_id:
        dataset_cfg.repo_id = repo_id

    meta = fetch_repo_metadata(repo_id, revision=dataset_cfg.revision)
    info = fetch_dataset_info_json(
        repo_id, revision=dataset_cfg.revision, cache_dir=cfg.paths.cache_dir
    )
    tasks, tasks_source = fetch_tasks_best_effort(
        repo_id, revision=dataset_cfg.revision, cache_dir=cfg.paths.cache_dir
    )
    schema = schema_from_info(
        info, dataset_cfg, revision=meta.sha, tasks=tasks, source="hub_metadata"
    )
    state_idx, action_idx = state_action_index_map(schema, dataset_cfg)

    record: dict[str, Any] = {
        "kind": "dataset_manifest",
        "fingerprint": fingerprint(
            {"repo_id": repo_id, "sha": meta.sha, "config": dataset_cfg.__dict__}
        ),
        "hub": meta.to_dict(),
        "tasks_source": tasks_source,
        "schema": schema.to_dict(),
        "state_to_action_index_map": {
            "state": state_idx,
            "action": action_idx,
            "source": (
                "config"
                if dataset_cfg.state_to_action_indices is not None
                else "identity_prefix"
            ),
        },
        "rollout": check_rollout_support(
            repo_id, env_id=cfg.eval.rollout_env_id
        ).to_dict(),
        "environment": collect(command="inspect", config={"dataset": dataset_cfg.__dict__}),
    }

    if args.with_episodes:
        # Episode lengths need the real files; only done on request because it
        # may trigger a download.
        source = _make_source(cfg, backend=args.backend, episodes=None)
        try:
            record["schema"]["episode_lengths"] = {
                str(e): source.episode_length(e) for e in source.episode_indices()
            }
            record["schema"]["source"] = source.schema.source
            if hasattr(source, "verify_alignment"):
                record["alignment_check"] = source.verify_alignment()
        finally:
            source.close()

    path = Path(args.out or Path(cfg.paths.manifest_dir) / "dataset_manifest.json")
    write_json(path, record)
    summary = {
        "manifest": str(path),
        "repo_id": repo_id,
        "resolved_sha": meta.sha,
        "codebase_version": schema.codebase_version,
        "fps": schema.fps,
        "total_episodes": schema.total_episodes,
        "total_frames": schema.total_frames,
        "cameras": schema.camera_keys,
        "state_dim": schema.state_dim,
        "action_dim": schema.action_dim,
        "tasks": schema.tasks,
        "license": meta.license,
        "rollout_status": record["rollout"]["rollout_success_rate_status"],
        "warnings": schema.warnings,
    }
    if "alignment_check" in record:
        summary["alignment_check"] = record["alignment_check"]
    _emit(summary)
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    from .data.splits import check_no_parent_overlap, make_split, save_split

    cfg = _load(args)
    episodes = _episodes_arg(args.episodes)
    if episodes is None:
        source = _make_source(cfg, backend=args.backend, episodes=None)
        try:
            episodes = source.episode_indices()
            dataset_id = source.dataset_id
        finally:
            source.close()
    else:
        from .ids import sanitize_dataset_id

        dataset_id = sanitize_dataset_id(cfg.dataset.name or cfg.dataset.repo_id)

    split = make_split(episodes, cfg.split, dataset_id=dataset_id)
    report = check_no_parent_overlap(split).raise_if_bad()
    path = save_split(
        split,
        cfg.paths.manifest_dir,
        extra={
            "n_candidate_episodes": len(episodes),
            "environment": collect(command="split", seed=cfg.split.seed),
        },
    )
    _emit(
        {
            "split_file": str(path),
            "dataset_id": dataset_id,
            "counts": split.counts(),
            "seed": split.seed,
            "fractions": split.fractions,
            "protected_test_episodes": split.protected_test[:20],
            "checks": report.checks,
            "note": (
                "corruption variants inherit these assignments, so an original "
                "and its copy can never land in different splits"
            ),
        }
    )
    return 0


def cmd_corrupt(args: argparse.Namespace) -> int:
    from .data.corrupt import build_variants
    from .data.splits import check_variant_split_consistency, load_split

    cfg = _load(args)
    if not cfg.corruptions:
        _emit(
            {
                "status": "nothing_to_do",
                "reason": "no corruption specs in the config; see configs/corruptions/",
            }
        )
        return 0

    split = load_split(cfg.paths.manifest_dir, cfg.dataset.name)
    eligible: list[int] = []
    for name in cfg.split.corrupt_splits:
        eligible.extend(split.episodes(name))
    eligible = sorted(set(eligible))

    source = _make_source(cfg, backend=args.backend, episodes=eligible)
    try:
        variants = build_variants(source, cfg.corruptions, episodes=eligible)
        records = [variant.record() for variant in variants]
        mapping = {r.dataset_id: r.episode_parents for r in records}
        variant_splits = {
            r.dataset_id: {ep: split.split_of(parent) for ep, parent in r.episode_parents.items()}
            for r in records
        }
        leakage = check_variant_split_consistency(
            split, mapping, variant_splits=variant_splits
        ).raise_if_bad()
    finally:
        source.close()

    payload = {
        "kind": "corruption_manifest",
        "fingerprint": fingerprint(
            {
                "dataset": cfg.dataset.repo_id,
                "specs": [c.__dict__ for c in cfg.corruptions],
                "split_seed": cfg.split.seed,
            }
        ),
        "parent_dataset_id": split.dataset_id,
        "eligible_splits": cfg.split.corrupt_splits,
        "n_eligible_episodes": len(eligible),
        "label_policy": (
            "affected_transitions is evaluation ground truth only and is never "
            "passed to any scorer"
        ),
        "leakage_check": leakage.checks,
        "variants": [r.to_dict() for r in records],
        "environment": collect(command="corrupt", config={"corruptions": [c.__dict__ for c in cfg.corruptions]}),
    }
    path = Path(cfg.paths.manifest_dir) / "corruption_manifest.json"
    write_json(path, payload)
    _emit(
        {
            "manifest": str(path),
            "variants": [
                {
                    "dataset_id": r.dataset_id,
                    "spec": r.spec_name,
                    "episodes": len(r.episode_parents),
                    "affected_transitions": len(r.affected_transitions),
                    "splits": leakage.checks["variants"][r.dataset_id]["splits"],
                }
                for r in records
            ],
            "leakage_violations": leakage.violations,
        }
    )
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    from .data.corrupt import build_variants
    from .data.splits import load_split
    from .scoring.reliability import ReliabilityScorer, offset_report
    from .scoring.sidecar import build_sidecar, save_sidecar, sidecar_is_current
    from .scoring.visibility import VisibilityScorer, compensation_report
    from .vlm import annotation_summary, make_vlm_adapter, phases_from_annotation

    cfg = _load(args)
    episodes = _episodes_arg(args.episodes)
    if episodes is None and not args.all_episodes:
        try:
            split = load_split(cfg.paths.manifest_dir, cfg.dataset.name)
            episodes = sorted(split.episodes("train") + split.episodes("val"))
        except FileNotFoundError:
            episodes = None

    source = _make_source(
        cfg,
        backend=args.backend,
        episodes=episodes,
        max_frames=args.max_frames_per_episode,
        synthetic_episodes=args.synthetic_episodes,
        synthetic_length=args.synthetic_length,
    )
    sources = [source]
    try:
        if args.with_corruptions and cfg.corruptions:
            # Reuse the episodes `svdt corrupt` recorded so the scored variants
            # are the same ones the corruption manifest labelled.
            manifest = read_json(
                Path(cfg.paths.manifest_dir) / "corruption_manifest.json"
            )
            if not isinstance(manifest, dict):
                manifest = None
            sources.extend(
                build_variants(
                    source,
                    cfg.corruptions,
                    episodes=source.episode_indices(),
                    manifest=manifest,
                )
            )

        fp = fingerprint(
            {
                "dataset": cfg.dataset.__dict__,
                "visibility": cfg.visibility.__dict__ | {
                    "segmentation": cfg.visibility.segmentation.__dict__,
                    "image_quality": cfg.visibility.image_quality.__dict__,
                },
                "reliability": cfg.reliability.__dict__,
                "vlm": cfg.vlm.__dict__,
                "episodes": [s.episode_indices() for s in sources],
                "stride": args.stride,
                "max_frames": args.max_frames_per_episode,
                "variants": [c.__dict__ for c in (cfg.corruptions if args.with_corruptions else [])],
            }
        )
        target_id = args.sidecar_id or cfg.dataset.name
        if not args.force and sidecar_is_current(cfg.paths.sidecar_root, target_id, fp):
            _emit(
                {
                    "status": "up_to_date",
                    "sidecar": str(
                        Path(cfg.paths.sidecar_root) / f"scores__{target_id}.json"
                    ),
                    "note": "inputs unchanged; pass --force to recompute",
                }
            )
            return 0

        adapter = make_vlm_adapter(cfg.vlm)
        vis_results = []
        rel_results = []
        annotations: dict[int, Any] = {}

        vis_scorer = VisibilityScorer(cfg.visibility, source.schema)
        all_raws = []
        all_episodes = []
        for src in sources:
            eps = src.episode_indices()
            if not eps:
                continue
            if not args.skip_visibility:
                all_raws.extend(
                    vis_scorer.collect(
                        src,
                        eps,
                        batch_size=args.batch_size,
                        stride=args.stride,
                        max_frames_per_episode=args.max_frames_per_episode,
                    )
                )
            for ep in eps:
                low = src.read_lowdim(ep)
                all_episodes.append(low)
                if cfg.vlm.enabled:
                    annotations[ep] = adapter.annotate_episode(
                        src.dataset_id, ep, num_frames=low.num_frames, task=low.task
                    )

        if all_raws:
            vis_results = vis_scorer.score(all_raws)
        rel_scorer = ReliabilityScorer(cfg.reliability, source.schema, cfg.dataset)
        phases = {}
        for low in all_episodes:
            annotation = annotations.get(low.episode_index)
            if annotation is not None:
                phase, _ = phases_from_annotation(annotation, low.num_frames)
                phases[low.episode_index] = phase
        rel_results = rel_scorer.score(all_episodes, task_phase=phases or None)

        sidecar = build_sidecar(
            target_id,
            visibility=vis_results or None,
            reliability=rel_results,
            meta={
                "fingerprint": fp,
                "dataset": cfg.dataset.__dict__,
                "scored_dataset_ids": [s.dataset_id for s in sources],
                "stride": args.stride,
                "max_frames_per_episode": args.max_frames_per_episode,
                "backend": type(source).__name__,
                "schema_source": source.schema.source,
                "vlm": adapter.describe() | annotation_summary(annotations),
                "environment": collect(command="score", config=cfg.to_dict()),
            },
        )
        npz_path, json_path = save_sidecar(
            sidecar, cfg.paths.sidecar_root, input_fingerprint=fp
        )
        summary: dict[str, Any] = {
            "sidecar_arrays": str(npz_path),
            "sidecar_meta": str(json_path),
            **sidecar.summary(),
        }
        if vis_results:
            summary["compensation_report"] = compensation_report(vis_results)
        summary["offset_report"] = offset_report(rel_results)
        summary["reliability_warnings"] = rel_results.meta.get("warnings", [])
        _emit(summary)
        return 0
    finally:
        source.close()


def cmd_visual_trust(args: argparse.Namespace) -> int:
    """Time-aligned clarity and pot visibility -> a new sidecar (see scoring.visual_trust)."""
    from .scoring.sidecar import ScoreSidecar, load_sidecar, save_sidecar
    from .scoring.visual_trust import apply_visual_trust

    cfg = _load(args)
    dataset_id = cfg.dataset.name
    sidecar = load_sidecar(cfg.paths.sidecar_root, args.sidecar_id or dataset_id)
    visibility = None
    if args.visibility_id:
        # The SAM run may be sharded over GPUs by episode: stack the shards.
        shards = [load_sidecar(cfg.paths.sidecar_root, i) for i in args.visibility_id]
        cols = sorted({k for s in shards for k in s.raw if k.startswith("seg_visible__")})
        visibility = ScoreSidecar(
            dataset_id="+".join(args.visibility_id),
            keys=np.concatenate([s.keys for s in shards]),
            episode_index=np.concatenate([s.episode_index for s in shards]),
            frame_index=np.concatenate([s.frame_index for s in shards]),
            raw={
                k: np.concatenate(
                    [np.asarray(s.raw.get(k, np.full(len(s), np.nan)), dtype=np.float32) for s in shards]
                )
                for k in cols
            },
            meta={"fingerprint": fingerprint([s.meta.get("fingerprint") for s in shards])},
        )
    vis_cfg = cfg.visibility
    lambdas = {
        "q_object": vis_cfg.lambda_object,
        "q_gripper": vis_cfg.lambda_gripper,
        "q_segmentation": vis_cfg.lambda_segmentation,
        "q_image_quality": vis_cfg.lambda_image_quality,
    }
    out = apply_visual_trust(
        sidecar,
        [c.key for c in cfg.dataset.cameras],
        lambdas=lambdas,
        visibility=visibility,
        perception_camera=args.perception_camera,
        bin_frames=args.bin_frames,
        dataset_id=dataset_id,
    )
    out.meta["visual_trust"]["source_sidecar"] = {
        "root": str(cfg.paths.sidecar_root),
        "id": args.sidecar_id or dataset_id,
        "visibility_id": args.visibility_id,
        "fingerprint": sidecar.meta.get("fingerprint"),
    }
    fp = fingerprint(
        {
            "source": sidecar.meta.get("fingerprint"),
            "visibility": visibility.meta.get("fingerprint") if visibility is not None else None,
            "bin_frames": args.bin_frames,
            "perception_camera": args.perception_camera,
            "lambdas": lambdas,
        }
    )
    out.meta["fingerprint"] = fp
    npz, js = save_sidecar(out, args.out_root, input_fingerprint=fp)
    _emit(
        {
            "kind": "visual_trust",
            "sidecar": str(npz),
            "meta": out.meta["visual_trust"],
            "distributions": {
                n: out.distribution(n) for n in ("v", "q_perception") if out.distribution(n)
            },
        }
    )
    return 0


def cmd_weights(args: argparse.Namespace) -> int:
    from .scoring.sidecar import load_sidecar
    from .weighting.weights import compute_weights, v_model_score_terms, weight_report

    cfg = _load(args)
    sidecar = load_sidecar(cfg.paths.sidecar_root, args.sidecar_id or cfg.dataset.name)
    result = compute_weights(
        cfg.weighting,
        keys=sidecar.keys,
        v=sidecar.v,
        c=sidecar.c,
        q_perception=sidecar.q_perception,
        v_model_score_terms=v_model_score_terms(sidecar.meta),
    )
    report = weight_report(result)
    payload = {
        "kind": "weight_report",
        "fingerprint": fingerprint(
            {"weighting": cfg.weighting.__dict__, "sidecar": sidecar.meta.get("fingerprint")}
        ),
        "sidecar_dataset_id": sidecar.dataset_id,
        "report": report,
        "distributions": {
            name: sidecar.distribution(name)
            for name in ("v", "c", "q_perception")
            if sidecar.distribution(name)
        },
        "environment": collect(command="weights", config={"weighting": cfg.weighting.__dict__}),
    }
    path = (
        Path(cfg.paths.manifest_dir)
        / f"weights__{sidecar.dataset_id}__{cfg.weighting.method}.json"
    )
    write_json(path, payload)
    _emit({"report_file": str(path), **report})
    return 0


def cmd_confidence_score(args: argparse.Namespace) -> int:
    """Label-free q_perception: normalise raw scores, aggregate, attach."""
    from .data.splits import load_split
    from .eval.confidence import confidence_report
    from .scoring.confidence import (
        aggregate_by_transition,
        align_unsampled,
        apply_normalizers,
        fit_normalizers,
        load_predictions_csv,
        observations_from_score_sidecar,
        sampled_keys,
        write_observations,
    )
    from .scoring.sidecar import attach_perception_scores, load_sidecar, save_sidecar

    cfg = _load(args)
    conf = cfg.confidence
    base = load_sidecar(cfg.paths.sidecar_root, args.sidecar_id or cfg.dataset.name)
    if cfg.dataset.split_source == "repo":
        # v1 Hub repos: the repo is the training split. The reference scale
        # comes from its *uncorrupted* episodes only (source_episode_map.json),
        # so a corrupted copy never sets the scale.
        split = None
        map_path = Path(cfg.dataset.root or "") / "source_episode_map.json"
        if not map_path.exists():
            raise FileNotFoundError(
                f"{map_path} not found: split_source=repo needs the repo's episode map "
                "to pick clean reference episodes"
            )
        episode_map = json.loads(map_path.read_text(encoding="utf-8"))
        repo_reference = sorted(
            int(k) for k, v in episode_map.items()
            if v.get("visual") is None and v.get("action") is None
        )
        repo_split_map = {int(k): "train" for k in episode_map}
    else:
        split = load_split(cfg.paths.manifest_dir, cfg.dataset.name)
    stride = int(base.meta.get("stride", 1) or 1)
    prediction_path = Path(args.predictions) if args.predictions else _dataset_path(
        conf.predictions_path, cfg.dataset.name
    )
    if args.predictions or prediction_path.exists():
        observations = load_predictions_csv(prediction_path)
        source = str(prediction_path)
    else:
        seg_meta = base.meta.get("v_meta", {}).get("segmentation", {})
        observations = observations_from_score_sidecar(
            base,
            cameras=[camera.key for camera in cfg.dataset.cameras],
            entities=conf.entities,
            model_id=args.model_id or (
                conf.model_id if conf.model_id != "unknown"
                else str(seg_meta.get("segmenter", seg_meta.get("backend", "unknown")))
            ),
            model_version=args.model_version or conf.model_version,
            fps=cfg.dataset.fps,
            stride=stride,
        )
        source = "score_sidecar"

    # The reference scale comes from train + validation episodes of the clean
    # recording only; test episodes never shape the transform.
    if split is None:
        reference_episodes = repo_reference
    else:
        reference_episodes = sorted(set(split.episodes("train")) | set(split.episodes("val")))
    if not reference_episodes:
        raise ValueError("label-free normalisation needs train/validation episodes")
    normalizers = fit_normalizers(
        observations,
        reference_episodes=reference_episodes,
        method=conf.normalization,
        percentile=conf.reference_percentile,
        min_reference_samples=conf.min_reference_samples,
    )
    split_map = (
        repo_split_map if split is None
        else {int(ep): name for ep, name in split.assignment.items()}
    )
    observations = apply_normalizers(
        observations, normalizers, episode_splits=split_map, miss_policy=conf.miss_policy
    )
    observation_path = Path(args.out) if args.out else _dataset_path(
        conf.observations_path, cfg.dataset.name
    )
    write_observations(observation_path, observations)

    entity_weights = {e.entity_id: e.importance for e in conf.entities}
    critical = [e.entity_id for e in conf.entities if e.critical]
    measured = aggregate_by_transition(
        observations,
        entity_weights=entity_weights or None,
        critical_entities=critical,
        camera_aggregation=conf.camera_aggregation,
        expected_entities=entity_weights,
    )
    max_frames = (
        conf.alignment_max_frames if conf.alignment_max_frames is not None else max(stride - 1, 0)
    )
    scores, aligned_from = align_unsampled(
        [str(k) for k in base.keys],
        measured,
        sampled=sampled_keys(observations),
        max_frames=max_frames,
    )
    metadata = {
        "labels_used": False,
        "source": source,
        "normalization": conf.normalization,
        "reference_percentile": conf.reference_percentile,
        "reference_split": ["train", "val"],
        "reference_condition": "clean",
        "normalizers": [n.to_dict() for n in normalizers.values()],
        "miss_policy": conf.miss_policy,
        "camera_aggregation": conf.camera_aggregation,
        "stride": stride,
        "alignment_max_frames": max_frames,
        "n_aligned": len(aligned_from),
        "n_observations": len(observations),
        "outcomes": {
            name: sum(r.outcome == name for r in observations)
            for name in ("scored", "failure", "unavailable")
        },
        "observation_path": str(observation_path),
        "entity_specs": [e.__dict__ for e in conf.entities],
    }
    metadata["confidence_fingerprint"] = fingerprint(
        {"base": base.meta.get("fingerprint"), "confidence": metadata}
    )
    attach_perception_scores(base, scores, metadata=metadata, aligned_from=aligned_from)
    save_sidecar(
        base,
        cfg.paths.sidecar_root,
        input_fingerprint=str(base.meta.get("fingerprint", "")) or None,
    )

    report = confidence_report(observations, scores)
    report["normalizers_fitted"] = len(normalizers)
    report_path = Path(cfg.eval.output_dir) / f"confidence__{cfg.dataset.name}.json"
    write_json(report_path, report)
    _emit({
        "status": "ok" if normalizers else "no_normalizer_fitted",
        "labels_used": False,
        "normalizers_fitted": len(normalizers),
        "confidence_observations": str(observation_path),
        "report": str(report_path),
        "q_perception_available": int(np.isfinite(base.q_perception).sum()),
        "q_perception_aligned": len(aligned_from),
        "outcomes": metadata["outcomes"],
    })
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .data.splits import load_split, training_episodes, tuning_episodes
    from .scoring.sidecar import load_sidecar
    from .train.reference import run_reference_training
    from .train.smolvla import TrainingUnavailable, run_lerobot_training

    cfg = _load(args)
    if args.steps is not None:
        cfg.train.steps = args.steps
    if args.method:
        cfg.weighting.method = args.method
        cfg.weighting.validate()

    if cfg.dataset.split_source == "repo":
        # The repo is the training split; [] = every episode (validation and
        # test are separate repos, cfg.dataset.eval_repos).
        train_eps, val_eps = _episodes_arg(args.episodes) or [], []
    else:
        try:
            split = load_split(cfg.paths.manifest_dir, cfg.dataset.name)
            train_eps = training_episodes(split)
            val_eps = tuning_episodes(split)
        except FileNotFoundError:
            train_eps, val_eps = _episodes_arg(args.episodes) or [0], []

    backend = args.train_backend or cfg.train.backend
    if backend == "reference":
        source = _make_source(
            cfg,
            backend=args.backend,
            episodes=train_eps,
            synthetic_episodes=args.synthetic_episodes,
            synthetic_length=args.synthetic_length,
        )
        try:
            sidecar = None
            if cfg.weighting.method != "uniform":
                sidecar = load_sidecar(
                    cfg.paths.sidecar_root, args.sidecar_id or cfg.dataset.name
                )
            result = run_reference_training(
                cfg,
                source,
                source.episode_indices(),
                sidecar=sidecar,
                chunk_size=args.chunk_size,
                steps=cfg.train.steps,
            )
        finally:
            source.close()
        _emit(
            {
                k: v
                for k, v in result.items()
                if k not in {"history", "environment", "weighting_stats"}
            }
            | {"final_history": result["history"][-1] if result["history"] else None}
        )
        return 0

    try:
        result = run_lerobot_training(
            cfg,
            train_episodes=train_eps,
            val_episodes=val_eps,
            sidecar_root=cfg.paths.sidecar_root,
            sidecar_dataset_id=args.sidecar_id,
            dry_run=args.dry_run,
        )
    except TrainingUnavailable as exc:
        _emit({"status": "unavailable", "reason": str(exc)})
        return 3
    _emit({k: v for k, v in result.items() if k != "history"})
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .eval.rollout import summarize_support
    from .eval.confidence import confidence_report
    from .eval.score_eval import (
        component_contribution,
        evaluate_scores,
        hard_filter_tradeoff,
    )
    from .scoring.sidecar import load_sidecar

    cfg = _load(args)
    sidecar = load_sidecar(cfg.paths.sidecar_root, args.sidecar_id or cfg.dataset.name)

    labels: dict[str, bool] = {}
    per_condition: dict[str, list[str]] = {}
    manifest = read_json(_corruption_manifest_path(cfg))
    if isinstance(manifest, dict):
        for variant in manifest.get("variants", []):
            keys = variant.get("affected_transitions", [])
            per_condition[variant["spec_name"]] = keys
            for key in keys:
                labels[key] = True

    payload: dict[str, Any] = {
        "kind": "evaluation",
        "sidecar_dataset_id": sidecar.dataset_id,
        "n_transitions": len(sidecar),
        "rollout_support": summarize_support(
            {cfg.dataset.repo_id: cfg.eval.rollout_env_id}
        ),
        "environment": collect(command="eval", config=cfg.to_dict()),
    }
    if labels:
        payload["score_evaluation"] = evaluate_scores(
            sidecar,
            labels,
            weighting=cfg.weighting,
            per_condition=per_condition or None,
        )
        payload["hard_filter_tradeoff"] = hard_filter_tradeoff(
            sidecar,
            labels,
            alpha=cfg.weighting.effective_alpha(),
            weighting=cfg.weighting,
        )
        payload["visibility_component_contribution"] = component_contribution(
            sidecar, labels, lambdas=cfg.visibility.lambdas(), prefix="q_"
        )
        payload["reliability_component_contribution"] = component_contribution(
            sidecar, labels, lambdas=cfg.reliability.weights(), prefix="c_"
        )
    else:
        payload["score_evaluation"] = {
            "status": "no_corruption_labels",
            "reason": (
                "outputs/corruption_manifest.json not found or empty; run "
                "`svdt corrupt` and `svdt score --with-corruptions` to evaluate "
                "score quality against injected corruption"
            ),
        }

    observations_path = _dataset_path(cfg.confidence.observations_path, cfg.dataset.name)
    if observations_path.exists():
        from .scoring.confidence import read_observations

        q_by_key = (
            {str(k): float(q) for k, q in zip(sidecar.keys, sidecar.q_perception)}
            if sidecar.q_perception is not None
            else {}
        )
        payload["perception_confidence"] = confidence_report(
            read_observations(observations_path), q_by_key
        )

    path = Path(cfg.eval.output_dir) / f"eval__{sidecar.dataset_id}.json"
    write_json(path, payload)
    brief: dict[str, Any] = {"report": str(path), "n_transitions": len(sidecar)}
    scores = payload.get("score_evaluation", {}).get("scores")
    if scores:
        brief["auroc"] = {k: v.get("auroc") for k, v in scores.items()}
        brief["n_corrupted"] = payload["score_evaluation"]["n_corrupted"]
    brief["rollout_support"] = {
        k: v["rollout_success_rate_status"] for k, v in payload["rollout_support"].items()
    }
    _emit(brief)
    return 0


def cmd_team_manifest(args: argparse.Namespace) -> int:
    """Rebuild frame-level corruption labels for a v1 Hub repo."""
    from .data.team_hub import build_team_manifest

    cfg = _load(args)
    if not cfg.dataset.root:
        raise ValueError("dataset.root must point at the downloaded v1 repo")
    clean = args.clean_root or str(Path(cfg.dataset.root).parent / "aloha-cabinet-v1-train_clean")
    manifest = build_team_manifest(
        cfg.dataset.root,
        dataset_id=cfg.dataset.name,
        clean_root=clean if Path(clean).exists() else None,
    )
    out = Path(args.out or cfg.dataset.corruption_manifest or _corruption_manifest_path(cfg))
    write_json(out, manifest)
    _emit(
        {
            "manifest": str(out),
            "dataset_id": cfg.dataset.name,
            "warnings": manifest["warnings"],
            "variants": {
                v["spec_name"]: {
                    "episodes": len(v["episode_parents"]),
                    "affected_transitions": len(v["affected_transitions"]),
                }
                for v in manifest["variants"]
            },
        }
    )
    return 0


def cmd_export_variants(args: argparse.Namespace) -> int:
    """Write a v1-style corruption mixture of a local dataset to disk."""
    from .data.backends import LocalV3FrameSource
    from .data.export import export_mixture, parse_groups

    cfg = _load(args)
    if not cfg.dataset.root:
        raise ValueError("dataset.root must point at the local clean LeRobot v3 dataset")
    groups = parse_groups(args.groups, cfg.corruptions)
    source = LocalV3FrameSource(cfg.dataset, cfg.dataset.root)
    try:
        result = export_mixture(
            source,
            source_root=cfg.dataset.root,
            groups=groups,
            out_root=args.out,
            repo_id=args.repo_id,
            camera_keys=[c.key for c in cfg.dataset.cameras],
            action_key=cfg.dataset.action_key,
            state_key=cfg.dataset.state_key,
            task=cfg.dataset.task_prompt,
            seed=args.seed,
            pool=_episodes_arg(args.episodes),
            overwrite=args.overwrite,
        )
    finally:
        source.close()
    _emit(result)
    return 0


def cmd_rollout(args: argparse.Namespace) -> int:
    """Closed-loop success rate of a trained checkpoint."""
    from .eval.rollout import run_checkpoint_rollout

    cfg = _load(args)
    result = run_checkpoint_rollout(
        args.checkpoint,
        repo_id=args.benchmark or cfg.dataset.repo_id,
        env_type=cfg.eval.rollout_env_type,
        env_kwargs=cfg.eval.rollout_env_kwargs,
        episodes=args.episodes or cfg.eval.rollout_episodes,
        start_seed=cfg.eval.rollout_start_seed if args.start_seed is None else args.start_seed,
        n_envs=args.n_envs,
        device=cfg.policy.device,
        videos_dir=args.videos_dir,
        max_episodes_rendered=args.render,
    )
    result["condition"] = cfg.dataset.name
    result["weighting_method"] = cfg.weighting.method
    result["selective_input_gating"] = cfg.selective_input.gating
    out = Path(args.out or Path(cfg.eval.output_dir) / f"rollout__{Path(args.checkpoint).parent.name}.json")
    write_json(out, result)
    _emit({k: v for k, v in result.items() if k != "per_episode_success"} | {"report": str(out)})
    return 0


def _trained_with(checkpoint: str, cfg: Config) -> dict[str, Any]:
    """How the checkpoint was trained, read from its run's train_plan.json.

    The config given to ``policy-eval`` only says where to evaluate; the run
    being evaluated may have used any weighting method, so labelling the report
    from the eval config would mislabel it.
    """
    plan_path = Path(checkpoint).parent / "train_plan.json"
    trained = (read_json(plan_path, {}) or {}).get("environment", {}).get("config") or {}
    if not trained:
        print(
            f"warning: {plan_path} not found; the report's training labels come from "
            "the eval config and may not describe this checkpoint",
            file=sys.stderr,
        )
        trained = cfg.to_dict()
    weighting = trained.get("weighting") or {}
    return {
        "train_condition": (trained.get("dataset") or {}).get("name"),
        "weighting_method": weighting.get("method"),
        "weighting_shuffle_seed": weighting.get("shuffle_seed"),
        "selective_input_gating": (trained.get("selective_input") or {}).get("gating"),
        "training_labels_from": str(plan_path) if plan_path.exists() else "eval config",
    }


def cmd_policy_eval(args: argparse.Namespace) -> int:
    """Offline action-chunk error of a checkpoint on held-out episodes."""
    from .eval.policy_eval import resolve_eval_dataset, run_policy_eval

    cfg = _load(args)
    target = resolve_eval_dataset(cfg, args.split)
    result = run_policy_eval(
        args.checkpoint,
        repo_id=target["repo_id"],
        root=target["root"],
        episodes=target["episodes"],
        revision=target["revision"],
        batch_size=args.batch_size or cfg.eval.batch_size,
        num_workers=cfg.eval.num_workers,
        stride=args.stride,
        device=cfg.policy.device,
        seed=args.seed,
        gripper_indices=cfg.dataset.gripper_action_indices,
        max_batches=args.max_batches,
    )
    result.update({"split": args.split} | _trained_with(args.checkpoint, cfg))
    out = Path(
        args.out
        or Path(cfg.eval.output_dir) / f"policy_eval__{Path(args.checkpoint).parent.name}__{args.split}.json"
    )
    write_json(out, result)
    brief = {
        k: result.get(k)
        for k in (
            "action_mae", "first_step_mae", "gripper_mae", "arm_mae",
            "episode_mae_mean", "episode_mae_ci95_bootstrap", "n_chunks", "n_episodes",
            "eval_repo", "stochastic_policy", "truncated_at_max_batches",
        )
    }
    _emit(brief | {"report": str(out)})
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Paired per-episode difference between two policy-eval reports (A - B)."""
    from .eval.policy_eval import paired_episode_difference

    a, b = read_json(Path(args.a)), read_json(Path(args.b))
    for name, rep in (("A", a), ("B", b)):
        if not isinstance(rep, dict) or "per_episode_mae" not in rep:
            raise ValueError(f"report {name} is not a policy-eval report")
    if a.get("eval_repo") != b.get("eval_repo") or a.get("stride") != b.get("stride"):
        raise ValueError(
            "the two reports were not evaluated on the same data: "
            f"{a.get('eval_repo')} stride {a.get('stride')} vs {b.get('eval_repo')} stride {b.get('stride')}"
        )
    diff = paired_episode_difference(a["per_episode_mae"], b["per_episode_mae"])
    _emit(
        {
            "a": {"report": args.a, "method": a.get("weighting_method"), "action_mae": a.get("action_mae")},
            "b": {"report": args.b, "method": b.get("weighting_method"), "action_mae": b.get("action_mae")},
            "difference_a_minus_b": diff,
            "reading": "negative mean_difference = A has the lower error; claim it only if excludes_zero",
        }
    )
    return 0


def cmd_paired_eval(args: argparse.Namespace) -> int:
    """Score of a corrupted frame minus the score of its clean twin in train_clean."""
    from .eval.paired import paired_score_report
    from .scoring.sidecar import load_sidecar

    cfg = _load(args)
    if not cfg.dataset.root:
        raise ValueError("dataset.root must point at the downloaded v1 repo")
    variant_root = Path(cfg.dataset.root)
    clean_root = Path(args.clean_root or variant_root.parent / "aloha-cabinet-v1-train_clean")
    maps = {}
    for label, repo in (("variant", variant_root), ("clean", clean_root)):
        path = repo / "source_episode_map.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: paired-eval needs the {label} repo's episode map")
        maps[label] = json.loads(path.read_text(encoding="utf-8"))

    variant_id = args.sidecar_id or cfg.dataset.name
    clean_id = args.clean_sidecar_id
    if clean_id is None:
        for suffix in ("train_visual", "train_action", "train_both"):
            if variant_id.endswith(suffix):
                clean_id = variant_id[: -len(suffix)] + "train_clean"
        if clean_id is None:
            raise ValueError(
                f"cannot derive the clean sidecar id from {variant_id!r}; pass --clean-sidecar-id"
            )
    variant = load_sidecar(cfg.paths.sidecar_root, variant_id)
    clean = load_sidecar(cfg.paths.sidecar_root, clean_id)
    if variant.meta.get("stride") != clean.meta.get("stride"):
        print(
            f"warning: scoring stride differs ({variant.meta.get('stride')} vs "
            f"{clean.meta.get('stride')}); only frames scored in both are compared",
            file=sys.stderr,
        )

    manifest = read_json(_corruption_manifest_path(cfg))
    if not isinstance(manifest, dict) or not manifest.get("variants"):
        raise FileNotFoundError(
            f"{_corruption_manifest_path(cfg)} not found or empty; run `svdt team-manifest` first"
        )
    report = paired_score_report(
        variant,
        clean,
        variant_map=maps["variant"],
        clean_map=maps["clean"],
        manifest=manifest,
        series=args.scores or None,
        seed=args.seed,
    )
    out = Path(args.out or Path(cfg.eval.output_dir) / f"paired_eval__{variant_id}.json")
    write_json(out, report)
    brief = {
        group: {
            name: {k: stats.get(k) for k in ("mean_difference", "ci95_episode_bootstrap", "standardized_effect")}
            for name, stats in entry["scores"].items()
            if name in ("v", "c", "q_perception")
        }
        | {"n_frames_matched": entry["n_frames_matched"]}
        for group, entry in report["groups"].items()
    }
    _emit({"report": str(out), "matching": report["matching"], "control_check": report["control_check"]["passed"], "groups": brief})
    return 0


def cmd_detector_check(args: argparse.Namespace) -> int:
    """Overlays + detection stats from a few frames, before scoring everything."""
    from .eval.detector_check import occlusion_windows, pick_check_episodes, run_detector_check
    from .scoring.segmentation import make_segmentation_backend

    cfg = _load(args)
    seg = cfg.visibility.segmentation
    if seg.backend == "null":
        raise ValueError(
            "visibility.segmentation.backend is 'null': there is no detector to check. "
            "Use a config with backend: prompted (e.g. configs/dataset/cabinet_v1_train_visual.yaml)"
        )
    if args.episodes:
        episodes: dict[str, list[int]] = {}
        for item in args.episodes.split(","):
            kind, _, ep = item.partition("=")
            episodes.setdefault(kind.strip(), []).append(int(ep))
    else:
        map_path = Path(cfg.dataset.root or "") / "source_episode_map.json"
        if not map_path.exists():
            raise FileNotFoundError(f"{map_path} not found; pass --episodes clean=0,object=11,...")
        episodes = pick_check_episodes(json.loads(map_path.read_text(encoding="utf-8")))
    manifest = read_json(_corruption_manifest_path(cfg))
    windows = occlusion_windows(manifest if isinstance(manifest, dict) else None)

    wanted = sorted({e for eps in episodes.values() for e in eps})
    source = _make_source(cfg, backend=args.backend, episodes=wanted)
    try:
        cameras = args.cameras or list(source.schema.camera_keys)
        backend = make_segmentation_backend(seg, dataset_id=source.dataset_id)
        lengths = [source.episode_length(e) for e in source.episode_indices()]
        report = run_detector_check(
            source,
            backend,
            episodes=episodes,
            cameras=cameras,
            out_dir=args.out or Path(cfg.paths.outputs_root) / "detector_check" / cfg.dataset.name,
            n_frames=args.frames,
            windows=windows,
            full_frames_per_camera=int(sum(lengths) / max(1, len(lengths)) * args.episodes_per_condition),
            scoring_stride=args.stride,
            box_threshold=seg.params.get("box_threshold"),
        )
    finally:
        source.close()
    report["segmentation"] = {"backend": seg.backend, "params": dict(seg.params), "prompts": seg.prompts}
    out = Path(report["sheets"][0]).parent / "detector_check.json" if report["sheets"] else Path(args.out or ".") / "detector_check.json"
    write_json(out, report)
    _emit({"report": str(out), "sheets": len(report["sheets"]), "throughput": report["throughput"], "full_scoring_estimate": report["full_scoring_estimate"]})
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    """Run a sweep plan; resumable (finished steps are skipped)."""
    from .sweep import expand_plan, load_plan, run_sweep

    plan = load_plan(args.plan)
    runs = expand_plan(plan, only=args.only)
    pending = [(r.name, r.pending_steps()) for r in runs]
    if args.dry_run:
        config_errors = {}
        for r in runs:
            try:
                load_config(r.configs, r.overrides + [f"train.seed={r.seed}"])
            except Exception as exc:  # report every broken run, not just the first
                config_errors[r.name] = f"{type(exc).__name__}: {exc}"
        _emit(
            {
                "sweep": plan["name"],
                "runs": len(runs),
                "config_errors": config_errors,
                "pending": {name: steps for name, steps in pending if steps},
                "example_train_command": " ".join(runs[0].train_command()) if runs else None,
            }
        )
        return 0
    gpus = [g.strip() for g in args.gpus.split(",")] if args.gpus else [None]
    results = run_sweep(runs, gpus)
    failed = [r for r in results if r["status"].startswith("failed")]
    _emit({"sweep": plan["name"], "runs": len(results), "failed": failed})
    return 1 if failed else 0


def cmd_aggregate(args: argparse.Namespace) -> int:
    """Tables of a sweep: per (condition, method) MAE with CI and paired differences."""
    from .eval.aggregate import aggregate_runs, collect_runs, markdown_tables
    from .sweep import load_plan

    target = Path(args.plan)
    if target.is_file():
        plan = load_plan(target)
        sweep_dir = Path(plan["output_root"]) / str(plan["name"])
        conditions = list(plan["conditions"])
    else:
        sweep_dir, conditions = target, None
    report = aggregate_runs(collect_runs(sweep_dir, split=args.split), baseline=args.baseline)
    report["split"] = args.split
    out = Path(args.out or sweep_dir / f"aggregate_{args.split}.json")
    write_json(out, report)
    md = markdown_tables(report, conditions=conditions)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    _emit({"report": str(out), "markdown": str(out.with_suffix(".md")), "runs_without_results": report["runs_without_results"]})
    return 0


def cmd_viz(args: argparse.Namespace) -> int:
    from .scoring.segmentation import make_segmentation_backend
    from .scoring.sidecar import load_sidecar
    from .viz.overlay import (
        save_episode_contact_sheet,
        save_score_timeline,
        series_from_sidecar,
    )

    cfg = _load(args)
    out_dir = ensure_dir(Path(args.out or Path(cfg.paths.outputs_root) / "viz"))
    source = _make_source(
        cfg,
        backend=args.backend,
        episodes=[args.episode],
        synthetic_episodes=args.synthetic_episodes,
        synthetic_length=args.synthetic_length,
    )
    written: list[str] = []
    try:
        backend = make_segmentation_backend(
            cfg.visibility.segmentation, dataset_id=source.dataset_id
        )
        scores: dict[str, dict[int, float]] = {}
        sidecar = None
        try:
            sidecar = load_sidecar(
                cfg.paths.sidecar_root, args.sidecar_id or cfg.dataset.name
            )
        except FileNotFoundError:
            pass
        if sidecar is not None:
            frames, series = series_from_sidecar(sidecar, args.episode)
            for name in ("v", "c"):
                if name in series:
                    scores[name] = {
                        int(f): float(x) for f, x in zip(frames, series[name])
                    }
            timeline = save_score_timeline(
                out_dir / f"timeline__{source.dataset_id}__ep{args.episode:06d}.png",
                frames,
                series,
                title=f"{source.dataset_id} episode {args.episode}",
            )
            written.append(str(timeline))

        sheet = save_episode_contact_sheet(
            source,
            args.episode,
            backend,
            out_dir / f"overlay__{source.dataset_id}__ep{args.episode:06d}.png",
            scores=scores or None,
            n_tiles=args.tiles,
        )
        written.append(str(sheet))
    finally:
        source.close()
    _emit({"written": written, "episode": args.episode})
    return 0


def cmd_check_leakage(args: argparse.Namespace) -> int:
    from .data.corrupt import parent_of
    from .data.splits import (
        check_no_parent_overlap,
        check_variant_split_consistency,
        load_split,
    )

    cfg = _load(args)
    split = load_split(cfg.paths.manifest_dir, cfg.dataset.name)
    checks: dict[str, Any] = {"parent_overlap": check_no_parent_overlap(split).__dict__}

    manifest = read_json(Path(cfg.paths.manifest_dir) / "corruption_manifest.json")
    violations: list[str] = list(checks["parent_overlap"]["violations"])
    if isinstance(manifest, dict):
        mapping = {
            v["dataset_id"]: {int(k): int(p) for k, p in v["episode_parents"].items()}
            for v in manifest.get("variants", [])
        }
        variant_splits = {
            did: {ep: split.split_of(parent) for ep, parent in parents.items()}
            for did, parents in mapping.items()
        }
        report = check_variant_split_consistency(
            split, mapping, variant_splits=variant_splits
        )
        checks["variant_consistency"] = report.checks
        violations.extend(report.violations)

        # Independently re-derive each variant transition's parent from its key
        # and confirm the split agrees -- a check that does not trust the
        # manifest's own episode_parents field.
        mismatches = []
        for variant in manifest.get("variants", []):
            for key in variant.get("affected_transitions", [])[: args.sample_keys]:
                parent = parent_of(key)
                if parent.dataset_id != split.dataset_id:
                    mismatches.append(
                        f"{key}: parsed parent dataset {parent.dataset_id!r} != "
                        f"{split.dataset_id!r}"
                    )
                    continue
                try:
                    split.split_of(parent.episode_index)
                except KeyError:
                    mismatches.append(f"{key}: parent episode has no split assignment")
        checks["key_derived_parent_check"] = {
            "sampled_keys_per_variant": args.sample_keys,
            "mismatches": len(mismatches),
        }
        violations.extend(mismatches[:10])
    else:
        checks["variant_consistency"] = {"status": "no_corruption_manifest"}

    ok = not violations
    _emit(
        {
            "ok": ok,
            "violations": violations,
            "checks": checks,
            "clean_test_episodes_protected": len(split.protected_test),
        }
    )
    return 0 if ok else 1


def cmd_dump_config(args: argparse.Namespace) -> int:
    cfg = _load(args)
    if args.out:
        path = dump_config(cfg, args.out)
        _emit({"written": str(path)})
    else:
        _emit(cfg.to_dict())
    return 0


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="svdt",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"svdt {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("env", help="report what this machine can run")
    p.add_argument("--json", action="store_true", help="full machine-readable report")
    p.add_argument(
        "--refresh",
        action="store_true",
        help="re-probe torch/lerobot instead of using the cached verdict "
        "(use after installing or fixing them)",
    )
    p.set_defaults(func=cmd_env)

    p = sub.add_parser("download", help="fetch a dataset (dry-run by default)")
    _add_config_args(p)
    p.add_argument("--repo-id", help="override dataset.repo_id")
    p.add_argument("--local-dir", help="download into this directory instead of the HF cache")
    p.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    p.add_argument("--metadata-only", action="store_true", help="meta/ only: schema and task")
    p.add_argument("--sample", action="store_true", help="label this run as a sample fetch")
    p.add_argument("--no-videos", action="store_true", help="skip videos/")
    p.add_argument("--yes", action="store_true", help="confirm a large download")
    p.add_argument(
        "--confirm-above-bytes",
        type=int,
        default=1_000_000_000,
        help="refuse downloads larger than this without --yes (default 1 GB)",
    )
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("inspect", help="write the dataset manifest")
    _add_config_args(p)
    p.add_argument("--repo-id")
    p.add_argument("--out", help="manifest path (default outputs/dataset_manifest.json)")
    p.add_argument("--with-episodes", action="store_true", help="also read episode lengths")
    p.add_argument("--backend", default="auto", help="lerobot|local|hub_rows|synthetic|auto")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("split", help="episode-level train/val/test split")
    _add_config_args(p)
    p.add_argument("--episodes", help="episode list, e.g. 0-99")
    p.add_argument("--backend", default="auto")
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("corrupt", help="generate corruption variants and the manifest")
    _add_config_args(p)
    p.add_argument("--backend", default="auto")
    p.set_defaults(func=cmd_corrupt)

    p = sub.add_parser("score", help="compute v_t and c_t into a score sidecar")
    _add_config_args(p)
    p.add_argument("--episodes", help="episode list; default = train+val from the split")
    p.add_argument("--all-episodes", action="store_true")
    p.add_argument("--backend", default="auto")
    p.add_argument("--stride", type=int, default=1, help="frame stride for visibility")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-frames-per-episode", type=int, default=None)
    p.add_argument("--with-corruptions", action="store_true", help="also score the variants")
    p.add_argument("--skip-visibility", action="store_true", help="reliability only")
    p.add_argument("--sidecar-id", help="sidecar name (default dataset.name)")
    p.add_argument("--force", action="store_true", help="recompute even if up to date")
    p.add_argument("--synthetic-episodes", type=int, default=4)
    p.add_argument("--synthetic-length", type=int, default=24)
    p.set_defaults(func=cmd_score)

    p = sub.add_parser(
        "visual-trust",
        help="time-aligned clarity + pot visibility from raw sidecar columns -> new sidecar",
    )
    _add_config_args(p)
    p.add_argument("--sidecar-id", help="input sidecar (default dataset.name)")
    p.add_argument("--visibility-id", nargs="+",
                   help="sidecar(s) with seg_visible__object__<camera> (SAM run, shards allowed)")
    p.add_argument("--perception-camera", default="observation.images.cam_high",
                   help="camera whose visibility becomes q_perception")
    p.add_argument("--bin-frames", type=int, default=50, help="time-bin width for the cross-episode median")
    p.add_argument("--out-root", required=True, help="sidecar root for the result (keeps dataset.name)")
    p.set_defaults(func=cmd_visual_trust)

    p = sub.add_parser("weights", help="derive w_t and report its distribution")
    _add_config_args(p)
    p.add_argument("--sidecar-id")
    p.set_defaults(func=cmd_weights)

    p = sub.add_parser(
        "confidence-score",
        help="label-free perception confidence q_perception from raw model scores",
    )
    _add_config_args(p)
    p.add_argument("--predictions", help="optional entity-level prediction CSV")
    p.add_argument("--model-id", help="model ID for scores extracted from the score sidecar")
    p.add_argument("--model-version", help="model version for extracted scores")
    p.add_argument("--sidecar-id")
    p.add_argument("--out", help="observation JSONL output path")
    p.set_defaults(func=cmd_confidence_score)

    p = sub.add_parser("train", help="train ACT (default) or SmolVLA, or run the reference trainer")
    _add_config_args(p)
    p.add_argument("--train-backend", choices=["lerobot", "reference"], default=None)
    p.add_argument("--backend", default="auto", help="dataset backend")
    p.add_argument("--method", help="override weighting.method")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--chunk-size", type=int, default=8, help="reference trainer chunk size")
    p.add_argument("--episodes", help="used when no split file exists")
    p.add_argument("--sidecar-id")
    p.add_argument("--dry-run", action="store_true", help="resolve and record the plan only")
    p.add_argument("--synthetic-episodes", type=int, default=4)
    p.add_argument("--synthetic-length", type=int, default=24)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="offline metrics and score quality")
    _add_config_args(p)
    p.add_argument("--sidecar-id")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("team-manifest", help="corruption ground truth for a v1 Hub repo")
    _add_config_args(p)
    p.add_argument("--clean-root", help="local train_clean repo (default: sibling of dataset.root)")
    p.add_argument("--out", help="manifest path (default: dataset.corruption_manifest)")
    p.set_defaults(func=cmd_team_manifest)

    p = sub.add_parser("export-variants", help="write a corruption mixture as a LeRobot dataset")
    _add_config_args(p)
    p.add_argument("--groups", required=True, help="spec=episodes,... e.g. v1sim_haze=9,v1sim_object=9")
    p.add_argument("--out", required=True, help="output dataset root")
    p.add_argument("--repo-id", required=True, help="repo id recorded in the new dataset, e.g. local/insertion_visual")
    p.add_argument("--episodes", help="source episode pool, e.g. 0-44 (default: all)")
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_export_variants)

    p = sub.add_parser("rollout", help="closed-loop success rate of a checkpoint")
    _add_config_args(p)
    p.add_argument("checkpoint", help="checkpoint dir written by svdt train (e.g. .../final)")
    p.add_argument("--benchmark", help="registered benchmark dataset (default: dataset.repo_id)")
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--start-seed", type=int, default=None)
    p.add_argument("--n-envs", type=int, default=1)
    p.add_argument("--videos-dir")
    p.add_argument("--render", type=int, default=0, help="episodes to save as video")
    p.add_argument("--out")
    p.set_defaults(func=cmd_rollout)

    p = sub.add_parser("policy-eval", help="offline action-chunk error of a checkpoint")
    _add_config_args(p)
    p.add_argument("checkpoint", help="checkpoint dir written by svdt train (e.g. .../final)")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--stride", type=int, default=5, help="evaluate every N-th frame")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-batches", type=int, default=None, help="smoke-test limit")
    p.add_argument("--out")
    p.set_defaults(func=cmd_policy_eval)

    p = sub.add_parser("compare", help="paired per-episode comparison of two policy-eval reports")
    p.add_argument("a", help="policy-eval report A")
    p.add_argument("b", help="policy-eval report B")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("paired-eval", help="score change vs the clean copy of the same frame")
    _add_config_args(p)
    p.add_argument("--sidecar-id", help="variant sidecar (default: dataset.name)")
    p.add_argument("--clean-sidecar-id", help="default: the train_clean sidecar of the same family")
    p.add_argument("--clean-root", help="local train_clean repo (default: sibling of dataset.root)")
    p.add_argument("--scores", nargs="*", help="limit to these score columns")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    p.set_defaults(func=cmd_paired_eval)

    p = sub.add_parser("detector-check", help="run the prompted detector on a few frames per camera")
    _add_config_args(p)
    p.add_argument("--backend", default="auto", help="dataset backend")
    p.add_argument("--episodes", help="kind=episode list, e.g. clean=0,steam=1,object=11 (default: from the episode map)")
    p.add_argument("--cameras", nargs="*", help="default: every camera of the dataset")
    p.add_argument("--frames", type=int, default=8, help="frames per episode and camera")
    p.add_argument("--stride", type=int, default=5, help="scoring stride used for the time estimate")
    p.add_argument("--episodes-per-condition", type=int, default=65, help="for the time estimate")
    p.add_argument("--out")
    p.set_defaults(func=cmd_detector_check)

    p = sub.add_parser("sweep", help="train + evaluate every run of a sweep plan (resumable)")
    p.add_argument("plan", help="sweep plan YAML, e.g. configs/sweeps/e2_priority1.yaml")
    p.add_argument("--gpus", help="comma-separated GPU ids, one run per GPU at a time (e.g. 2,3)")
    p.add_argument("--only", nargs="*", help="keep runs whose name contains one of these")
    p.add_argument("--dry-run", action="store_true", help="list runs and pending steps only")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("aggregate", help="result tables of a sweep")
    p.add_argument("plan", help="sweep plan YAML or the sweep output directory")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--baseline", default="uniform")
    p.add_argument("--out")
    p.set_defaults(func=cmd_aggregate)

    p = sub.add_parser("viz", help="mask overlays and score timelines")
    _add_config_args(p)
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--backend", default="auto")
    p.add_argument("--tiles", type=int, default=12)
    p.add_argument("--out")
    p.add_argument("--sidecar-id")
    p.add_argument("--synthetic-episodes", type=int, default=4)
    p.add_argument("--synthetic-length", type=int, default=24)
    p.set_defaults(func=cmd_viz)

    p = sub.add_parser("check-leakage", help="prove no episode leaks across splits")
    _add_config_args(p)
    p.add_argument("--sample-keys", type=int, default=200)
    p.set_defaults(func=cmd_check_leakage)

    p = sub.add_parser("dump-config", help="print the fully resolved config")
    _add_config_args(p)
    p.add_argument("--out")
    p.set_defaults(func=cmd_dump_config)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:  # pragma: no cover
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(
            json.dumps(
                {"status": "error", "error_type": type(exc).__name__, "error": str(exc)},
                indent=2,
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        if "--traceback" in (argv or sys.argv):  # pragma: no cover
            raise
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
