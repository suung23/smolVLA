"""Detector check before scoring (P0-3). Fake detector, synthetic frames."""

from __future__ import annotations

import json

import numpy as np
import pytest

from svdt.config import SegmentationConfig
from svdt.eval.detector_check import (
    occlusion_windows,
    pick_check_episodes,
    run_detector_check,
    sample_frames,
    summarize_detections,
)
from svdt.scoring.segmentation import make_segmentation_backend
from svdt.scoring.segmentation.prompted import PROMPT_SCORES_KEY, PromptedSegmentationBackend


class _PotOnEvenFrames:
    """Finds the pot (0.8) on every other image; the door only leaves a raw score."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, images, prompts):
        out = []
        for frame in images:
            found = self.calls % 2 == 0
            self.calls += 1
            entry = {PROMPT_SCORES_KEY: {"object": {"the door": 0.1}}}
            if found:
                mask = np.zeros(frame.shape[:2], dtype=bool)
                mask[5:15, 5:15] = True
                entry["object"] = {"mask": mask, "score": 0.8}
                entry[PROMPT_SCORES_KEY]["object"]["the pot"] = 0.8
            out.append(entry)
        return out


EPISODE_MAP = {
    "0": {"visual": None, "action": None},
    "1": {"visual": "steam", "action": "noise"},
    "2": {"visual": None, "action": "shift"},
    "3": {"visual": "object", "action": None},
    "4": {"visual": "steam", "action": None},
    "5": {"visual": "object", "action": "outlier"},
}


def test_episode_choice_prefers_purely_visual_corruption():
    picked = pick_check_episodes(EPISODE_MAP)
    assert picked == {"clean": [0], "steam": [4], "object": [3]}
    # with only action-corrupted visual episodes left, those are used
    only = {k: v for k, v in EPISODE_MAP.items() if k in {"0", "1", "5"}}
    assert pick_check_episodes(only) == {"clean": [0], "steam": [1], "object": [5]}
    # an action-only episode never counts as clean
    assert pick_check_episodes({"2": EPISODE_MAP["2"]}) == {}


def test_frame_sampling_and_windows():
    assert sample_frames(100, 5).tolist() == [0, 25, 50, 74, 99]
    assert sample_frames(100, 3, (40, 60)).tolist() == [40, 50, 59]
    assert sample_frames(10, 3, (20, 30)).size == 0
    manifest = {"variants": [{"spec_name": "v1_object_occlusion", "affected_frames": {"3": [7, 8, 9]}},
                             {"spec_name": "v1_steam", "affected_frames": {"4": [0, 1]}}]}
    assert occlusion_windows(manifest) == {3: (7, 10)}


def test_summary_counts_detections_and_raw_scores():
    recs = [
        {"kind": "clean", "camera": "c", "targets": {"object": {"evidence": True, "confidence": 0.8}},
         "prompt_scores": {"object": {"the pot": 0.8, "the door": 0.1}}},
        {"kind": "clean", "camera": "c", "targets": {"object": {"evidence": False, "confidence": None}},
         "prompt_scores": {"object": {"the door": 0.2}}},
    ]
    s = summarize_detections(recs, box_threshold=0.3)["clean"]["c"]
    assert s["roles"]["object"]["detection_rate"] == 0.5
    assert s["roles"]["object"]["mean_confidence_when_detected"] == 0.8
    assert s["prompts"]["the pot"]["mean_raw_score"] == 0.4  # missing box counts as 0
    assert s["prompts"]["the pot"]["fraction_frames_above_box_threshold"] == 0.5
    assert s["prompts"]["the door"]["fraction_frames_with_any_box"] == 1.0


def test_run_writes_sheets_and_reports(source, tmp_path):
    backend = PromptedSegmentationBackend(
        _PotOnEvenFrames(), prompts={"object": ["the pot", "the door"], "gripper": ["the gripper"]}
    )
    cam = source.schema.camera_keys[0]
    report = run_detector_check(
        source, backend, episodes={"clean": [0], "object": [1]}, cameras=[cam], out_dir=tmp_path,
        n_frames=4, windows={1: (8, 16)}, full_frames_per_camera=20, scoring_stride=5, box_threshold=0.3,
    )
    assert len(report["sheets"]) == 2 and all((tmp_path / p.split("\\")[-1].split("/")[-1]).exists() for p in report["sheets"])
    assert report["throughput"]["images"] == 8
    clean = report["summary"]["clean"][cam]
    assert clean["n_frames"] == 4 and clean["roles"]["object"]["detection_rate"] == 0.5
    assert clean["roles"]["gripper"]["detection_rate"] == 0.0
    assert report["full_scoring_estimate"]["images_per_condition"] == 4
    json.dumps(report)  # serialisable


def test_inherited_reason_param_does_not_reach_the_detector():
    cfg = SegmentationConfig(
        backend="prompted",
        params={"reason": "left over from the null backend", "segmenter": "transformers_zero_shot", "box_threshold": 0.3},
        prompts={"object": ["the pot"], "gripper": ["the gripper"]},
    )
    backend = make_segmentation_backend(cfg, dataset_id="x")
    assert "reason" not in backend._params and backend._params["box_threshold"] == 0.3


def test_scoring_roles_without_a_prompt_are_skipped_not_fatal(source):
    """`svdt score` asks for object, gripper and goal; the cabinet has no goal prompt."""
    from svdt.config import VisibilityConfig
    from svdt.scoring.visibility import VisibilityScorer

    cfg = VisibilityConfig()
    cfg.segmentation = SegmentationConfig(
        backend="prompted",
        params={"segmenter": "transformers_zero_shot"},
        prompts={"object": ["the pot"], "gripper": ["the gripper"]},
    )
    scorer = VisibilityScorer(cfg, source.schema)  # default roles include goal
    assert scorer.backend.roles == ("object", "gripper")
    with pytest.raises(ValueError, match="no prompt for any"):
        make_segmentation_backend(
            SegmentationConfig(backend="prompted", prompts={"object": ["x"]}), dataset_id="x", roles=["goal"]
        )


def test_v1_configs_enable_the_detector():
    from pathlib import Path

    from svdt.config import load_config

    root = Path(__file__).resolve().parents[1]
    cfg = load_config([str(root / "configs/dataset/cabinet_v1_train_visual.yaml")], [])
    seg = cfg.visibility.segmentation
    assert seg.backend == "prompted"
    assert seg.params["segmenter"] == "transformers_zero_shot"
    assert seg.prompts["object"] and seg.prompts["gripper"]
