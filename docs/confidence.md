# Perception confidence (label-free)

Perception confidence, q_perception, is kept separate from data quality. Data quality is visibility v_t and action reliability c_t. The project does not hand-label perception outcomes. Raw model scores are therefore **not calibrated**. Each score is mapped onto [0, 1] by a fixed, declared, label-free transform. q_perception is a relative confidence, not a probability of success.

## Data quality vs. model confidence

v_t describes the recorded frame only: `v_t = 0.375*q_object + 0.3125*q_gripper + 0.3125*q_image`. The segmentation backend's raw score is model confidence. It is stored in the score sidecar as raw `seg_confidence__<role>__<camera>` columns, plus `seg_prompt_score__<role>__<camera>__<i>` when the backend reports per-prompt scores. It reaches weighting only through q_perception.

The masks behind q_object/q_gripper still come from the backend. The backend is the instrument that measures visible area, and q_perception says how far that instrument can be trusted.

The earlier formula, `0.30*q_object + 0.25*q_gripper + 0.20*q_segmentation + 0.25*q_image`, added the raw score into v_t. Reproduce it for baseline comparison with `-c configs/visibility/legacy_seg_confidence.yaml`. Such a sidecar records `model_score_terms: ["segmentation"]` in its visibility metadata. Weighting refuses any method that reads both that v_t and q_perception, because the same detector scores would be counted twice.

## How q_perception is computed

1. **Per entity and camera.** Each configured entity reads its own score. With `prompt`, it reads that prompt's best score, so pot, door and handle stay separate under the `object` role. Without `prompt`, it reads the role's best detection score.
2. **Normalisation** (`confidence.normalization`):
   - `reference_percentile` (default): `q = clip(s / P90(s_ref), 0, 1)`. The reference is the 90th percentile of the same model, score type and entity, taken over clean train and validation episodes. Test episodes and corrupted copies never set the scale. A group with fewer than `min_reference_samples` reference scores is left unavailable.
   - `identity`: `q = clip(s, 0, 1)`.
3. **Outcomes.** Every observation is one of three:
   - `scored`
   - `failure`: the model ran and found nothing (`not_detected`). With `miss_policy: failure` this counts as 0.
   - `unavailable`: never replaced by a number.

   Unavailable reasons:

   | reason | meaning |
   |---|---|
   | `not_sampled` | the frame was skipped by `--stride` |
   | `model_not_run` | null backend |
   | `no_offline_mask` | mask_track had no mask |
   | `score_missing` | detection without a score |
   | `score_column_unavailable` | the backend emits no scores |
   | `insufficient_reference` | too few reference scores to normalise |

4. **Frame level.** Cameras are combined per entity with `camera_aggregation`. The default is `maximum`: an entity counts as perceived if any camera perceives it. Per-camera rows stay in the observation file. Entities are combined by an importance-weighted geometric mean. A critical entity caps the frame. An unavailable critical entity makes the frame unavailable. An unavailable non-critical entity is dropped and the remaining weights are renormalised.
5. **Stride alignment.** A transition whose frame was not sampled borrows q from the nearest sampled frame of the same episode and variant. The search reaches up to `alignment_max_frames` frames (default: stride − 1). Ties go to the earlier frame. Borrowed values are flagged `q_perception_aligned`, with the source frame in `raw["q_perception_source_frame"]`.

## Workflow

    svdt split -c configs/dataset/cabinet.yaml --backend local
    svdt score -c configs/dataset/cabinet.yaml --backend local --all-episodes --stride 5 \
        -o visibility.segmentation.backend=prompted
    svdt confidence-score -c configs/dataset/cabinet.yaml
    svdt train -c configs/train/cabinet_act.yaml -o weighting.method=perception_reliability

For Grounding DINO, set `visibility.segmentation.params.score_threshold` below `box_threshold`, for example 0.05. Weak boxes then still leave a raw score instead of vanishing into `not_detected`.

Supported weighting methods are `perception_only`, `visibility_perception`, `perception_reliability`, `combined_three_way` and `factorized`, in addition to the baseline methods. Use the same episodes and training budget for every condition. Choose coefficients on validation episodes only.

## Factorized weighting

An ACT or SmolVLA sample conditions on one frame t and supervises the H = 50 actions t … t+H−1. `factorized` (`configs/weighting/factorized.yaml`) therefore weights each chunk step on its own:

    w[i,k] = w_obs(t_i) · w_act(t_i + k)
    w_obs  = clip((beta_visibility·v + beta_perception·q) / (beta_visibility + beta_perception), w_min, 1)
    w_act  = clip(c, w_min, 1)

The quality of the observed frame scales the whole chunk. Each recorded action's reliability scales only its own step. The loss is the element-pooled weighted mean of the policy's (B, H, D) action error: L1 for ACT (the default policy), flow-matching error for SmolVLA. With every weight 1 it equals the policy's own mean loss exactly.

This method needs svdt's training loop. LeRobot's own sample-weighting hook accepts only (B,) weights. The loop supports SmolVLA and ACT (`configs/train/cabinet_act.yaml`). For ACT the weights apply to its (B, H, D) L1 action error; the CVAE KL term is added unweighted, so with every weight 1 the loss equals `ACTPolicy.forward` (`tests/test_act_loss_adapter.py`). `tests/test_smolvla_parity.py` checks svdt's element-wise loss against `SmolVLAPolicy.forward` on the real checkpoint. It is opt-in with `SVDT_SMOLVLA_PARITY=1`.

## Instance-level predictions (CSV)

A detector run outside the pipeline can supply `--predictions`. No labels file exists.

    key,entity_id,entity_role,output_type,camera_id,timestamp,fps,stride,raw_confidence,raw_score_type,model_id,model_version,condition_id,severity,available,missing_reason

Record a missed detection as an empty `raw_confidence` with `missing_reason=not_detected`.

## Checking q without labels

`confidence__<dataset>.json` and the `perception_confidence` block of `svdt eval` report three things:

- coverage by entity, camera, condition and split, with the missing reasons;
- distributions of the normalised and frame-level confidence;
- `paired_condition_shift_non_train`: each corrupted transition is paired with the clean transition at the same episode and frame, and `q_variant − q_clean` is summarised per condition.

A useful q falls under perception corruptions such as occlusion, blur and exposure, and stays put under action-only corruptions. `svdt eval` also reports the AUROC of q_perception against the injected corruption labels. Those labels come from the corruption manifest, not from annotation. The final test of q is the held-out training result.
