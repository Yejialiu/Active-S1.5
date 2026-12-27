# RGB V-JEPA2 vs Scratch on True BO Rich Logs

Date: 2026-07-14

Task: `CloseSingleDoor`, scenes `1,4,7,8,9`, seed `1`, one episode per scene.

Goal: use RGB pretrained JEPA WM (`vjepa2_ac_droid`) with robot-relative delta pose targets, generate richer RGB paired logs from Mobi-pi BO candidates and scores, then compare simulator generalization against a scratch RGB WM.

## Method Overview

The full method is a staged pipeline for testing whether a pretrained RGB JEPA world model can improve cross-scene mobile-manipulation pose prediction over a scratch RGB world model.

### 1. Replace point-cloud WM input with RGB JEPA features

The original direction was to use a pretrained JEPA-style world model that already carries general physical/visual knowledge, then finetune it on Mobi-pi scene data. Because `jepa_wm_droid` depends on gated DINOv3 ViT-L/16 raw `.pth` weights, the working pretrained path was changed to `vjepa2_ac_droid`, which loads from public `facebookresearch/jepa-wms` checkpoints.

Implementation:

- Use RGB image input instead of 3D cloud for the pose JEPA WM.
- Keep a small pose proposal head that predicts multiple SE(2) base candidates.
- Use `vjepa2_ac_droid` as frozen pretrained RGB encoder, then finetune the projection / pose heads.
- Keep scratch RGB encoder as the baseline.

### 2. Change target from global XY to robot-relative delta pose

Global XY targets make the model memorize layout coordinates and weaken scene generalization. The target was changed to robot-relative delta pose:

- Input context pose is saved as `world_mobi_context_pose`.
- Global teacher poses are converted to local robot-frame deltas during training.
- At realtime eval, predicted deltas are converted back to global poses before navigation.

This makes the WM learn "where should the robot move relative to its current observation" rather than "which absolute coordinate is good in this layout".

### 3. Generate richer RGB paired logs from true BO teacher

The first fallback logs were too weak because the teacher pose collapsed to almost the same global pose across scenes. We then generated true Mobi-pi BO logs:

- For each scene, save local RGB, local PCD, context pose, BO sampled poses, and BO sampled scores.
- Each scene log contains 50 candidates: 25 initial samples plus 25 BO samples.
- This gives richer supervision than a single final pose.

The data format used for training is:

- `ep0_local_realtime.png`: RGB input
- `ep0_info.npz`: `sampled_points`, `sampled_scores`, `world_mobi_context_pose`, rollout histories

### 4. Initial training: top-K pose-set loss

The first training objective used the top-K BO candidates as an unordered target set. The model predicted 64 candidate poses and was trained with a Chamfer-like pose distance:

- target-to-pred distance: every teacher target should be covered by some prediction
- pred-to-target distance: predictions should stay near the teacher set
- latent JEPA loss: predicted pose latents should match target pose latents
- diversity loss: avoid collapsed candidates

Result:

- `vjepa2_ac_droid` trained to a lower loss than scratch.
- But simulator success stayed `0/5` for both.

Diagnosis:

- Pretrained RGB features helped optimization.
- But medoid selection over an unordered candidate cloud selected poor poses.
- Heading errors were especially damaging.

### 5. Score-weighted and first-candidate supervision

To make the learned candidate distribution more actionable, the loss was changed:

- Convert BO scores to softmax weights over top-K targets.
- Increase heading weight.
- Add `best_pose_loss`: ensure some candidate is near the best target.
- Add `first_pose_loss`: force candidate `0` to match the intended best target.
- At eval, use `--world_mobi_wm_select first` instead of medoid.

This changed the behavior from "predict a cloud and average/select medoid" to "candidate 0 is the model's best-action proposal".

Result:

- Simulator improved from `0/5` to `1/5`.
- The model reproduced the layout7 successful teacher pose and succeeded there.

### 6. Fix teacher-label ambiguity with `nav_or_score`

BO scores were not always reliable labels. In layout9, many candidates had tied negative scores, and `argmax(sampled_scores)` selected a poor target. The actual pose passed to navigation could be recovered from rollout history.

The target source was changed:

- If navigation final error is small, use `base_vec_history[-1]` as target0.
- Otherwise, fall back to score-top target.

This is exposed as:

- `TEACHER_POSE_SOURCE=nav_or_score`

Result:

- Layout9 pose prediction became accurate offline.
- Simulator success stayed `1/5`, because layout9 rollout still failed even with the corrected pose.

### 7. Rollout-labeled teacher validation

The final diagnosis was to test whether layout9 was still a WM problem or a policy/teacher-label problem. We ran fixed-pose rollouts that bypass the WM entirely:

- Execute the same predicted/global pose directly with `--fixed_pose`.
- Export candidate pose JSON with `scripts/export_fixed_pose_candidates.py`.
- Run `--fixed_pose_file` repeated trials to estimate candidate success rate.

Findings:

- The navfirst layout9 pose failed `0/3`, including trials with near-zero navigation error.
- The first five layout9 BO-history candidates failed `0/10`.

Therefore, layout9 should not be treated as a reliable positive teacher sample. The remaining bottleneck is no longer pose regression; it is teacher reliability and policy success labeling.

### Current conclusion

The best current method is:

1. Use RGB `vjepa2_ac_droid` pretrained encoder.
2. Train in `robot_delta` target frame.
3. Use true BO rich logs, not collapsed proxy logs.
4. Use score-weighted top-K supervision.
5. Force candidate `0` to match the intended teacher pose.
6. Select candidate `0` at eval.
7. Use `nav_or_score` target extraction to avoid BO-score tie bugs.
8. Treat rollout-labeled success rate as the final teacher signal.

Current accuracy:

- Scratch RGB robot_delta baseline: `0/5`
- Early V-JEPA2 medoid: `0/5`
- Score-weighted V-JEPA2 first-candidate: `1/5`
- Nav-or-score V-JEPA2 first-candidate: `1/5`
- BO teacher single-run logs: `2/5`, but layout9 positive label is not stable under repeated fixed-pose validation.

Next direction:

- Collect repeated rollout-labeled candidates per scene.
- Train a score/ranking head from actual success rates.
- Treat ambiguous or failed fixed-pose candidates as negatives.
- Only use stable rollout-positive poses as first-candidate targets.

## What was fixed / generated

- Fixed local scene asset paths under `vendor/mobipi/scene_data/close_single_door` with `scripts/fix_mobipi_scene_paths.py`.
- Used CUDA 12.6 nvcc for `gsplat` extension:
  - `PATH=/usr/local/cuda-12.6/bin:...`
  - `CUDA_HOME=/usr/local/cuda-12.6`
  - `TORCH_CUDA_ARCH_LIST=8.9`
- Generated true BO RGB paired logs with:
  - `--save_rgb_paired_logs`
  - `--bo_num_samples 25`
  - `--num_init_samples 25`
  - `--skip_detection`
  - `--base_estimator ET`
- Output root:
  - `/data/yjliu/robot/NWMM/runs/rich_rgb_bo_5scene_1ep_b25_i25_cuda126_fixedpaths`

Each scene saved:

- `ep0_local_realtime.png`
- `ep0_local_realtime.pcd`
- `ep0_info.npz`
- `sampled_points`: `(50, 3)`
- `sampled_scores`: `(50,)`
- `world_mobi_context_pose`

Note: Mobi-pi internally calls BO with `n_iterations=bo_num_samples // 5`, so `25` BO samples plus `25` init samples produced 50 total candidates per scene.

## BO teacher logs

| Scene | Candidates | Score range | Teacher best pose | Rollout |
| --- | ---: | --- | --- | --- |
| layout1_style1_seed1 | 50 | `[-3.000, 0.181]` | `[2.657, -0.810, 1.699]` | fail |
| layout4_style4_seed1 | 50 | `[-3.000, 0.186]` | `[2.399, -3.999, -0.008]` | fail |
| layout7_style7_seed1 | 50 | `[-3.000, 0.430]` | `[0.817, -2.227, 3.042]` | success |
| layout8_style8_seed1 | 50 | `[-3.000, 0.149]` | `[3.418, -2.524, 0.049]` | fail |
| layout9_style9_seed1 | 50 | `[-3.000, -2.000]` | `[3.277, -2.650, -0.023]` | success |

Teacher BO success: `2/5`.

## Training setup

Common settings:

- Input: RGB image.
- Target frame: `robot_delta`.
- Training scenes: all five BO log dirs mixed.
- `top_k=20`, using top-scored BO candidates as pose targets.
- `NUM_CANDIDATES=64`
- `DIVERSITY_LOSS_WEIGHT=0.08`
- `EPOCHS=3`
- `REPEAT=8`
- `BATCH_SIZE=1`

Checkpoints:

- Scratch:
  - `/data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/scratch_rgb_robot_delta_rich_bo_b25_i25_mixed5_e3_r8.pt`
- V-JEPA2:
  - `/data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/vjepa2_ac_droid_rgb_robot_delta_rich_bo_b25_i25_mixed5_e3_r8.pt`

Training loss:

| Model | Epoch 0 loss | Epoch 2 loss | Epoch 2 pose loss |
| --- | ---: | ---: | ---: |
| Scratch RGB | 1.40048 | 0.88691 | 0.71855 |
| `vjepa2_ac_droid` frozen encoder | 1.14789 | 0.75157 | 0.61651 |

Observation: pretrained RGB JEPA lowers training loss under the same small-data setup.

## Simulator eval

Eval settings:

- `--world_mobi_v1_realtime`
- `--world_mobi_variant v3wm`
- `--world_mobi_wm_select medoid`
- Same scenes: `1,4,7,8,9`
- One episode per scene.

Run roots:

- Scratch:
  - `/data/yjliu/robot/NWMM/runs/eval_scratch_rgb_robot_delta_rich_bo_b25_i25_mixed5_e3_r8`
- V-JEPA2:
  - `/data/yjliu/robot/NWMM/runs/eval_vjepa2_ac_droid_rgb_robot_delta_rich_bo_b25_i25_mixed5_e3_r8`

| Scene | Scratch pose | Scratch | V-JEPA2 pose | V-JEPA2 |
| --- | --- | --- | --- | --- |
| layout1 | `[0.988, -2.557, 1.140]` | fail | `[0.984, -2.213, 0.969]` | fail |
| layout4 | `[1.697, -4.180, 1.117]` | fail | `[1.687, -3.924, 0.966]` | fail |
| layout7 | `[1.299, -2.916, 1.657]` | fail | `[1.164, -2.826, 1.507]` | fail |
| layout8 | `[2.360, -2.652, 0.590]` | fail | `[2.578, -2.319, 0.433]` | fail |
| layout9 | `[1.399, -2.649, -1.499]` | fail | `[1.580, -3.004, -1.654]` | fail |

Simulator success:

- Scratch RGB: `0/5`
- `vjepa2_ac_droid`: `0/5`

Conclusion: this run does not show simulator success improvement from RGB pretrained JEPA yet. It does show better optimization loss for `vjepa2_ac_droid`, but the learned pose head is still not calibrated enough to reproduce BO teacher poses, especially heading.

## Current bottlenecks

- Dataset is tiny: five scenes, one RGB/context frame per scene.
- The current JEPA pose loss uses top-K target sets but does not directly learn BO score ranking.
- Eval saves one final medoid pose with constant score `1.0`, so candidate-score visualization warnings appear and score calibration cannot be inspected from realtime eval logs.
- Heading error is large in successful-teacher scenes, especially layout7.
- layout9 BO scores were all negative, even though rollout succeeded; this indicates score scale is not comparable across scenes.

## Accuracy improvements to try next

1. Generate more paired logs:
   - 5 to 10 episodes per scene.
   - More scenes if available.
   - Include random/context jitter around robot start pose.
2. Train a score/ranking head:
   - Predict BO score for each candidate.
   - Use pairwise ranking loss or softmax cross entropy over sampled candidates.
   - Select by learned score instead of medoid-only.
3. Improve pose target parameterization:
   - Keep `robot_delta`.
   - Represent heading as `sin(theta), cos(theta)` during training.
   - Weight heading loss higher for mobile manipulation.
4. Use score-weighted top-K targets:
   - Convert BO scores to per-scene normalized weights.
   - Downweight poor candidates with score `-3`.
   - Avoid treating all top-20 poses equally.
5. Train longer after data expansion:
   - Start with `EPOCHS=20`, `REPEAT=32`.
   - Keep encoder frozen first; then try LoRA/adapters or unfreeze only the projection/head.
6. Make eval inspect richer candidates:
   - Save all realtime WM candidate poses and internal selection scores with `--world_mobi_rich_logs`.
   - Compare candidate coverage against BO teacher, not only final medoid.
7. Use teacher success filtering:
   - Prefer scenes/episodes where BO rollout succeeds.
   - Keep failures as negatives for ranking, not as equal pose targets.

## Follow-up: score-weighted first-candidate training

Implemented after the initial `0/5` eval:

- `jepa_pose_loss(...)` now accepts `target_weights`, `theta_weight`, `best_pose_loss_weight`, and `first_pose_loss_weight`.
- `WorldMobiJEPADataset` converts BO `sampled_scores` into per-scene softmax weights for top-K poses.
- `scripts/train_image_pose_jepa_close_single_door.sh` exposes:
  - `SCORE_WEIGHT_TEMPERATURE`
  - `THETA_WEIGHT`
  - `BEST_POSE_LOSS_WEIGHT`
  - `FIRST_POSE_LOSS_WEIGHT`
- New training objective can force candidate `0` to match the BO top-scored pose, then eval can use existing `--world_mobi_wm_select first`.

New checkpoint:

- `/data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/vjepa2_ac_droid_rgb_robot_delta_rich_bo_scorewt_first_b25_i25_mixed5_e10_r16.pt`

Training settings:

- `SCORE_WEIGHT_TEMPERATURE=0.05`
- `THETA_WEIGHT=0.75`
- `BEST_POSE_LOSS_WEIGHT=0.5`
- `FIRST_POSE_LOSS_WEIGHT=2.0`
- `DIVERSITY_LOSS_WEIGHT=0.02`
- `EPOCHS=10`
- `REPEAT=16`
- `FREEZE_PRETRAINED_IMAGE_ENCODER=1`

Training loss:

| Metric | Epoch 0 | Epoch 9 |
| --- | ---: | ---: |
| total loss | 4.77297 | 1.02781 |
| pose loss | 1.22496 | 0.48019 |
| best-pose loss | 0.63789 | 0.17301 |
| first-pose loss | 1.53241 | 0.19467 |

Offline pose check against BO teacher:

| Scene | Teacher best pose | First-candidate pose | XY err | Heading err |
| --- | --- | --- | ---: | ---: |
| layout1 | `[2.657, -0.810, 1.699]` | `[2.691, -0.862, 1.553]` | 0.062 | 0.145 |
| layout4 | `[2.399, -3.999, -0.008]` | `[2.332, -4.100, -0.080]` | 0.121 | 0.073 |
| layout7 | `[0.817, -2.227, 3.042]` | `[0.844, -2.260, 2.961]` | 0.043 | 0.080 |
| layout8 | `[3.418, -2.524, 0.049]` | `[3.322, -2.510, -0.014]` | 0.097 | 0.063 |
| layout9 | `[3.277, -2.650, -0.023]` | `[0.532, -2.455, -2.754]` | 2.752 | 2.731 |

Simulator eval with `--world_mobi_wm_select first`:

| Scene | Predicted pose | Result |
| --- | --- | --- |
| layout1 | `[2.743, -0.784, 1.603]` | fail |
| layout4 | `[2.334, -4.078, -0.053]` | fail |
| layout7 | `[0.835, -2.222, 2.997]` | success |
| layout8 | `[3.357, -2.489, 0.027]` | fail |
| layout9 | `[0.546, -2.455, -2.734]` | fail |

Updated simulator success:

- Previous scratch RGB robot_delta: `0/5`
- Previous `vjepa2_ac_droid` medoid: `0/5`
- New score-weighted first-candidate `vjepa2_ac_droid`: `1/5`
- BO teacher: `2/5`

Interpretation:

- The first-candidate objective fixes the medoid selection failure and reproduces BO teacher poses for 4 of 5 scenes.
- The simulator success improved from `0/5` to `1/5`, matching the teacher-success scene layout7.
- layout1/4/8 still fail because the BO teacher rollout also failed there, even when the pose is reproduced.
- layout9 is the remaining model failure: BO scores were all negative and the RGB WM did not learn the successful teacher pose. This should be handled by collecting more episodes for layout9 or using success-filtered/ranking supervision.

## Follow-up: nav-or-score teacher target

Problem found after the score-weighted first-candidate run:

- For BO logs, `sampled_scores.argmax()` is not always the pose that was actually executed.
- In layout9, many BO candidates tie at score `-2.0`; score argmax selected a bad pose near `[0.53, -2.29, -2.63]`.
- The successful BO rollout in layout9 actually navigated to about `[3.22, -2.39, -0.46]`.

Code change:

- Added `TEACHER_POSE_SOURCE=nav_or_score`.
- If navigation final error is small, training uses `base_vec_history[-1]` as target0.
- If navigation error is large, training falls back to score-top target.
- This avoids using the bad layout9 score-tie target while not polluting layout1 with a failed navigation endpoint.

New checkpoint:

- `/data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/vjepa2_ac_droid_rgb_robot_delta_rich_bo_navfirst_b25_i25_mixed5_e10_r16.pt`

Training settings:

- Same as score-weighted first-candidate run, plus `TEACHER_POSE_SOURCE=nav_or_score`.

Training loss:

| Metric | Epoch 0 | Epoch 9 |
| --- | ---: | ---: |
| total loss | 4.97210 | 0.96026 |
| pose loss | 1.12151 | 0.31528 |
| best-pose loss | 0.77935 | 0.15245 |
| first-pose loss | 1.64991 | 0.24549 |

Offline first-candidate pose check:

| Scene | Teacher target | First-candidate pose | XY err | Heading err |
| --- | --- | --- | ---: | ---: |
| layout1 | `[2.657, -0.810, 1.699]` | `[2.435, -0.909, 1.778]` | 0.243 | 0.079 |
| layout4 | `[2.398, -3.999, -0.008]` | `[2.287, -3.889, 0.102]` | 0.157 | 0.110 |
| layout7 | `[0.909, -2.359, 3.047]` | `[0.918, -2.389, 2.961]` | 0.031 | 0.087 |
| layout8 | `[3.418, -2.525, 0.049]` | `[3.084, -2.446, 0.287]` | 0.344 | 0.239 |
| layout9 | `[3.222, -2.386, -0.463]` | `[3.274, -2.360, -0.438]` | 0.058 | 0.025 |

Simulator eval with `--world_mobi_wm_select first`:

| Scene | Predicted pose | Result |
| --- | --- | --- |
| layout1 | `[2.476, -0.843, 1.829]` | fail |
| layout4 | `[2.277, -3.891, 0.144]` | fail |
| layout7 | `[0.914, -2.341, 3.004]` | success |
| layout8 | `[3.118, -2.431, 0.319]` | fail |
| layout9 | `[3.251, -2.367, -0.434]` | fail |

Updated simulator success remains `1/5`.

Interpretation:

- `nav_or_score` fixes the layout9 target-label bug: the model now reproduces the intended successful BO pose for layout9.
- However, layout9 rollout still failed despite near-zero navigation error, so the earlier BO success is likely sensitive to small state/pose/policy differences or episode stochasticity.
- The remaining accuracy bottleneck is now less about pose regression and more about reliable teacher labels: collect multiple episodes per scene and label targets by actual rollout success, not only BO score or a single successful rollout.

## Follow-up: fixed-pose robustness check

To test whether layout9 failure is still a WM pose error or a downstream policy/teacher-label issue, the navfirst layout9 pose was executed directly without WM:

- Pose: `[3.251, -2.367, -0.434]`
- Command mode: `--fixed_pose`
- Scene: layout9
- Episodes: 3
- Run root: `/data/yjliu/robot/NWMM/runs/fixed_pose_layout9_navfirst_pose_3ep`

Results:

| Episode | Success | Final nav error |
| --- | ---: | --- |
| ep0 | 0 | `[1.454, 0.001, 0.002]` |
| ep1 | 0 | `[0.000, 0.001, 0.000]` |
| ep2 | 0 | `[0.000, 0.000, 0.000]` |

Conclusion:

- The same layout9 pose failed `0/3`, including two runs with near-zero navigation error.
- This confirms the remaining layout9 issue is not mainly RGB WM pose regression.
- The single BO success should be treated as a low-confidence positive label; future training should use rollout-labeled success rates over repeated attempts.

Added helper:

- `scripts/export_fixed_pose_candidates.py`

Example outputs:

- `/data/yjliu/robot/NWMM/runs/fixed_pose_candidates/layout9_history_top5_repeat2.json`
- `/data/yjliu/robot/NWMM/runs/fixed_pose_candidates/layout9_score_top5_repeat2.json`

These can be passed to `eval_mobipi.py --fixed_pose_file` to label candidate success rates.

## Follow-up: rollout-labeled layout9 candidates

Ran fixed-pose labeling on the first five BO history candidates for layout9, each repeated twice:

- Pose file: `/data/yjliu/robot/NWMM/runs/fixed_pose_candidates/layout9_history_top5_repeat2.json`
- Run root: `/data/yjliu/robot/NWMM/runs/fixed_pose_label_layout9_history_top5_repeat2`
- Label summary: `/data/yjliu/robot/NWMM/runs/fixed_pose_label_layout9_history_top5_repeat2/layout9_history_top5_repeat2_labels.json`

Results:

| Candidate | Pose | BO score | Success | Nav-success trials |
| ---: | --- | ---: | ---: | ---: |
| 0 | `[3.222, -2.386, -0.462]` | -3.0 | 0/2 | 1/2 |
| 1 | `[1.038, -1.165, -2.762]` | -3.0 | 0/2 | 2/2 |
| 2 | `[3.277, -2.650, -0.023]` | -2.0 | 0/2 | 2/2 |
| 3 | `[1.471, -1.328, -0.339]` | -3.0 | 0/2 | 2/2 |
| 4 | `[1.408, -1.666, -0.415]` | -3.0 | 0/2 | 2/2 |

Overall: `0/10`.

Conclusion:

- None of the first five layout9 BO-history candidates are reliable positive labels.
- Candidate 2 has the best BO score among these (`-2.0`) but still fails `0/2`.
- This supports replacing BO-score supervision with rollout-labeled success rates.
- For layout9, the current paired log should probably be treated as negative/ambiguous, not a positive target.

## Follow-up: planned target pose vs pre-policy pose supervision

Motivation:

- A navigation target pose and the final pose immediately before manipulation are not the same semantic label.
- Navigation may introduce small pose changes, local planner clipping, collision detours, or orientation adjustments.
- The manipulation BC policy is conditioned by the robot's actual pre-policy state, so the heading that matters for success is the pre-policy heading, not only the BO/planned target heading.

Code changes:

- `vendor/mobipi/mobipi/eval/eval_mobipi.py` now stores separate pose fields in every `ep*_info.npz`:
  - `planned_goal_pose`: selected WM / BO target before navigation.
  - `navigation_goal_pose`: alias for the requested navigation target.
  - `post_nav_pose`: actual base pose after navigation.
  - `pre_policy_pose`: actual base pose immediately before manipulation policy rollout.
  - `world_mobi_refine_records[*].post_nav_pose`: actual pose after each iterative RGB-delta refinement step.
- `scripts/train_pose_jepa.py` now supports additional teacher sources:
  - `--teacher-pose-source planned_goal`: direct one-shot target-pose supervision.
  - `--teacher-pose-source pre_policy`: supervise the actual final pose before the manipulation policy starts.
- For old logs without the new fields:
  - `planned_goal` falls back to `sampled_points[0]`.
  - `pre_policy` falls back to `base_vec_history[-1]`.
- Both teacher modes still append valid score-ranked candidates as auxiliary targets when available, but the first target is the selected supervised pose with a positive synthetic score.

Training setup:

- Input: realtime robot RGB (`ep*_local_realtime.png`).
- Encoder: `vjepa2_ac_droid` from `facebookresearch/jepa-wms`.
- Encoder frozen: yes.
- Target frame: `robot_delta`.
- Delta clipping: `0.30 m`, `0.52 rad`.
- Scenes: layout1, layout4, layout7, layout8, layout9.
- Logs: `/data/yjliu/robot/NWMM/runs/rich_rgb_bo_5scene_1ep_b25_i25_cuda126_fixedpaths/CloseSingleDoor/mobipi_wo-det_ninit-25/bc_xfmr`

Checkpoints:

- Direct planned-goal supervision:
  - `/data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/vjepa2_ac_droid_rgb_robot_delta_direct_planned_goal_mixed5_e8_r16.pt`
  - Final train loss: `0.37939`
- Pre-policy supervision:
  - `/data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/vjepa2_ac_droid_rgb_robot_delta_pre_policy_mixed5_e8_r16.pt`
  - Final train loss: `0.37141`

Simulator eval:

- Command mode: realtime RGB WM, `--world_mobi_wm_select first`.
- Episodes: 1 per scene.
- Result JSON: `/data/yjliu/robot/NWMM/results/generalization/direct_vs_pre_policy_pose_eval_2026-07-19.json`

| Supervision | Success | Accuracy |
| --- | ---: | ---: |
| planned_goal / direct target pose | 0/5 | 0% |
| pre_policy / actual pose before manipulation | 0/5 | 0% |

Per-scene results:

| Scene | planned_goal result | pre_policy result |
| --- | --- | --- |
| layout1 | fail | fail |
| layout4 | fail | fail |
| layout7 | fail | fail |
| layout8 | fail | fail |
| layout9 | fail | fail |

Conclusion:

- In this small 5-scene, 1-episode-per-scene eval, neither direct target-pose supervision nor pre-policy pose supervision improves simulator success.
- The `pre_policy` model does learn a different pose distribution from `planned_goal`, especially in heading, but the changed heading is still not enough to make the downstream BC manipulation policy succeed.
- The current bottleneck is likely label quality and coverage rather than DINOv3 access or RGB input plumbing:
  - only one rich log per scene,
  - BO scores are noisy and sometimes all negative,
  - layout9 candidate replay showed `0/10` success for the top history candidates,
  - successful manipulation requires pose labels verified by repeated rollout success, not just the selected navigation target.

Recommended next experiment:

- Generate rollout-labeled pose datasets with repeated trials per candidate and scene.
- Train the RGB JEPA WM on success-rate-weighted labels.
- Compare three labels under the same setting:
  - `planned_goal`
  - `post_nav_pose`
  - `pre_policy_pose`
- Then evaluate with more than one episode per scene to reduce stochasticity.

## Follow-up: oracle/default success-pose supervision

Motivation:

- The canonical/default feasibility audit showed the manipulation policy can solve the task from verified success poses:
  - layout1: `9/10`
  - layout4: `10/10`
  - layout7: `9/10`
  - layout8: `3/10`
  - layout9: `7/10`
- These poses are cleaner teacher targets than BO-selected poses.

Code change:

- `scripts/train_image_pose_jepa_close_single_door.sh` now forwards `SUCCESS_POSE_JSON` into `scripts/train_pose_jepa.py`.
- This prevents accidental fallback to BO/first-candidate labels when the intended experiment is oracle/default pose supervision.

Teacher file:

- `/data/yjliu/robot/NWMM/results/generalization/close_single_door_5scene_oracle_success_poses_2026-07-14.json`

Training data:

- Input logs: `/data/yjliu/robot/NWMM/runs/fixed_default_pose_teacher_5scene_10ep_seed1/CloseSingleDoor/n2m_fixed_pose/bc_xfmr`
- Samples: 50 realtime RGB/context pairs, 10 per scene.
- Target: scene-matched oracle/default pose converted into robot-frame delta.

### Clipped multi-step delta

Setup:

- Delta clipping: `0.30 m`, `0.52 rad`
- Eval: `--world_mobi_num_delta_steps 6`
- Checkpoint:
  - `/data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/vjepa2_ac_droid_rgb_robot_delta_oracle_default_pose_5scene50_e8_r4.pt`
- Result:
  - `/data/yjliu/robot/NWMM/results/generalization/oracle_default_pose_delta6_eval_2026-07-20.json`

| Scene | Success | Final error to oracle |
| --- | ---: | --- |
| layout1 | 0 | `0.949 m`, `0.377 rad` |
| layout4 | 0 | `2.416 m`, `0.121 rad` |
| layout7 | 0 | `0.537 m`, `0.265 rad` |
| layout8 | 0 | `1.014 m`, `0.299 rad` |
| layout9 | 0 | `0.649 m`, `0.515 rad` |

Overall: `0/5`.

Interpretation:

- The multi-step controller moved in plausible directions for some scenes but did not converge into the policy success basin within 6 steps.
- Layout4 drifted badly in `y`, so the current learned small-delta policy is not yet reliable as a closed-loop controller.

### Full-delta direct target

Setup:

- Delta clipping disabled: `DELTA_MAX_XY_STEP=0`, `DELTA_MAX_THETA_STEP=0`
- Eval: `--world_mobi_num_delta_steps 1`
- Checkpoint:
  - `/data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/vjepa2_ac_droid_rgb_robot_delta_oracle_default_pose_full_delta_5scene50_e8_r4.pt`
- Result:
  - `/data/yjliu/robot/NWMM/results/generalization/oracle_default_pose_full_delta1_eval_2026-07-20.json`

| Scene | Success | Predicted pose | Prediction error to oracle | Nav residual |
| --- | ---: | --- | --- | --- |
| layout1 | 1 | `[0.476, -1.013, 1.674]` | `0.380 m`, `0.103 rad` | `0.001 m`, `0.001 rad` |
| layout4 | 0 | `[2.351, -2.273, -0.223]` | `0.112 m`, `0.223 rad` | `0.707 m`, `0.003 rad` |
| layout7 | 0 | `[0.700, -2.279, 2.679]` | `0.129 m`, `0.462 rad` | `1.286 m`, `0.001 rad` |
| layout8 | 0 | `[2.724, -0.095, 1.984]` | `0.727 m`, `0.414 rad` | `0.713 m`, `0.002 rad` |
| layout9 | 0 | `[1.142, -2.331, -1.589]` | `0.560 m`, `0.018 rad` | `0.000 m`, `0.000 rad` |

Overall: `1/5`.

Interpretation:

- Correct oracle/default pose supervision is helpful: it recovers a success on layout1, while BO/planned/pre-policy variants stayed at `0/5` in the latest one-episode test.
- Full-delta direct target works better than clipped multi-step delta for the current model/training data.
- Some failures are not purely WM prediction failures:
  - layout4 and layout7 predicted poses are close to oracle, but navigation ended with large XY residuals.
  - layout9 navigation is accurate, but the predicted x-position is still outside the oracle success basin.

Next fix:

- Add an oracle-distance / target-distance stop diagnostic and report navigation-conditioned success.
- For closed-loop delta, add a convergence criterion and train on intermediate replay states rather than only initial-state RGB.
- For direct full-delta, increase pose coverage around each oracle success basin and train with object-relative augmentation so the model is less scene-memorizing.

## Follow-up: GAM/DA3 RGB encoder with robot onboard camera

Motivation:

- Use `cvlab-kaist/Geometric-Action-Model` as the manipulation-policy direction
  and reuse its physical/geometric RGB backbone for the navigation pose WM.
- Replace the pose WM RGB encoder with GAM's DA3 / Track4World encoder:
  `IMAGE_ENCODER=gam_da3`.
- Evaluate the user's requested control comparison:
  - every step inputs realtime RGB from the robot's own camera and predicts a
    robot-relative delta pose
  - compare against one-shot prediction of the full target pose

Implementation:

- GAM repo:
  - `/data/yjliu/robot/NWMM/vendor/Geometric-Action-Model`
- DA3 checkpoint:
  - `/data/yjliu/robot/NWMM/vendor/Geometric-Action-Model/checkpoints/track4world_da3.pth`
- Code:
  - `nwmm/pose_world_model.py`: added `GAMDA3ContextEncoder`
  - `scripts/train_pose_jepa.py`: added `--image-encoder gam_da3` and GAM/DA3 path options
  - `scripts/train_image_pose_jepa_close_single_door.sh`: forwards GAM env vars
- Integration notes:
  - `/data/yjliu/robot/NWMM/results/generalization/gam_integration_2026-07-20.md`

Training data and labels:

- Input logs:
  - `/data/yjliu/robot/NWMM/runs/fixed_default_pose_teacher_5scene_10ep_seed1/CloseSingleDoor/n2m_fixed_pose/bc_xfmr`
- Samples: 50 realtime RGB/context pairs, 10 per scene.
- Oracle target file:
  - `/data/yjliu/robot/NWMM/results/generalization/close_single_door_5scene_oracle_success_poses_2026-07-14.json`
- Target frame: robot-relative pose from current robot pose to the scene's
  verified oracle/default success pose.

### GAM/DA3 clipped multi-step delta

Setup:

- Encoder: `gam_da3`
- Delta clipping: `0.30 m`, `0.52 rad`
- Eval camera: `robot0_agentview_right`
- Eval: `--world_mobi_num_delta_steps 6`
- Checkpoint:
  - `/data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/gam_da3_rgb_robot_delta_oracle_default_pose_clipped_5scene50_e4_r2.pt`
- Eval root:
  - `/data/yjliu/robot/NWMM/runs/eval_gam_da3_oracle_clipped_delta6_robotcam_mixed5_e4_r2`

| Scene | Success | Final error to oracle | Refine steps |
| --- | ---: | --- | ---: |
| layout1 | 0 | `1.338 m`, `1.214 rad` | 5 |
| layout4 | 0 | `1.880 m`, `2.792 rad` | 5 |
| layout7 | 0 | `0.777 m`, `0.221 rad` | 5 |
| layout8 | 0 | `1.253 m`, `0.475 rad` | 5 |
| layout9 | 0 | `0.208 m`, `1.885 rad` | 5 |

Overall: `0/5`.

The realtime loop did execute as intended: after each refinement move, the
evaluator captured fresh robot-camera RGB and saved per-step files such as
`ep0_local_postnav_step*.png`. However, the learned delta field accumulated
error and drifted away from the oracle basin in several layouts.

### GAM/DA3 full-delta direct target

Setup:

- Encoder: `gam_da3`
- Delta clipping disabled: `DELTA_MAX_XY_STEP=0`, `DELTA_MAX_THETA_STEP=0`
- Eval camera: `robot0_agentview_right`
- Eval: `--world_mobi_num_delta_steps 1`
- Checkpoint:
  - `/data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/gam_da3_rgb_robot_delta_oracle_default_pose_full_delta_5scene50_e4_r2.pt`
- Eval root:
  - `/data/yjliu/robot/NWMM/runs/eval_gam_da3_oracle_full_delta1_robotcam_mixed5_e4_r2`

| Scene | Success | Final error to oracle | Nav residual |
| --- | ---: | --- | --- |
| layout1 | 0 | `0.948 m`, `0.221 rad` | close |
| layout4 | 0 | `1.187 m`, `1.764 rad` | close |
| layout7 | 0 | `0.355 m`, `0.841 rad` | close |
| layout8 | 0 | `1.299 m`, `0.314 rad` | close |
| layout9 | 0 | `0.027 m`, `0.699 rad` | moderate |

Overall: `0/5`.

Comparison:

| Method | Success | Mean final XY error | Mean final heading error | Mean nav residual |
| --- | ---: | ---: | ---: | ---: |
| GAM/DA3 robotcam clipped delta, 6 steps | `0/5` | `1.091 m` | `1.317 rad` | `0.985 m` |
| GAM/DA3 robotcam full target, 1 step | `0/5` | `0.763 m` | `0.768 rad` | `0.146 m` |

Result JSON:

- `/data/yjliu/robot/NWMM/results/generalization/gam_da3_robotcam_delta_vs_target_eval_2026-07-20.json`

Conclusion:

- For the current GAM/DA3 e4/r2 run, one-shot full target-pose prediction is
  better than multi-step clipped delta by oracle-distance and navigation
  residual, even though both have `0/5` task success.
- Multi-step delta is not wrong conceptually, but supervising only the initial
  state to a clipped oracle delta is not enough. It needs replay states along
  the route, remaining-delta labels from each state, and a stop/convergence
  signal.
- The actual GAM manipulation policy has not yet replaced `bc_xfmr`; these
  runs use GAM/DA3 as the navigation WM encoder and keep `bc_xfmr` for the
  final manipulation rollout.

## Follow-up: replace `bc_xfmr` manipulation rollout with LIBERO GAM

Change:

- Added `--policy_name gam_libero` to `vendor/mobipi/mobipi/eval/eval_mobipi.py`.
- Downloaded the released LIBERO GAM spatial checkpoint:
  - `/data/yjliu/robot/NWMM/vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/spatial/gam.pt`
  - `/data/yjliu/robot/NWMM/vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/spatial/config.yaml`
- Added adapter:
  - `/data/yjliu/robot/NWMM/vendor/mobipi/mobipi/utils/gam_policy_utils.py`
- Added smoke checker:
  - `/data/yjliu/robot/NWMM/scripts/check_gam_libero_policy_adapter.py`

How the adapter works:

- Reuses GAM's official `load_stage1_policy(...)` loader.
- Uses the original `bc_xfmr` robomimic config only to construct the RoboCasa
  environment and observation metadata.
- Replaces the actual manipulation rollout policy with the released LIBERO GAM
  checkpoint.
- Aliases RoboCasa camera observations:
  - `robot0_agentview_right_image` -> `agentview_image`
  - `robot0_eye_in_hand_image` -> `robot0_eye_in_hand_image`
- Converts stacked RoboCasa image history to the latest HWC RGB frame.
- Aliases RoboCasa proprio:
  - `robot0_base_to_eef_pos` -> `robot0_eef_pos`
  - `robot0_base_to_eef_quat` -> `robot0_eef_quat`
- Maps GAM's 7D action into RoboCasa's 12D action:
  - base / unused dims stay zero
  - `action[5:11] = gam_action[0:6]`
  - `action[11] = gam_action[6]`
- Buffers GAM's 8-action chunk and executes all low-level actions before the
  next GAM forward pass. The first smoke only used the first chunk action every
  step; this was fixed because it does not match GAM's rollout protocol.

Verification:

- `scripts/check_gam_libero_policy_adapter.py` loads the 14G GAM checkpoint and
  produces a valid `(12,)` RoboCasa action.
- A short simulator smoke test ran:

```bash
CUDA_VISIBLE_DEVICES=5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/yjliu/miniconda3/envs/mobipi/bin/python \
vendor/mobipi/mobipi/eval/eval_mobipi.py \
  --env_name CloseSingleDoor \
  --scene_ids 1 \
  --seed 1 \
  --num_episodes 1 \
  --fixed_pose default \
  --policy_name gam_libero \
  --gam_policy_horizon 3 \
  --log_root_dir /data/yjliu/robot/NWMM/runs/eval_gam_libero_policy_smoke \
  --world_mobi_cameras robot0_agentview_right
```

Result:

- The rollout entered the RoboCasa `CloseSingleDoor` env.
- The robot navigated to the default/oracle pose.
- The manipulation phase used the LIBERO GAM checkpoint and executed 3 env
  steps.
- The short 3-step smoke failed the task, which is expected and not an accuracy
  result.

Follow-up:

- Re-ran layout1 default/oracle pose with chunk-buffered GAM actions and
  `--gam_policy_horizon 80`.
- Tested both agentview aliases:
  - `robot0_agentview_right_image`
  - `robot0_agentview_left_image`
- Both one-episode horizon-80 runs failed.

Current limitation:

- The checkpoint is LIBERO-domain, not CloseSingleDoor-finetuned RoboCasa GAM.
- This verifies that the replacement path works; meaningful accuracy comparison
  needs RoboCasa/CloseSingleDoor GAM finetuning.
