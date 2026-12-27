# Weekly Progress Report: Delta-Pose World Model for Mobile Manipulation Generalization

Date: 2026-07-14  
Task: RoboCasa `CloseSingleDoor`  
Scenes: `layout/style = 1, 4, 7, 8, 9`  
Manipulation policy: `bc_xfmr`, seed 1

## 1. High-level goal

The central problem is not manipulation from a correct base pose, but base-pose recovery under randomized mobile-base initialization.

The intended protocol is:

1. First prove that the fixed manipulation policy can solve each scene from at least one correct/canonical pose.
2. Then train a lightweight pose-correction module that observes the current local scene and outputs a delta base pose.
3. Execute the delta policy iteratively until the robot approaches a verified successful pose.
4. Only then run the manipulation policy.

This separates two failure modes:

- manipulation-policy failure: task cannot be solved even from a good pose;
- pose-selection / mobile-base failure: manipulation policy can solve the task, but the robot starts from a bad pose.

## 2. Current manipulation policy

The current manipulation policy is not a WAM / world model and not a large VLA.

It is RoboMimic `bc_xfmr`:

| Field | Value |
| --- | --- |
| Checkpoint | `vendor/mobipi/ckpts/robocasa/bc_xfmr/04-12-CloseSingleDoor/seed_1_CloseSingleDoor_mg-300/20250413055045/models/model_epoch_1000.pth` |
| Algorithm | `algo_name = bc` |
| Policy type | image behavior cloning Transformer |
| Sequence length | 10 |
| Visual encoder | `VisualCoreLanguageConditioned` |
| Visual backbone | `ResNet18ConvFiLM`, `pretrained=false` |
| Visual pooling | `SpatialSoftmax`, 32 keypoints |
| Temporal/action model | 6-layer Transformer, embed dim 512, 8 heads |
| Action head | 5-mode GMM |
| Inputs | 3 RGB views + robot low-dim state + language conditioning |

Conclusion: since the manipulation policy is not itself a world model, it is still reasonable to use a pretrained JEPA world-model encoder as a plug-in for pose correction.

## 3. Overall pipeline

```text
random mobile pose
   ↓
capture local RGB / RGB-D context
   ↓
pose WM plug-in predicts robot-local delta pose
   ↓
navigation moves base by the predicted delta
   ↓
repeat delta prediction if using iterative mode
   ↓
run fixed manipulation policy bc_xfmr
   ↓
task success / failure
```

The latest training target is not a single global pose. It is a clipped robot-local delta:

- target frame: `robot_delta`;
- max translation per step: `0.30 m`;
- max yaw correction per step: `20°`.

This means evaluation should also be iterative. A one-step test only evaluates the first step of a multi-step correction policy.

## 4. Feasibility gate: can each scene be solved from a correct pose?

We first audited the manipulation policy at the task-defined canonical/default base pose, without learned pose selection.

Source:

`results/generalization/policy_feasibility_default_pose_10ep.json`

| Layout | Canonical/default success | Status |
| --- | ---: | --- |
| 1 | 9/10 | stable |
| 4 | 10/10 | stable |
| 7 | 9/10 | stable |
| 8 | 3/10 | exists but unstable |
| 9 | 7/10 | stable |

Interpretation:

- All five scenes pass the existence gate.
- Layout8 should be kept, because `3/10` proves a correct pose exists.
- Layout8 should be reported separately as a weak manipulation-policy scene, not interpreted the same way as layouts 1/4/7/9.

## 5. Fixed/default-pose teacher collection

We also collected paired local-RGB logs with `eval_mobipi.py --fixed_pose default`, so the same log format can train the pose WM.

Run root:

`runs/fixed_default_pose_teacher_5scene_10ep_seed1/CloseSingleDoor/n2m_fixed_pose/bc_xfmr`

| Scene | Fixed/default paired-log success | Object breakdown |
| --- | ---: | --- |
| layout1 | 9/10 | microwave door 9/10 |
| layout4 | 10/10 | microwave door 10/10 |
| layout7 | 2/10 | cabinet door 2/10 |
| layout8 | 0/10 | cabinet door 0/5, microwave door 0/5 |
| layout9 | 5/10 | microwave door 5/6, cabinet door 0/4 |

Important distinction:

- The older `eval_baseline.py` feasibility audit is the scene-existence evidence.
- The newer `eval_mobipi.py --fixed_pose default` logs are training/evaluation-format teacher logs.
- These two pathways are not perfectly equivalent; therefore layout8's `0/10` in the paired-log rerun does not invalidate the earlier `3/10` existence evidence.

Additional layout8 checks:

| Check | Result |
| --- | ---: |
| seed1 BO top-20 fixed-pose scan | 0/20 |
| seed2 default fixed-pose paired logs | 0/10 |

Conclusion: layout8 remains feasible but weak/unstable.

## 6. BO teacher logs and why they were insufficient

True BO rich logs were collected for 5 scenes:

Run:

`runs/rich_rgb_bo_5scene_1ep_b25_i25_cuda126_fixedpaths`

| Scene | Candidates | BO teacher pose | Rollout |
| --- | ---: | --- | --- |
| layout1 | 50 | `[2.657, -0.810, 1.699]` | fail |
| layout4 | 50 | `[2.399, -3.999, -0.008]` | fail |
| layout7 | 50 | `[0.817, -2.227, 3.042]` | success |
| layout8 | 50 | `[3.418, -2.524, 0.049]` | fail |
| layout9 | 50 | `[3.277, -2.650, -0.023]` | success |

BO teacher success: `2/5`.

This was not enough for a robust 5-scene teacher set. The later direction was to use verified scene-level oracle/default success poses as the teacher target, with layout8 explicitly marked weak.

## 7. Oracle-success pose JSON

Created:

`results/generalization/close_single_door_5scene_oracle_success_poses_2026-07-14.json`

| Layout | Oracle / success pose | Source | Policy status |
| --- | --- | --- | --- |
| 1 | `[0.850, -1.080, 1.571]` | fixed/default teacher logs | stable |
| 4 | `[2.340, -2.384, -0.000]` | fixed/default teacher logs | stable |
| 7 | `[0.800, -2.198, 3.142]` | fixed/default teacher logs + feasibility audit | demonstrated |
| 8 | `[2.900, -0.800, 1.571]` | feasibility audit + recovered default pose | exists but unstable |
| 9 | `[1.675, -2.500, 4.712]` | fixed/default teacher logs | stable |

This JSON is now passed to training through `--success-pose-json`, so the pose WM can train against verified scene-level success poses instead of noisy BO scores.

## 8. Model variants

### 8.1 JEPA WM encoder plug-in

Checkpoint:

- full checkpoint: `checkpoints/close_single_door_scene1/vjepa2_ac_droid_delta_pose_plugin_oracle5_weak8_e12_r2.pt`
- head-only plug-in: `checkpoints/close_single_door_scene1/vjepa2_ac_droid_delta_pose_plugin_oracle5_weak8_e12_r2_head_only.pt`

Architecture:

- pretrained encoder: `vjepa2_ac_droid`;
- encoder frozen;
- small trainable adapter / pose head predicts 8 candidate delta poses;
- target frame: `robot_delta`.

Training parameters:

| Parameter | Value |
| --- | --- |
| image encoder | `vjepa2_ac_droid` |
| pretrained model | `vjepa2_ac_droid` |
| freeze pretrained encoder | true |
| image size | 256 |
| target frame | `robot_delta` |
| num candidates | 8 |
| top-k teacher targets | 4 |
| delta max xy step | 0.30 m |
| delta max yaw step | 20° |
| score temperature | 0.05 |
| epochs | 12 |
| repeat | 2 |
| batch size | 8 |
| lr | 1e-4 |
| theta weight | 0.25 |
| latent loss weight | 0.05 |
| diversity loss weight | 0.03 |
| best pose loss weight | 1.0 |
| first pose loss weight | 1.0 |

Training metrics:

| Metric | Value |
| --- | ---: |
| final loss | 0.3817 |
| pose loss | 0.1262 |
| best pose loss | 0.0402 |
| first pose loss | 0.1699 |
| latent loss | 0.7898 |
| diversity loss | 0.1953 |

Parameter / storage size:

| Version | Saved params | Size |
| --- | ---: | ---: |
| JEPA full checkpoint | 1.318B | 5.0 GB |
| JEPA head-only plug-in | 1.06M | 4.1 MB |

The full checkpoint is large because it stores the frozen JEPA encoder. The head-only checkpoint is the intended deployable plug-in: load pretrained JEPA at runtime, then load the small pose head.

### 8.2 CNN encoder baseline

Checkpoint:

`checkpoints/close_single_door_scene1/scratch_cnn_delta_pose_plugin_oracle5_weak8_e30_r4.pt`

Architecture:

- 4-layer scratch CNN image encoder;
- no pretrained JEPA;
- same delta-pose head style and same oracle-success teacher.

Training parameters:

| Parameter | Value |
| --- | --- |
| image encoder | `scratch` |
| image size | 256 |
| target frame | `robot_delta` |
| num candidates | 8 |
| top-k teacher targets | 4 |
| delta max xy step | 0.30 m |
| delta max yaw step | 20° |
| score temperature | 0.05 |
| epochs | 30 |
| repeat | 4 |
| batch size | 16 |
| lr | 3e-4 |

Training metrics:

| Metric | Value |
| --- | ---: |
| final loss | 0.2966 |
| pose loss | 0.1087 |
| best pose loss | 0.0397 |
| first pose loss | 0.1214 |
| latent loss | 0.3890 |
| diversity loss | 0.2425 |

Parameter / storage size:

| Version | Saved params | Size |
| --- | ---: | ---: |
| CNN checkpoint | 1.19M | 4.6 MB |

## 9. Offline pose accuracy: JEPA encoder vs CNN encoder

Evaluation script:

`scripts/evaluate_pose_plugin_accuracy.py`

Result:

`results/generalization/pose_plugin_accuracy_jepa_vs_cnn_oracle5_weak8_2026-07-14.json`

Definition:

- same 55 local-RGB inputs;
- compare predicted one-step `robot_delta` with clipped oracle teacher delta;
- also report whether executing that step moves closer to the full oracle pose.

| Model | Mean delta xy error | Mean delta yaw error | Mean one-step improvement | Improved fraction |
| --- | ---: | ---: | ---: | ---: |
| JEPA WM encoder | 0.114 m | 11.9° | 0.216 m | 91% |
| CNN encoder | 0.184 m | 19.8° | 0.220 m | 80% |

Per-scene delta error:

| Scene | JEPA xy / yaw | CNN xy / yaw |
| --- | ---: | ---: |
| layout1 | 0.042 m / 4.2° | 0.077 m / 20.7° |
| layout4 | 0.049 m / 19.9° | 0.067 m / 25.0° |
| layout7 | 0.153 m / 9.4° | 0.323 m / 26.5° |
| layout8 | 0.170 m / 12.1° | 0.254 m / 16.0° |
| layout9 | 0.156 m / 13.8° | 0.200 m / 10.6° |

Interpretation:

- JEPA has clearly better pose-delta accuracy than the scratch CNN baseline.
- The largest advantage is layout7.
- Layout8 remains weak, but JEPA is still more accurate than CNN.

## 10. Simulator task success

### 10.1 One-step delta evaluation

Both models were evaluated with exactly one predicted delta step before running manipulation.

JEPA run:

`runs/task_success_jepa_delta_plugin_oracle5_weak8_5scene_1ep`

CNN run:

`runs/task_success_cnn_delta_plugin_oracle5_weak8_5scene_1ep`

| Scene | JEPA one-step success | CNN one-step success |
| --- | ---: | ---: |
| layout1 | 0/1 | 0/1 |
| layout4 | 0/1 | 0/1 |
| layout7 | 0/1 | 0/1 |
| layout8 | 0/1 | 0/1 |
| layout9 | 0/1 | 0/1 |
| Total | 0/5 | 0/5 |

Diagnosis:

- Navigation reached the predicted pose accurately.
- Failure was not due to navigation execution.
- The predicted one-step pose was still far from the full oracle pose in most scenes because training intentionally clips the target to `0.30 m / 20°` per step.

Example one-step JEPA distances to oracle:

| Scene | Predicted pose | Oracle pose | xy error | yaw error |
| --- | --- | --- | ---: | ---: |
| layout1 | `[0.611, -3.145, 1.393]` | `[0.850, -1.080, 1.571]` | 2.08 m | 10.2° |
| layout4 | `[1.462, -4.558, 1.142]` | `[2.340, -2.384, -0.000]` | 2.34 m | 65.5° |
| layout7 | `[1.259, -3.557, 1.751]` | `[0.800, -2.198, 3.142]` | 1.44 m | 79.7° |
| layout8 | `[1.931, -2.794, 0.873]` | `[2.900, -0.800, 1.571]` | 2.22 m | 40.0° |
| layout9 | `[1.432, -2.146, -1.470]` | `[1.675, -2.500, 4.712]` | 0.43 m | 5.8° |

### 10.2 Multi-step delta evaluation

After observing that one-step eval was unfair for a clipped-delta policy, the evaluator was updated with:

`--world_mobi_num_delta_steps`

This repeats:

```text
capture local RGB/RGB-D → predict delta → navigate
```

for the requested number of steps before manipulation.

Code change:

`vendor/mobipi/mobipi/eval/eval_mobipi.py`

Partial diagnostic run:

`runs/task_success_jepa_delta_plugin_oracle5_weak8_5scene_1ep_steps8`

Observed before stopping:

| Scene | Status | Diagnostic |
| --- | --- | --- |
| layout1 | 0/1 | xy moved close to oracle, but yaw overshot |
| layout4 | 0/1 | xy moved close to oracle, but yaw remained ~78° off |
| layout7 | started, not completed | run stopped for report preparation |

Key insight:

- Multi-step delta execution is the correct evaluation protocol.
- The model does learn a useful xy correction direction.
- The main remaining issue is yaw stability / yaw over-correction during iterative application.

## 11. Representative scene and result artifacts

### Fixed/default teacher visual artifacts

| Scene | Local RGB | Progress/topdown PDF | Rollout video |
| --- | --- | --- | --- |
| layout1 | `runs/fixed_default_pose_teacher_5scene_10ep_seed1/CloseSingleDoor/n2m_fixed_pose/bc_xfmr/layout1_style1_seed1/ep0_local_realtime.png` | `.../layout1_style1_seed1/ep0_progress.pdf` | `.../layout1_style1_seed1/CloseSingleDoor_epoch_ep0_rollout_s.mp4` |
| layout4 | `.../layout4_style4_seed1/ep0_local_realtime.png` | `.../layout4_style4_seed1/ep0_progress.pdf` | `.../layout4_style4_seed1/CloseSingleDoor_epoch_ep0_rollout_s.mp4` |
| layout7 | `.../layout7_style7_seed1/ep0_local_realtime.png` | `.../layout7_style7_seed1/ep0_progress.pdf` | `.../layout7_style7_seed1/CloseSingleDoor_epoch_ep0_rollout_s.mp4` |
| layout8 | `.../layout8_style8_seed1/ep0_local_realtime.png` | `.../layout8_style8_seed1/ep0_progress.pdf` | `.../layout8_style8_seed1/CloseSingleDoor_epoch_ep0_rollout_f.mp4` |
| layout9 | `.../layout9_style9_seed1/ep0_local_realtime.png` | `.../layout9_style9_seed1/ep0_progress.pdf` | `.../layout9_style9_seed1/CloseSingleDoor_epoch_ep0_rollout_s.mp4` |

### JEPA one-step eval artifacts

| Scene | Local RGB | Topdown PDF | Rollout video |
| --- | --- | --- | --- |
| layout1 | `runs/task_success_jepa_delta_plugin_oracle5_weak8_5scene_1ep/CloseSingleDoor/world_mobi_v3wm_realtime/bc_xfmr/layout1_style1_seed1/ep0_local_realtime.png` | `.../layout1_style1_seed1/ep0_topdown_scores_f.pdf` | `.../layout1_style1_seed1/CloseSingleDoor_epoch_ep0_rollout_f.mp4` |
| layout4 | `.../layout4_style4_seed1/ep0_local_realtime.png` | `.../layout4_style4_seed1/ep0_topdown_scores_f.pdf` | `.../layout4_style4_seed1/CloseSingleDoor_epoch_ep0_rollout_f.mp4` |
| layout7 | `.../layout7_style7_seed1/ep0_local_realtime.png` | `.../layout7_style7_seed1/ep0_topdown_scores_f.pdf` | `.../layout7_style7_seed1/CloseSingleDoor_epoch_ep0_rollout_f.mp4` |
| layout8 | `.../layout8_style8_seed1/ep0_local_realtime.png` | `.../layout8_style8_seed1/ep0_topdown_scores_f.pdf` | `.../layout8_style8_seed1/CloseSingleDoor_epoch_ep0_rollout_f.mp4` |
| layout9 | `.../layout9_style9_seed1/ep0_local_realtime.png` | `.../layout9_style9_seed1/ep0_topdown_scores_f.pdf` | `.../layout9_style9_seed1/CloseSingleDoor_epoch_ep0_rollout_f.mp4` |

For slides, good figures to show are:

1. five-scene local RGB panel;
2. oracle/default pose vs random initial pose topdown;
3. one-step predicted delta topdown;
4. multi-step trajectory showing xy convergence and yaw drift.

## 12. Step-by-step optimization path this week

1. Read and audited the previous 5-scene RGB JEPA vs scratch report.
2. Identified that scene generalization must be gated by manipulation-policy feasibility.
3. Ran/used canonical/default-pose feasibility audit:
   - all five scenes have at least one successful pose;
   - layout8 is feasible but weak.
4. Fixed paired logging and target-frame plumbing:
   - saved `world_mobi_context_pose`;
   - added `target_frame=robot_delta`;
   - converted global poses to robot-local delta targets.
5. Diagnosed BO teacher instability:
   - true BO rich logs only gave 2/5 successful teacher labels;
   - layout9 single success was not robust under repeated fixed-pose checks;
   - layout8 remained weak.
6. Collected more fixed/default teacher logs in paired format.
7. Created scene-level oracle-success pose JSON and connected it through `--success-pose-json`.
8. Switched from direct global pose regression to clipped stepwise delta-pose training.
9. Trained two plug-in models:
   - JEPA WM encoder + small head;
   - scratch CNN encoder baseline.
10. Exported head-only JEPA plug-in to reduce deployable checkpoint from 5GB to 4.1MB.
11. Added offline pose accuracy evaluator.
12. Showed JEPA improves delta-pose accuracy over CNN.
13. Ran simulator one-step success tests and diagnosed that one-step eval is insufficient.
14. Added iterative delta-step evaluation support.
15. Partial multi-step eval showed xy convergence but yaw drift/over-correction.

## 13. Current takeaways

1. The task formulation is now clearer:
   - the manipulation policy is fixed;
   - the learned module should only solve mobile-base pose correction.
2. All five scenes are valid for the feasibility gate.
3. Layout8 should stay in the benchmark but be labeled weak/unstable.
4. JEPA WM features are better than a scratch CNN for offline delta-pose accuracy.
5. End-to-end success is still blocked by iterative pose execution details, especially yaw.
6. The next model/eval iteration should focus on stable multi-step convergence, not just one-step loss.

## 14. Recommended next steps

1. Add an evaluation stopping criterion:
   - stop when predicted delta norm is small;
   - or stop when current pose is within a threshold of the oracle/default pose during debugging.
2. Stabilize yaw:
   - reduce yaw step from 20° to 10°;
   - increase theta loss weight;
   - optionally train separate xy and yaw heads;
   - add yaw damping at inference.
3. Train with multi-step rollout augmentation:
   - simulate intermediate poses along the oracle path;
   - train the model on multiple states along the correction trajectory, not only the first random pose.
4. Report metrics separately:
   - oracle/default manipulation success;
   - one-step pose accuracy;
   - multi-step pose convergence;
   - final manipulation success.
5. For layout8:
   - keep it as `exists_but_unstable`;
   - report mobilization efficiency conditioned on canonical feasibility;
   - avoid over-claiming failures as pure pose-selection errors.

## 15. Key files

Training:

- `scripts/train_pose_jepa.py`
- `scripts/train_delta_pose_wm_close_single_door.sh`

Evaluation:

- `scripts/evaluate_pose_plugin_accuracy.py`
- `vendor/mobipi/mobipi/eval/eval_mobipi.py`

Checkpoints:

- `checkpoints/close_single_door_scene1/vjepa2_ac_droid_delta_pose_plugin_oracle5_weak8_e12_r2_head_only.pt`
- `checkpoints/close_single_door_scene1/scratch_cnn_delta_pose_plugin_oracle5_weak8_e30_r4.pt`

Result JSONs:

- `results/generalization/policy_feasibility_default_pose_10ep.json`
- `results/generalization/close_single_door_5scene_oracle_success_poses_2026-07-14.json`
- `results/generalization/pose_plugin_accuracy_jepa_vs_cnn_oracle5_weak8_2026-07-14.json`

