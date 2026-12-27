# GAM RoboCasa CloseSingleDoor Finetune

## Authoritative Current Status (2026-07-21)

This section supersedes conflicting numbers and conclusions in the historical
experiment log below it.

Teacher-report package for the LIBERO pose experiments:

```text
docs/gam_libero_pose_teacher_report.md
docs/figures/gam_libero_report/
scripts/visualize_gam_libero_pose_report.py
```

It contains simulator-rendered task scenes, bird-view pose settings, multiple
initial poses, successful and failed fresh-RGB refinement sequences, model
size/pipeline diagrams, and the heldout-task/cross-suite result summary.

### Collision audit update (2026-07-21)

The original pose datasets used contact-only collision checks. Because LIBERO's
teleported Panda root and some fixtures are world-welded/static, MuJoCo can
omit their contacts even when the robot pedestal or link geometry penetrates a
table. Those old pose results and figures are withdrawn from the authoritative
accuracy record.

The runtime now requires both `data.contact` and explicit
`mujoco.mj_geomDistance` checks (0.1 mm tolerance), and the evaluator/visualizer
reject colliding initial poses and endpoints. The old multi-suite manifest had
1,602/4,640 geometrically invalid samples; the old `libero_90` 45-sample set
had 36/45 invalid samples. Unsafe canonical target tasks are also excluded,
because filtering only initial poses cannot make an unreachable target safe.
The historical tables below are retained for provenance only; they are not
comparable with, and must not replace, the collision-clean results in the
authoritative section above.

The current collision-clean checkpoint and result artifacts are:

```text
checkpoints/gam_delta_pose/libero_multisuite_robotview_wrist_pose_clean_targets_xy50_yaw90_gate.pt
data/gam_delta_pose/libero_multisuite_robotview_wrist_pose_clean_targets_2p991
data/gam_delta_pose/libero90_unseen_suite_robotview_wrist_pose_safe_targets_25
```

Only the collision-clean results below should be used for reporting. The
reusable audit and filter entrypoints are:

```text
scripts/audit_gam_delta_pose_collisions.py
scripts/filter_gam_delta_pose_collision_free.py
```

### End-to-end method

The current system has two separate control stages:

1. Navigation / base-pose adjustment uses the robot's onboard RGB at every
   step. The navigation ablation compares repeated robot-relative SE(2)
   delta-pose prediction against one-shot direct target-pose prediction. A
   delta target is supervised from each replay state to the remaining target,
   not by assigning the same final global pose to every step.
2. Manipulation starts after navigation has stopped. GAM consumes fresh
   left-agent, right-agent, and wrist RGB plus base-relative EEF proprio at
   every environment step and predicts a 16-action canonical 7D chunk. The
   strict realtime protocol executes one low-level action, reads new RGB, and
   replans.

The manipulation experiments use the released GAM/DA3 pretrained checkpoint,
not the gated DINOv3 `jepa_wm_droid` path. DINOv3 is therefore not required for
the current GAM accuracy experiments.

### Correct data contract

Source:

```text
vendor/mobipi/data/v0.1/single_stage/kitchen_doors/CloseSingleDoor/mg/2024-05-04-22-34-56/demo_im128_fixview.hdf5
```

Converted dataset:

```text
data/gam_robocasa/CloseSingleDoor/close_single_door_gam.hdf5
```

The 300 demonstrations contain two physical targets:

| target | demos | train layouts 0/2/3/5 | holdout layout 6 |
| --- | ---: | ---: | ---: |
| cabinet | 154 | 141 | 13 |
| microwave | 146 | 127 | 19 |
| total | 300 | 268 | 32 |

The converter now preserves each demo's real language:

```text
close the cabinet door
close the microwave door
```

It no longer overwrites microwave demonstrations with a cabinet prompt.
Canonical arm supervision is exactly source `actions[:, :7]`; the converter
asserts exact equality. RGB keys are left agent, right agent, and wrist.
Proprio is `robot0_base_to_eef_pos/quat`, not world-frame `robot0_eef_*`.

Generate or refresh the dataset and scene-disjoint masks:

```bash
/home/yjliu/miniconda3/envs/mobipi/bin/python \
  scripts/prepare_gam_robocasa_close_single_door.py
```

The active mixed statistics directory and key are:

```text
data/gam_robocasa/CloseSingleDoor/_stats_close_single_door_train_without_layout_6
robocasa_close_single_door_train_without_layout_6_canonical7
```

### Fixed runtime contracts

- RoboCasa action layout is arm `action[0:6]`, gripper `action[6]`,
  stationary base/torso `action[7:11]`, and arm mode `action[11] = -1`.
- Live proprio always prefers base-relative EEF fields.
- `start_episode(lang=env._ep_lang_str)` replaces the CLI fallback prompt with
  the actual target. A layout-1 trace records `close the microwave door`.
- The default adapter executes one action per RGB observation:
  `GAM_ROBOCASA_MAX_LOW_LEVEL_ACTIONS=1`.
- Frozen-predictor checkpoints train and execute `direct`; an adapted
  predictor/refinement model trains and executes `refine`.
- Evaluation refreshes repaired action/proprio statistics and can select an
  explicit HDF5 mask.
- Training logs now average L1, MSE, and relative-accuracy metrics over the
  same reporting window.

Every rollout NPZ now records canonical/normalized/env actions, world and
base-relative EEF traces, history commits, the actual task prompt, and the
first three RGB inputs.

### Best current checkpoint

The best current model is mixed cabinet+microwave, language-conditioned,
scene-disjoint, frozen pretrained predictor, direct action branch:

```text
runs/gam_robocasa_mixed_clean_scene_split_1k/robot-20260721-030112/checkpoints/0001000.pt
```

Holdout layout-6 metrics:

| step | normalized L1 | raw L1 | normalized R2 | first-action R2 |
| ---: | ---: | ---: | ---: | ---: |
| 250 | 0.2306 | 0.1444 | 0.018 | -0.016 |
| 500 | 0.2027 | 0.1244 | 0.202 | 0.183 |
| 750 | 0.1924 | 0.1183 | 0.271 | 0.265 |
| 1000 | **0.1891** | **0.1151** | **0.282** | **0.277** |

Do not use only the combined R2 for model selection. It includes easy
between-category variance and hides cabinet failures. Step-1000 category
metrics are:

| holdout target | normalized L1 | normalized R2 | first-action R2 |
| --- | ---: | ---: | ---: |
| cabinet | 0.1993 | -0.192 | -0.169 |
| microwave | 0.1893 | 0.252 | 0.240 |

Cabinet first-action x has R2 `-0.948`; its predicted normalized mean
`-0.214` is much smaller than target `-0.398`. This matches the observed
underpowered approach and missed contact.

### Simulator results and failure diagnosis

Strict realtime RGB, layout 1 / microwave, canonical navigation pose:

```text
runs/eval_gam_mixed1k_layout1_h400
success: 0/1
```

The interface is correct:

- actual prompt: `close the microwave door`
- 400 fresh policy inputs and 400 actions
- 399 history commits, all equal to one executed action
- no normalized action saturation
- correct base-relative initial EEF `[0.249, 0.004, 0.600]`

The failure occurs before contact. EEF z rises from `0.600` to `0.836` and
reaches `0.906`; the arm moves away after entering unseen visual states.
Initial proprio is close to the demonstrations, so the canonical navigation
pose is not the root cause.

The same best checkpoint also failed on training layout 2 / cabinet:

```text
runs/eval_gam_mixed1k_layout2_h400
success: 0/1
```

This is not only an unseen-scene problem. Layout 2 is represented in the
training demonstrations, the navigation residual is about 1 mm, and the live
prompt is `close the cabinet door`. Nevertheless EEF z rises from `0.601` to
`0.954` before effective contact. The one-step behavior-cloning policy
accumulates error and leaves the demonstration state distribution even in a
known layout.

An optional ACT-style temporal ensemble was added:

```bash
export GAM_ROBOCASA_TEMPORAL_ENSEMBLE=1
export GAM_ROBOCASA_TEMPORAL_ENSEMBLE_DECAY=0.05
```

It still reads new RGB every step and averages all overlapping chunk
predictions for the current step. The implementation passed a simulator smoke:
ensemble sizes were `[1, 2, 3]` and history commits remained `[1, 1]`.
It reduced action-difference standard deviation by roughly 3x but layout-1
success remained `0/1`:

```text
runs/eval_gam_mixed1k_layout1_h400_temporal
```

Therefore smoothing is useful as an execution option but is not an accuracy
fix.

### Predictor-unfreeze diagnostic

A 250-step low-memory run unfroze the 210M GAM predictor and trained the
`refine` path:

```text
runs/gam_robocasa_mixed_predictor_unfreeze_250/robot-20260721-040610/checkpoints/0000250.pt
```

It fit in 24 GB but regressed:

| model | combined R2 | first-action R2 | cabinet R2 |
| --- | ---: | ---: | ---: |
| frozen direct step-1000 | **0.282** | **0.277** | **-0.192** |
| unfrozen refine step-250 | 0.105 | 0.088 | -0.408 |

This short refine run must not replace the direct checkpoint. The result shows
that merely unfreezing the predictor for a small number of updates does not
repair cabinet generalization.

### Current operation

Train the current mixed direct baseline:

```bash
CUDA_VISIBLE_DEVICES=7 \
GAM_ROBOCASA_RESULTS_DIR=$PWD/runs/gam_robocasa_mixed_clean_scene_split_1k \
GAM_ROBOCASA_MAX_STEPS=1000 \
  bash scripts/train_gam_robocasa_close_single_door_short.sh
```

Evaluate the combined holdout:

```bash
CUDA_VISIBLE_DEVICES=7 \
GAM_ROBOCASA_EVAL_ACTION_SOURCE=direct \
  scripts/eval_gam_robocasa_recovery_checkpoint.sh \
  runs/gam_robocasa_mixed_clean_scene_split_1k/robot-20260721-030112/checkpoints/0001000.pt
```

Evaluate category-specific holdouts:

```bash
CUDA_VISIBLE_DEVICES=7 \
GAM_ROBOCASA_EVAL_ACTION_SOURCE=direct \
GAM_ROBOCASA_EVAL_MASK_KEY=cabinet_eval_layout_6 \
  scripts/eval_gam_robocasa_recovery_checkpoint.sh CHECKPOINT RESULTS_DIR

CUDA_VISIBLE_DEVICES=7 \
GAM_ROBOCASA_EVAL_ACTION_SOURCE=direct \
GAM_ROBOCASA_EVAL_MASK_KEY=microwave_eval_layout_6 \
  scripts/eval_gam_robocasa_recovery_checkpoint.sh CHECKPOINT RESULTS_DIR
```

The recovery script now accepts:

```text
GAM_ROBOCASA_EVAL_EVERY
GAM_ROBOCASA_CKPT_EVERY
GAM_ROBOCASA_GRAD_ACCUM_STEPS
GAM_ROBOCASA_UNFREEZE_PREDICTOR
GAM_ROBOCASA_ACTION_ONLY_LOW_MEMORY
```

### Accuracy status and next priority

Accuracy is **not solved**: the best GAM checkpoint is still `0/1` on the
tested full realtime layout-1 rollout, while the historical `bc_xfmr`
baseline succeeds on this environment.

The next accuracy run should:

1. keep the mixed per-demo language and scene-disjoint split;
2. report cabinet and microwave class-conditional metrics at every checkpoint;
3. train direct and refine losses together during a longer predictor
   adaptation instead of switching abruptly from direct-only to refine-only;
4. add closed-loop recovery data with perturbed EEF states and use DAgger-style
   relabeling; offline demonstration-only L1 is not sufficient for recovery;
5. oversample contact/door-motion phases or add phase-balanced loss so long
   approach trajectories do not dominate;
6. add depth/geometry targets if reproducing the paper-style GAM setting;
7. gate expensive simulator rollouts on positive class-conditional
   first-action R2, especially cabinet x/roll/yaw;
8. compare against `bc_xfmr` on identical seeds and canonical poses.

The remaining problem is closed-loop imitation and recovery, including
cross-scene generalization. It is not an unresolved action sign, camera
orientation, prompt, or coordinate-frame interface bug.

### Multi-suite GAM robot-camera pose generalization

The latest pose-only experiment uses the GAM visual backbone and pose head on
four LIBERO suites (`libero_spatial`, `libero_object`, `libero_goal`, and
`libero_10`). The pose head receives the two robot-mounted RGB streams
`robot0_robotview` and `robot0_eye_in_hand`, plus canonical EEF proprio and a
T5 task-language feature. Even task IDs (`0,2,4,6,8`) are used for training,
and odd task IDs (`1,3,5,7,9`) are held out as task-level generalization.
The heldout test contains 800 samples; the seen-task test contains 400.

Checkpoint:

```text
checkpoints/gam_delta_pose/libero_multisuite_robotview_wrist_gaminput_xy50_yaw90_gate.pt
```

For the one-step offline evaluation, the initial error is the sampled
robot-frame delta to the default pose, and the final error is the residual
after applying the predicted delta. Results are:

| split | initial XY | final XY | initial yaw | final yaw | XY improved | yaw improved | <=5 cm / 10 deg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| seen task (400) | 32.22 cm | **3.51 cm** | 44.59 deg | **1.78 deg** | 99.5% | 97.8% | 80.3% |
| heldout task (800) | 32.21 cm | **4.98 cm** | 43.72 deg | **2.64 deg** | 99.0% | 95.8% | **61.3%** |
| all test (1200) | 32.22 cm | 4.49 cm | 44.01 deg | 2.35 deg | 99.2% | 96.4% | 67.6% |

Heldout-task relaxed success at `<=10 cm / 20 deg` is 94.4%. By suite, the
heldout strict success rates are `libero_spatial=81.0%`, `libero_goal=74.5%`,
`libero_object=61.0%`, and `libero_10=28.5%`. Thus the current head improves
pose substantially on unseen tasks, but generalization is uneven and is much
weaker on `libero_10`.

These are one-step offline metrics, not downstream manipulation success and
not yet a fresh-RGB closed-loop result. The next check is an adaptive
simulator evaluation on the same heldout tasks, using a new pair of robot RGB
observations after every accepted correction and reporting the initial/final
error by task and suite.

The first fresh-RGB closed-loop check used five test samples from each of the
20 heldout tasks (100 samples total). The evaluator applies the predicted
robot-frame delta, renders a new pair of robot RGB images after every accepted
correction, and uses the learned continue gate with at most six corrections.
Results:

| protocol | samples | initial XY | final XY | initial yaw | final yaw | XY improved | yaw improved | <=5 cm / 10 deg | <=10 cm / 20 deg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| heldout task, fresh RGB adaptive | 100 | 32.61 cm | **2.92 cm** | 41.86 deg | **1.57 deg** | 99% | 97% | **84%** | **100%** |

One reconstructed initial pose had contact, while every accepted correction
endpoint was collision-free. The mean number of corrections was 4.06; 52
trajectories stopped by the learned gate and 48 reached the maximum of six
corrections. By suite, strict success was `libero_spatial 100%`, `libero_goal
100%`, `libero_object 84%`, and `libero_10 52%`. The
`libero_10` weakness is consistent with the one-step results, but even there
all sampled heldout trajectories reached the relaxed `10 cm / 20 deg` target.

Artifact:

```text
results/gam_delta_pose_multisuite_robotview_wrist_heldout_adaptive_5pertask.jsonl
results/gam_delta_pose_multisuite_robotview_wrist_heldout_adaptive_5pertask.metrics.json
```

Reproduce the heldout-task subset with:

```bash
CUDA_VISIBLE_DEVICES=GPU_ID MUJOCO_EGL_DEVICE_ID=GPU_ID \
  /home/yjliu/miniconda3/envs/mobipi/bin/python \
  scripts/eval_gam_delta_pose_adaptive_sim.py \
  --checkpoint checkpoints/gam_delta_pose/libero_multisuite_robotview_wrist_gaminput_xy50_yaw90_gate.pt \
  --data-dir data/gam_delta_pose/libero_multisuite_robotview_wrist_xy50_yaw90_4p64k \
  --split test --generalization-split heldout_task --samples-per-task 5 \
  --max-refines 6 --min-refines 1 --gate-threshold 0.5 \
  --output results/gam_delta_pose_multisuite_robotview_wrist_heldout_adaptive_5pertask.jsonl \
  --render-gpu-device-id GPU_ID
```

The adaptive evaluator now accepts `--generalization-split seen_task|heldout_task`
and reports initial error, final error, and per-sample improvement fractions in
its metrics JSON. This establishes pose-only generalization on unseen tasks;
manipulation handoff and downstream task success remain separate experiments.
The 100-sample result is a small-sample estimate; repeated simulator launches
can vary near the strict 5 cm boundary, so the saved JSON/JSONL is the
authoritative run for comparisons.

### Strict cross-suite pose generalization

The preceding heldout-task split still trains on every evaluated suite. A
stricter test therefore evaluates the same frozen two-camera checkpoint on
`libero_90`, which is completely absent from the training manifest. Nine task
IDs distributed across the suite (`0,10,...,80`) are sampled at five
collision-free poses each within 0.5 m and +/-90 degrees. No `libero_90` image,
task, proprio sample, or pose label is used for training or model selection.

Fresh-RGB adaptive results on these 45 unseen-suite samples are:

| stage | mean XY | mean yaw | <=5 cm / 10 deg | <=10 cm / 20 deg |
| --- | ---: | ---: | ---: | ---: |
| initial pose | 31.29 cm | 46.57 deg | 0.0% | 2.2% |
| after first correction | 8.24 cm | 3.61 deg | 28.9% | 71.1% |
| adaptive final | **7.02 cm** | **1.82 deg** | **37.8%** | **77.8%** |

XY and yaw improve on 97.8% of the samples. All initial poses and all accepted
correction endpoints are collision-free. However, cross-suite performance is
substantially weaker than the 84% strict heldout-task result within the four
training suites. Forty of 45 trajectories reach the six-correction limit and
only five stop through the learned gate. Thus the first correction transfers,
especially for yaw, but the learned gate and repeated near-target correction
are poorly calibrated on the unseen suite.

The weakness is task-dependent. Task 20 improves from 29.77 cm to 1.12 cm and
task 40 from 34.62 cm to 2.12 cm, while task 50 ends at 10.83 cm and task 60
at 16.39 cm. Task 60 becomes worse after its first correction endpoint
(13.60 cm to 16.39 cm), showing that more iterations are not uniformly safe
under cross-suite shift.

Artifacts:

```text
data/gam_delta_pose/libero90_unseen_suite_robotview_wrist_xy50_yaw90_45
results/gam_delta_pose_libero90_unseen_suite_adaptive_5pertask.jsonl
results/gam_delta_pose_libero90_unseen_suite_adaptive_5pertask.metrics.json
```

The next pose-only priority is leave-one-suite-out training/evaluation or
adding a calibrated OOD stop rule. Simulator manipulation should remain gated
at 5 cm / 10 degrees; the adaptive controller must not invoke manipulation
merely because it exhausted six corrections.

### Released GAM checkpoint native validation

The released `spatial/gam.pt` checkpoint was evaluated in its native LIBERO
environment before doing more RoboCasa diagnosis. LIBERO is installed from
the upstream repository at commit `8f1084e`, while its required
`robosuite==1.4.1` and small dependencies are isolated under
`vendor/Geometric-Action-Model/.gam_eval_deps`; the existing `mobipi`
environment's RoboSuite 1.5 installation is left untouched.

The native protocol uses the checkpoint's own `libero_noop_spatial`
normalization, two RGB views, T5 task text, axis-angle proprio, base-frame
actions, the refined GAM branch, 20 Hz control, and live observation after
each predicted 8-action chunk. Results on the first official init state of
each spatial task were:

| task | success | steps |
| ---: | ---: | ---: |
| 0 | 1/1 | 78 |
| 1 | 1/1 | 105 |
| 2 | 1/1 | 97 |
| 3 | 1/1 | 84 |
| 4 | 1/1 | 127 |
| 5 | 1/1 | 96 |
| 6 | 1/1 | 102 |
| 7 | 1/1 | 115 |
| 8 | 1/1 | 93 |
| 9 | 1/1 | 111 |
| overall | **10/10** | - |

Task 2, `pick up the black bowl from table center and place it on the plate`,
was additionally tested on five official init states and scored **5/5**, with
episode lengths `97, 96, 94, 95, 98`. These are small-sample validation runs,
not a reproduction of the paper's full benchmark accuracy.

Artifacts:

```text
vendor/Geometric-Action-Model/results/eval_libero_native_hf_spatial/all10_tasks_1trial
vendor/Geometric-Action-Model/results/eval_libero_native_hf_spatial/task2_table_center_5trials
```

Run all spatial tasks with one trial each:

```bash
bash scripts/eval_gam_hf_libero_spatial.sh
```

Run selected tasks or more trials:

```bash
GAM_LIBERO_TASK_IDS=2 GAM_LIBERO_TRIALS=5 \
GAM_LIBERO_RUN_NAME=task2_5trials \
  bash scripts/eval_gam_hf_libero_spatial.sh
```

This result establishes that the downloaded GAM checkpoint, its refined
action path, normalizers, language encoder, and local simulator integration
are healthy in the source domain. It also sharpens the RoboCasa conclusion:
the current `0/1` CloseSingleDoor result is a cross-simulator adaptation and
closed-loop recovery problem, not a corrupt or intrinsically nonfunctional
released checkpoint.

### Random collision-free base-pose evaluation

The same released spatial checkpoint was then evaluated without canonical
base alignment. LIBERO uses a fixed-base Panda, so this test teleports the
robot root body once after loading each official init state and before the
manipulation rollout. It is not a mobile-base navigation rollout. The policy
still receives the resulting live external and wrist RGB plus proprio at
every policy call.

For each episode, XY is sampled uniformly by area in a 1 m disk around the
default robot base and yaw is sampled uniformly in `[-180, 180]` degrees.
MuJoCo is forwarded after each candidate pose, and any candidate with a
contact between any robot-subtree geom and a non-robot geom is rejected. No
reachability or target-visibility filter is applied, as requested.

The 10 spatial tasks were run for five official init states each:

| protocol | tasks | trials/task | success |
| --- | ---: | ---: | ---: |
| canonical/default base | 10 | 1 | **10/10 (100%)** |
| random collision-free base, 1 m/full yaw | 10 | 5 | **0/50 (0%)** |

Every individual task scored `0/5`. All 50 traces contain a validated
collision-free pose. The accepted displacement range was `0.231-0.999 m`
(mean `0.662 m`), yaw covered `-177.5` to `173.0` degrees, and collision
rejection needed 1.16 samples on average (maximum 3).

Artifacts:

```text
vendor/Geometric-Action-Model/results/eval_libero_native_hf_spatial/all10_random_base_1m_5trials
```

Reproduce the experiment:

```bash
GAM_LIBERO_TRIALS=5 \
GAM_LIBERO_RANDOM_BASE_RADIUS=1.0 \
GAM_LIBERO_RANDOM_BASE_YAW_DEGREES=180 \
GAM_LIBERO_RANDOM_BASE_SEED=20260721 \
GAM_LIBERO_RUN_NAME=all10_random_base_1m_5trials \
  bash scripts/eval_gam_hf_libero_spatial.sh
```

The released manipulation policy therefore does not generalize directly over
the requested 1 m/full-yaw base distribution. This experiment includes many
unreachable poses by design, but failure is not limited to extreme samples:
for example, task 7 also failed at `dx=-0.312 m`, `dy=-0.018 m`, and
`yaw=-2.2` degrees. A navigation/pose-adjustment stage must first return the
robot to a much smaller canonical manipulation basin. Radius-only, yaw-only,
and progressively smaller joint perturbation sweeps are needed to measure
that basin rather than treating the broad 0% result as its exact boundary.

### Manipulation-entry pose basin

A follow-up collision-free sweep separated translation and yaw on task 2,
the stable table-center bowl task. Five official init states were evaluated
per condition with the same checkpoint and rollout protocol:

| task-2 perturbation | success |
| --- | ---: |
| XY-only, radius 0.1 m | **5/5 (100%)** |
| XY-only, radius 0.2 m | **4/5 (80%)** |
| XY-only, radius 0.3 m | **3/5 (60%)** |
| yaw-only, +/-10 degrees | **5/5 (100%)** |
| yaw-only, +/-20 degrees | **5/5 (100%)** |
| yaw-only, +/-45 degrees | **2/5 (40%)** |

Translation robustness is direction-dependent: at roughly 12 cm, one
direction failed while another succeeded. Yaw remained reliable through the
sampled +/-20-degree range, then degraded sharply in the +/-45-degree run.
These are five-trial boundary probes, not precise population estimates.

The candidate handoff tolerance `XY <= 0.1 m, |yaw| <= 20 degrees` was then
applied jointly to all 10 spatial tasks with one init state each. It scored
**8/10**. Tasks 4 and 9 failed; both operate around the wooden cabinet and
have tighter reachability/occlusion constraints. Their sampled errors were
about `8.3 cm / 10.0 degrees` and `7.8 cm / 11.7 degrees`, respectively.

Those two difficult tasks were rerun for five trials each with the stricter
joint tolerance `XY <= 0.05 m, |yaw| <= 10 degrees` and scored **10/10**:

| strict condition | task 4 | task 9 | total |
| --- | ---: | ---: | ---: |
| XY <= 5 cm, yaw <= 10 degrees | 5/5 | 5/5 | **10/10** |

A separate same-seed cross-task run then applied this strict tolerance to all
10 spatial tasks and scored **10/10** (one init state per task). Thus the
strict threshold has both broad task coverage and extra five-trial evidence
on the two cabinet-sensitive tasks; it is still a small-sample handoff
validation rather than a full benchmark estimate.

Current navigation-to-manipulation stopping rule:

- Use **5 cm translation error and 10 degrees yaw error** as the general,
  conservative handoff threshold.
- A task-aware controller may relax this to about **10 cm / 20 degrees** for
  open tabletop pick-place, but not for cabinet-constrained tasks.
- Collision-free alone is insufficient. Navigation must also satisfy the
  manipulation pose tolerance before invoking GAM.

Sweep artifacts are under:

```text
vendor/Geometric-Action-Model/results/eval_libero_native_hf_spatial/task2_pose_sweep_*
vendor/Geometric-Action-Model/results/eval_libero_native_hf_spatial/all10_combined_xy0.1m_yaw20deg_1trial
vendor/Geometric-Action-Model/results/eval_libero_native_hf_spatial/tasks4_9_combined_xy0.05m_yaw10deg_5trials
vendor/Geometric-Action-Model/results/eval_libero_native_hf_spatial/all10_combined_xy0.05m_yaw10deg_1trial
```

The reusable task-2 sweep entrypoint is:

```bash
bash scripts/eval_gam_hf_libero_pose_sweep.sh
```

## Historical Experiment Log

The sections below preserve the investigation history. Earlier split counts,
fixed-prompt assumptions, and intermediate root-cause claims are not the
current source of truth.

## Current Finding

The public GAM README releases LIBERO / LIBERO-Plus configs and checkpoints. The `CloseSingleDoor=100%` number is from the paper's RoboCasa-Kitchen appendix, where GAM is further trained from the base pretraining checkpoint using RoboCasa-Kitchen 3-view observations, chunk size 16, 300 successful demos per task, and re-extracted depth.

## Local Bridge

Use the local Mobipi CloseSingleDoor 300-demo HDF5:

```bash
vendor/mobipi/data/v0.1/single_stage/kitchen_doors/CloseSingleDoor/mg/2024-05-04-22-34-56/demo_im128_fixview.hdf5
```

Convert it to a GAM-readable HDF5:

```bash
python scripts/prepare_gam_robocasa_close_single_door.py
```

The converter emits:

```bash
data/gam_robocasa/CloseSingleDoor/close_single_door_gam.hdf5
data/gam_robocasa/CloseSingleDoor/close_single_door_gam.summary.json
```

Schema mapping:

- `robot0_agentview_left_image` -> `obs/agentview_left_rgb`
- `robot0_agentview_right_image` -> `obs/agentview_right_rgb`
- `robot0_eye_in_hand_image` -> `obs/eye_in_hand_rgb`
- `action_dict/rel_pos + rel_rot_axis_angle + gripper` -> canonical 7D `actions`
- `robot0_base_to_eef_pos + robot0_base_to_eef_quat` -> 7D proprio `obs/ee_states`
- `robot0_gripper_qpos` -> `obs/gripper_states`

## Smoke Train

Run a 1-step interface smoke:

```bash
bash scripts/train_gam_robocasa_close_single_door_smoke.sh
```

The smoke config is:

```bash
vendor/Geometric-Action-Model/configs/training/robocasa_close_single_door/gam_chunk16_smoke.yaml
```

It uses `n_views=3`, `chunk_size=16`, canonical 7D actions, and disables depth loss for the first interface smoke because the local HDF5 does not include depth maps yet. The smoke config freezes the DA3 backbone with `freeze_blocks_before: 40` so it can run on a crowded 24GB GPU; for the real finetune, change this back to `13`.

For interface smoke, `GAM_ROBOCASA_STAGE1_CKPT` falls back to `checkpoints/track4world_da3.pth` if `pretrained/pretrained-gam.pt` is not present. For the real accuracy run, set:

```bash
export GAM_ROBOCASA_STAGE1_CKPT=$PWD/vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/pretrained/pretrained-gam.pt
```

Status:

- 1-step smoke passed with the converted 300-demo RoboCasa HDF5.
- Full converted dataset: `300` demos, `77,944` frames.
- Train split through GAM loader: `294` demos; eval split: `6` demos.
- Sample shape: `all_view_images=[8,3,3,224,224]`, `actions=[8,16,7]`, `proprioception=[8,7]`.

## Next Accuracy Run

After the smoke passes, run the short finetune:

```bash
CUDA_VISIBLE_DEVICES=4 GAM_ROBOCASA_MAX_STEPS=1000 \
  bash scripts/train_gam_robocasa_close_single_door_short.sh
```

The short config is:

```bash
vendor/Geometric-Action-Model/configs/training/robocasa_close_single_door/gam_chunk16_short.yaml
```

It uses `track4world_da3.pth` for the DA3 backbone bootstrap and restores the full GAM pretrained checkpoint through `--ckpt .../pretrained-gam.pt --reset-schedule`, so `student_da3`, `future_predictor`, `action_head`, and the language projection are initialized from GAM. The predictor config is aligned to the downloaded checkpoint's modern-compatible form (`gam`, concat conditioning, T5-base language). The short config freezes DA3, the future predictor, and the text conditioner, so only the action head adapts on crowded 24GB GPUs. `deep_temporal_causal_mask` is disabled in this environment because the installed PyTorch lacks `torch.nn.attention.flex_attention`.

```bash
runs/gam_robocasa_close_single_door_short
```

For a real multi-GPU/full run, copy or override:

- `training.global_batch_size`: 8-24 depending on GPU memory
- `training.max_steps`: start with 20k-50k, then 150k if improving
- `da3_finetune.freeze_blocks_before`: `13` for full GAM-style finetuning
- `training.freeze_future_predictor`: `false` for full GAM predictor finetuning
- `training.freeze_text_conditioner`: usually keep `true`, unless deliberately finetuning language conditioning
- `regularization.lambda_depth`: enable only after exporting RoboCasa depth
- `stage_1.ckpt_path`: keep the DA3 backbone checkpoint; pass the full GAM checkpoint through `--ckpt`

Current short-run result:

- Downloaded full pretrained GAM checkpoint:
  `vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/pretrained/pretrained-gam.pt`
- Ran 500-step action-head-only adaptation:
  `runs/gam_robocasa_close_single_door_short/robot-20260720-182746/checkpoints/0000500.pt`
- Loss improved from `total=4.0032, action_l1=1.2403` at step 10 to `total=1.2306, action_l1=0.3156` at step 500.
- Checkpoints were saved every 50 steps.
- Rollout adapter load passed with 3-view camera aliases and `robocasa_close_single_door_canonical7` normalizer.
- Dummy forward passed and returned a 12D RoboCasa action.
- One real RoboCasa rollout smoke on layout/style 1, fixed default pose, horizon 120 completed without interface error but failed task success: `0/1`.
- Horizon-400 fixed-pose rollout with the 500-step checkpoint also failed: `0/1`.
- Added rollout trace export for GAM actions:
  `gam_canonical_action_trace`, `gam_arm_action_trace`, `gam_robocasa_action_trace`, and `gam_history_commit_trace`.
- Added RoboCasa 3-view aliases in the GAM adapter, and aligned the GAM pending-history path with upstream rollout by calling `override_pending_action_chunk` before `commit_observation`.
- For `predictor.type=gam`, upstream `commit_observation` expects one policy-call unit, while the decoded low-level chunk here contains 64 env actions; `gam_history_commit_trace` records the 64 env actions for diagnostics.

2k action-head-only continuation:

- Ran:
  `CUDA_VISIBLE_DEVICES=4 GAM_ROBOCASA_MAX_STEPS=2000 GAM_ROBOCASA_RESULTS_DIR=runs/gam_robocasa_close_single_door_short_2k bash scripts/train_gam_robocasa_close_single_door_short.sh`
- Because the training script runs inside the GAM repo, checkpoints were written under:
  `vendor/Geometric-Action-Model/runs/gam_robocasa_close_single_door_short_2k/robot-20260720-185514/checkpoints/0002000.pt`
- Final step 2000 loss: `total=1.2937`, `action_l1=0.3337`.
- Fixed-pose layout/style 1 horizon-400 rollout with `0002000.pt` failed: `0/1`.

Trace conclusions:

- Source RoboCasa CloseSingleDoor demos have gripper command `-1` for all frames. GAM dataset canonicalization maps this to gripper-open target `0`.
- The 500-step checkpoint still predicted canonical gripper around `0.65`, which binarized to env gripper `+1`.
- The 2k checkpoint corrected this: canonical gripper mean `0.345`, env gripper `-1`, but rollout still failed.
- A diagnostic rollout with `GAM_ROBOCASA_FORCE_GRIPPER_OPEN=1` also failed: `0/1`.
- Therefore current failure is not only gripper convention. The remaining high-probability issues are arm delta scale / sign / action frame, insufficient predictor adaptation, and missing RoboCasa depth / richer scene variation.

Additional rollout diagnostics:

- Added adapter env knobs:
  - `GAM_ROBOCASA_ARM_SCALE`: multiply the 6D arm delta before writing it into the 12D RoboCasa action.
  - `GAM_ROBOCASA_MAX_LOW_LEVEL_ACTIONS`: truncate each decoded GAM action chunk before execution.
  - `GAM_ROBOCASA_FORCE_GRIPPER_OPEN=1`: diagnostic gripper override.
- `GAM_ROBOCASA_ARM_SCALE=0.25 GAM_ROBOCASA_MAX_LOW_LEVEL_ACTIONS=16` with the 2k checkpoint failed: `0/1`.
  - Trace confirmed `gam_history_commit_trace` is 24 chunks of 16 env actions.
  - Env action xyz L2 mean/max became `0.0667 / 0.1443`, and rotation L2 mean/max became `0.0213 / 0.0329`.
- `GAM_ROBOCASA_ARM_SCALE=-0.25 GAM_ROBOCASA_MAX_LOW_LEVEL_ACTIONS=16` with the 2k checkpoint also failed: `0/1`.
- The original Mobipi `bc_xfmr` policy on the same fixed default pose, layout/style 1, seed 1 succeeded: `1/1`.
- This rules out the fixed navigation pose, scene asset, and basic RoboCasa environment as the immediate cause of the GAM failures.
- The next likely issue is not global action magnitude or global sign, but the detailed action-coordinate contract: per-axis sign/frame, controller-space semantics, or the fact that GAM is being trained only through action-head adaptation from a LIBERO-oriented checkpoint.

Important caveats:

- This is not a reproduction of the paper's CloseSingleDoor 100% setting yet.
- DA3 backbone, future predictor, and text conditioner were frozen to fit the current crowded 24GB GPU.
- `deep_temporal_causal_mask=false` because the installed PyTorch lacks `torch.nn.attention.flex_attention`.
- Depth loss is disabled because local depth maps have not been exported for this converted dataset.

Current accuracy-improvement priority:

1. Add action-scale / action-frame diagnostics in rollout: sweep arm delta scale, test sign/frame assumptions, and compare trace against demo action quantiles.
2. Unfreeze more of GAM for a real finetune: at least `future_predictor`, and if memory allows set `da3_finetune.freeze_blocks_before: 13` as in the paper-style setting.
3. Export RoboCasa depth maps and re-enable depth / geometry losses; the current run is RGB-only despite GAM's geometric objective.
4. Train on multiple layouts/styles instead of only the one converted CloseSingleDoor HDF5 distribution, then evaluate per scene.
5. Keep using fixed canonical navigation pose for manipulation debugging first, because navigation error is already `[0, 0, 0]` in these fixed-pose tests.
6. Use `bc_xfmr` as the manipulation-control oracle for action contract debugging: compare its action trace against GAM's 12D actions under the same initial state.

## 2k Checkpoint Failure Audit

The original `0002000.pt` rollout failure was reproduced and compared against
`bc_xfmr` from the same layout/style/seed and fixed navigation pose.

- A critical adapter bug wrote GAM arm actions to `action[5:11]` and the
  gripper to `action[11]`. RoboCasa's actual contract is arm `action[0:6]`,
  gripper `action[6]`, base/torso `action[7:11]`, and base-mode
  `action[11]`. The adapter now uses the correct indices and validates them.
- `action[11]` is now fixed to `-1` (arm mode), matching both the source demos
  and successful `bc_xfmr` rollouts.
- The adapter previously executed all four predicted model chunks, or 64
  low-level actions, before reading a new RGB observation. It now defaults to
  one training chunk (16 actions) per observation. Set
  `GAM_ROBOCASA_MAX_LOW_LEVEL_ACTIONS=1` for strict per-step RGB replanning.
- The rollout prompt now defaults to the exact training prompt,
  `close the single cabinet door`, instead of `close the single door`.
- `eval_mobipi.py` now records `policy_env_action_trace` for every policy, so
  GAM can be compared directly with the successful baseline.

Controlled results on layout/style 1, seed 1:

- `bc_xfmr`, corrected trace instrumentation: `1/1`, success in 251 steps.
- GAM 2k with corrected action indices, original 64-step execution: `0/1`.
- GAM 2k with corrected indices, base mode, and 16-step RGB replanning: `0/1`.
- The same run with the exact training language prompt: `0/1`.

The successful baseline's first 16 arm translation commands averaged
`[+0.021, +0.021, +0.177]`; GAM 2k averaged
`[-0.197, +0.098, -0.009]`. The failure video confirms that GAM immediately
moves away from the approach trajectory. This rules out the remaining
controller mapping, prompt, and chunk-frequency hypotheses: after fixing the
interfaces, the 2k checkpoint itself is not converged.

The 2k run used batch size 1 for only 2,000 updates against 77,944 frames,
ended with normalized action L1 `0.3337`, and froze DA3, the future predictor,
and text conditioning. Use the recovery run to continue from the corrected
checkpoint while unfreezing the future predictor:

```bash
CUDA_VISIBLE_DEVICES=4 \
  bash scripts/train_gam_robocasa_close_single_door_recovery.sh
```

The recovery run defaults to 20k warm-restart steps, gradient checkpointing,
and validation/checkpoints every 500 steps. Do not report rollout accuracy
from `0002000.pt` as a trained GAM result; it is an underfit diagnostic
checkpoint.

## Initial Action Direction Root Cause

The incorrect initial direction is caused by a training/inference branch
mismatch inside GAM, not by RGB camera orientation, action normalization, or
the RoboCasa controller mapping.

- GAM produces `predicted_actions_direct` from the future predictor's action
  tokens and `predicted_actions_deep` after DA3 geometric refinement.
- The original 2k RoboCasa run froze the future predictor and DA3, trained only
  the shared action head, and used both direct and refine action losses.
- Rollout nevertheless defaulted to `predictor.rollout_action_source=refine`.
  This executed an unadapted LIBERO-oriented refinement path.
- On the identical layout 2/style 2 first RGB observation, the 2k checkpoint
  predicted:
  - refine: `[-0.0159, +0.0439, -0.0977, -0.0802, -0.0267, -0.0083, -1]`
  - direct: `[+0.3150, -0.0491, +0.4924, -0.0473, +0.1508, +0.0567, -1]`
- The source layout 2/style 2 demonstrations have first-16 mean translation
  `[-0.0461, +0.0489, +0.0916]`. The important approach-axis z sign is
  positive in both the demos and direct prediction, but negative after refine.

The branch contract is now explicit:

- Frozen future predictor: train direct loss only
  (`lambda_action_direct=1`, `lambda_action_refine=0`) and roll out `direct`.
- Unfrozen future predictor: train both losses and roll out `refine`.
- `GAM_ROBOCASA_ROLLOUT_ACTION_SOURCE=direct|refine` remains available for
  controlled ablations.
- Existing frozen-predictor checkpoint configs are automatically interpreted
  as `direct`, so the old 2k checkpoint no longer starts through the
  direction-flipping refine branch.

This fixes the initial direction selection but does not make the old 2k model
successful. Its training-format held-out evaluation is already poor:
`l1_raw=0.1148`, `r2_norm=-0.079`. A full direct rollout on in-distribution
layout 2/style 2 still scored `0/1`; it corrected the initial z sign but then
kept producing excessively positive z and drifted away from the handle.

Two additional causes of low accuracy were confirmed:

- The default sequence dataset exposed only 294 random windows per epoch,
  roughly one window per training demo. Rollout always begins at timestep 0,
  so initial approach windows were underrepresented. Recovery training now
  enables `dataset.uniform_action_sampling=true`, expanding coverage to
  109,053 boundary-aware windows.
- Layout 1 has zero examples in the converted 300-demo dataset. Layout counts
  are `0:85, 1:0, 2:69, 3:54, 5:60, 6:32`, so layout 1 evaluation is an OOD
  generalization test rather than a training-distribution accuracy test.

The accuracy recovery run must adapt the future predictor rather than only the
action head:

```bash
CUDA_VISIBLE_DEVICES=4 \
  GAM_ROBOCASA_UNFREEZE_PREDICTOR=true \
  bash scripts/train_gam_robocasa_close_single_door_recovery.sh
```

The script now aligns both action losses and rollout source with the selected
freeze mode. A 12-step unfrozen smoke already completed without OOM; the
20k-step run and per-layout rollout evaluation are still required before
claiming an accuracy improvement.

## Upstream RoboCasa Support And LIBERO Conversion Audit

The upstream repository was checked against `origin/main` at commit
`18f5cf0`. It does not contain a RoboCasa closed-loop simulator evaluator or a
RoboCasa task rollout configuration. Its released simulator evaluation path is
for LIBERO and LIBERO-Plus. RoboCasa support is limited to pretraining data:

- `scripts/pretraining/download_robocasa.py` downloads RoboCasa365 datasets.
- `src/robot/data/pretraining.py` canonicalizes RoboCasa365 state/action data.
- `scripts/pretraining/export_robocasa_depth.py` replays RoboCasa data to
  export geometry supervision.
- The generic evaluation registry recognizes the benchmark name, but there is
  no RoboCasa equivalent of `closed_loop_libero_eval.py`.

There are two different 12D action layouts in this workspace:

- Upstream RoboCasa365 mobile data canonicalization expects arm
  `action[5:11]` and gripper `action[11]`.
- The older Mobi-pi RoboCasa 1.5 HDF5 used here stores arm
  `action[0:6]`, gripper `action[6]`, base `action[7:11]`, and base mode
  `action[11]`.

The CloseSingleDoor conversion is correct for the second layout. It prefers
the source HDF5 `action_dict/{rel_pos,rel_rot_axis_angle,gripper}` instead of
guessing raw indices. Direct numeric comparison on a source demonstration
showed that these fields equal raw `actions[:,0:7]` to floating-point
precision. The training target is therefore the original normalized
`OSC_POSE` delta command, not an absolute pose and not the RoboCasa365
`[5:12]` slice.

A full generated-file audit covered all 300 demos and 77,944 frames:
`max_action_abs_error=0.0` and `alignment_errors=0` across actions, three RGB
streams, end-effector state, and gripper state.

The source environment metadata and live adapter now agree on:

- robot: `PandaMobile`
- controller: `OSC_POSE`, `control_delta=true`
- normalized input range: `[-1, 1]`
- translation output range: `[-0.05, 0.05]` meters per control command
- rotation output range: `[-0.5, 0.5]`
- RGB views: left workspace, right workspace, eye-in-hand
- source and rollout rate: 20 Hz
- live action mapping: arm `0:6`, gripper `6`, stopped base `7:11`, arm mode
  `11=-1`

The prior rollout protocol was not equivalent to official RoboCasa policy
execution. It executed all 16 predicted low-level actions before obtaining a
new image. RoboCasa policies predict an action horizon but execute the first
action and replan. The GAM adapter now defaults to one simulator action per
policy call, so every 20 Hz step consumes current RGB. Set
`GAM_ROBOCASA_MAX_LOW_LEVEL_ACTIONS` only for explicit chunk ablations.

Another training/inference mismatch was found: the 2k model trained only with
`H_choices=[4]`, while the adapter forced rollout history to one. The adapter
now uses `history_horizon=auto`, and accuracy recovery explicitly trains
`H_choices=[1]`, matching one-step closed-loop inference and the released
per-suite GAM configs.

The corrected recovery recipe also:

- unfreezes the future predictor;
- rebuilds the optimizer when changing the trainable parameter set;
- raises predictor LR multiplier from `0.2` to the released config's `10.0`;
- uses gradient accumulation 8 instead of effective batch 1;
- uses all samples for action/proprio statistics;
- enables uniform boundary-window sampling;
- enables the released `cosmos_policy_strong` RGB augmentation profile;
- replans from live RGB after every simulator step.

All GPUs were occupied during this audit, so the corrected long recovery and
new simulator success-rate measurements have not yet run. Existing `0/1`
results belong to the mismatched 2k checkpoint and must not be used as the
accuracy result of this corrected recipe.

### Recovery Eval Update

The first H=1/unfrozen recovery run used effective batch 8 and predictor LR
`5e-4`. Its original one-window-per-demo evaluation was:

- step 500: `l1_raw=0.1214`, `r2_norm=-0.332`
- step 1000: `l1_raw=0.1143`, `r2_norm=-0.186`
- step 1500: `l1_raw=0.1166`, `r2_norm=-0.231`

Step 1000 is currently the best checkpoint, but the validation set contained
only one randomly selected window from each of six held-out demos. Dataset
evaluation now supports `eval_window_stride`; stride 16 expands the same six
held-out demos from 6 to 57 deterministic valid windows without admitting any
training demos.

The next recovery should restart from step 1000 with predictor LR multiplier
2 instead of 10 and the released per-suite action objective
`lambda_action_direct=0`, `lambda_action_refine=1`. Use
`scripts/eval_gam_robocasa_recovery_checkpoint.sh` to compare checkpoints on
the 57-window evaluation before simulator rollouts.

The expanded 57-window evaluation subsequently showed that step 1500 is
slightly better than step 1000:

- step 1000 refine: `l1_raw=0.1130`, `mse_raw=0.03132`, `r2_norm=0.531`
- step 1500 refine: `l1_raw=0.1131`, `mse_raw=0.03112`, `r2_norm=0.553`

This whole-trajectory metric hid a start-state failure. A new
`dataset.eval_start_only=true` mode evaluates fixed `t=0` windows from the
same six held-out demos and logs per-axis and per-chunk-position metrics.
Step 1500 start-only refine scored `r2_norm=-0.075`; translation-axis R2 was
`[-0.176, 0.012, -0.135]`. Direct was worse at `r2_norm=-0.238`.

The realtime RGB adapter now executes one action per observation and pads the
remaining 15 entries of GAM's fixed 16x7 previous-action token with normalized
zeros. This fixes the second-call `flattened dim 7 mismatches
action_history_dim=112` error. A three-step simulator smoke completed, with
three policy calls and history commits `[1, 1]`.

The smoke also showed that step 1500 is not ready for a full rollout:

- refine first translation: `[+0.690, -0.254, -0.217]`
- direct first translation: `[+1.235, +0.316, +0.158]`

Refine still reverses the approach z direction, while direct saturates x.
Full 400-step evaluation is deferred until the initial-state metric improves.

Recovery training now supports `dataset.start_window_oversample=64`. It adds
18,816 fixed `t=0` samples to the 109,053 uniformly sampled windows, producing
127,869 samples with a 14.94% start-window fraction. The next run should
continue step 1500 with predictor LR multiplier 2 and refine-only action loss,
then gate simulator rollout on both 57-window and start-only evaluation.

## One-Step Robot-Frame Delta Pose From Wrist RGB

The navigation/refinement experiment now learns one correction back to the
LIBERO default manipulation pose from the robot-mounted camera. The first
dataset uses `libero_spatial` task 2/init state 0 and contains 1,000
collision-free base poses sampled within 0.5 m and +/-90 degrees of the
default pose. Images are 224x224 `robot0_eye_in_hand_image` RGB observations;
the deterministic split is 800 train, 100 validation, and 100 test.

The target is not a world-frame subtraction. For current world pose
`q=(x,y,yaw)` and default world pose `q*`, supervision is expressed in the
current robot axes:

```text
[dx_robot, dy_robot] = R(yaw)^T ([x*, y*] - [x, y])
dyaw = wrap(yaw* - yaw)
```

At execution, the inverse SE(2) transform applies the predicted robot-frame
delta to the current world pose. Collection asserts this transform round trip
for every sample. For example, at current yaw 90 degrees, world displacement
`[-1,-2]` becomes robot displacement `[-2,+1]`; this prevents the common
world/robot-axis sign error.

The RGB backbone is GAM's DA3-Giant student initialized with both
`track4world_da3.pth` and the official LIBERO spatial policy
`checkpoints_hf/3da-libero-gam/spatial/gam.pt`. The pose predictor is a small
MLP over frozen GAM features. A pooled-feature baseline discarded image
layout and reached only 45% at the strict one-refine threshold. The selected
version keeps a 4x4 GAM patch-token grid and projects each token to 128
dimensions before the pose head.

Independent raw-RGB checkpoint reload on the 100 held-out samples gives:

- before refine: mean 35.55 cm XY and 45.36 degrees yaw error;
- after one refine: mean 6.04 cm XY and 2.95 degrees yaw error;
- after one refine: median 4.41 cm XY and 2.49 degrees yaw error;
- success within 5 cm and 10 degrees: 55/100;
- success within 10 cm and 20 degrees: 81/100.

These are pose-refinement metrics, not downstream manipulation success rates.
Large wrist-camera offsets sometimes show mostly floor or robot body, so one
RGB frame is partially unobservable at the edge of the 0.5 m/90 degree range.
The result nevertheless verifies that official GAM visual pretraining plus a
robot-frame pose head can recover most samples with one prediction.

Artifacts:

- dataset: `data/gam_delta_pose/libero_spatial_task2_1k/`
- checkpoint: `checkpoints/gam_delta_pose/libero_spatial_task2_gam_spatial_grid4_1k.pt`
- predictions: `checkpoints/gam_delta_pose/libero_spatial_task2_gam_spatial_grid4_1k.test_predictions.jsonl`
- metrics: `checkpoints/gam_delta_pose/libero_spatial_task2_gam_spatial_grid4_1k.test_predictions.metrics.json`

Run collection (skipped when the manifest already exists), training, and
independent raw-RGB test evaluation with:

```bash
cd /data/yjliu/robot/NWMM
GPU=7 bash scripts/run_gam_delta_pose_1k.sh
```

The individual entry points are `collect_gam_delta_pose_rgb.py`,
`train_gam_delta_pose_head.py`, and `eval_gam_delta_pose_refine.py`. Set
`DATA_DIR`, `CHECKPOINT`, `GPU`, or `PYTHON_BIN` to override the wrapper
defaults.

### Onboard Camera Ablation

Panda also exposes `robot0_robotview`, a camera rigidly attached to the robot
root. It is distinct from the external scene cameras (`agentview`,
`frontview`, `birdview`, `sideview`, and `galleryview`). The collector and
trainer now support comma-separated onboard cameras and schema-v2 manifests
with paired images. Legacy single-wrist manifests remain readable.

A new 1,000-pose paired dataset was collected with robotview and wrist RGB at
every pose. All camera variants use the exact same targets and 800/100/100
split. Independent raw-RGB checkpoint reload gives:

| Input | Mean XY | Mean yaw | <=5 cm/10 deg | <=10 cm/20 deg |
|---|---:|---:|---:|---:|
| wrist | 6.73 cm | 3.51 deg | 44% | 78% |
| robotview | **4.88 cm** | **2.48 deg** | **60%** | **89%** |
| robotview + wrist | 4.94 cm | 2.60 deg | **60%** | **89%** |

Robotview-only is the current default recommendation. Its fixed base-camera
extrinsics are more informative for base-pose recovery than the arm-dependent
wrist view. Naive feature concatenation from wrist does not improve held-out
accuracy and doubles GAM visual inference, so the dual-camera variant is kept
as an ablation rather than the deployment default.

Artifacts:

- paired dataset: `data/gam_delta_pose/libero_spatial_task2_onboard_1k/`
- best checkpoint: `checkpoints/gam_delta_pose/libero_spatial_task2_robotview_grid4_1k.pt`
- comparison: `results/gam_delta_pose_onboard_camera_ablation.json`
- reproduction: `scripts/run_gam_onboard_camera_ablation_1k.sh`

### Closed-Loop Second Refine

The robotview checkpoint was evaluated with a true second observation, not by
reusing the initial RGB. For each of the 100 held-out poses, the evaluator
teleports to the predicted first endpoint, renders a fresh robotview image,
expresses the next output in the new robot frame, and applies the second SE(2)
correction. The environment now exposes `set_robot_base_world_pose` to keep
this operation explicit and to synchronize the simulator, robot state, and
controller base pose.

| Policy | Mean XY | Mean yaw | <=5 cm/10 deg | <=10 cm/20 deg |
|---|---:|---:|---:|---:|
| one refine | 5.07 cm | 2.68 deg | 60% | 90% |
| two refines, always | 5.18 cm | 3.58 deg | 48% | 94% |
| conditional second refine | **4.58 cm** | 2.95 deg | 60% | **94%** |

An unconditional second correction is not recommended. It improves XY on
only 38/100 test poses, gains 20 strict successes, but loses 32 existing
strict successes. Its predicted second translation has an 8.45 cm mean and
6.75 cm median even though many first endpoints are already close. Among the
60 samples within 5 cm after step one, mean XY error rises from 2.36 cm to
5.06 cm after always applying step two.

This behavior follows from the area-uniform training distribution: only about
1% of samples naturally fall within 5 cm, so the head has little near-zero
delta or explicit stop supervision. On the validation split, a gate that
executes step two only when its predicted translation norm is at least 15 cm
gave the best strict metric (76% versus 72% after one step). That threshold
was frozen before test evaluation. On test it executes step two for 14/100
poses, preserves 60% strict success, improves relaxed success from 90% to 94%,
and reduces mean XY error from 5.07 cm to 4.58 cm.

One sample had contact at the first predicted endpoint; all other samples were
collision-free at the initial, first, and second endpoints. The next training
revision should deliberately add near-default and exact-default RGB examples
with zero-delta targets, then retrain before enabling unconditional iterative
refinement.

Artifacts:

- evaluator: `scripts/eval_gam_delta_pose_iterative_sim.py`
- test traces: `results/gam_delta_pose_robotview_iterative2_test.jsonl`
- validation traces: `results/gam_delta_pose_robotview_iterative2_val.jsonl`
- summary: `results/gam_delta_pose_robotview_iterative2_summary.json`

### Near-Default And Zero-Delta Training

The original 800/100/100 far-pose split is preserved exactly. Only the
training set was augmented with 900 new robotview/wrist image pairs:

- 400 collision-free samples within 15 cm and 15 degrees;
- 300 collision-free samples within 5 cm and 5 degrees;
- 200 exact-default samples with an asserted `[0, 0, 0]` robot-frame target.

The resulting schema-v3 dataset has 1,700 train, 100 validation, and 100 test
samples. Original images are hard-linked rather than recompressed, and the
original validation/test manifest rows remain byte-for-byte equivalent. The
new samples are train-only, so the evaluation distribution did not become
easier.

Exact-default predictions from the retrained head have 0.55 cm mean
translation, 0.55 cm median translation, and 0.94 degree mean absolute yaw.
This is a substantial change from the old model, whose second correction had
an 8.45 cm mean translation and caused near-target oscillation.

Closed-loop simulator results using fresh robotview RGB after the first move:

| Model/policy | Mean XY | Mean yaw | <=5 cm/10 deg | <=10 cm/20 deg |
|---|---:|---:|---:|---:|
| old model, one refine | 5.07 cm | 2.68 deg | 60% | 90% |
| old model, always two | 5.18 cm | 3.58 deg | 48% | 94% |
| near-zero model, one refine | 5.28 cm | 2.93 deg | 58% | 88% |
| near-zero model, always two | **0.86 cm** | **0.89 deg** | **99%** | **100%** |

The second correction improves XY on 98/100 test poses. Validation independently
reaches 1.03 cm mean XY, 1.36 degree mean yaw, and 99% strict success after two
steps. The near-zero weighting slightly reduces first-step far-range accuracy,
but removes the previous second-step oscillation and makes unconditional two-step
refinement the recommended policy for this checkpoint. The old 15 cm second-step
gate must not be carried over to the near-zero model.

One test pose (sample 905) remains outside the strict threshold. Sample 544 has
contact at its first predicted endpoint and returns to a collision-free endpoint
after the second correction. Endpoint collision checking should therefore remain
enabled when connecting pose refinement to navigation execution.

Artifacts:

- augmentation: `scripts/augment_gam_delta_pose_near_zero.py`
- dataset: `data/gam_delta_pose/libero_spatial_task2_onboard_nearzero_1p9k/`
- checkpoint: `checkpoints/gam_delta_pose/libero_spatial_task2_robotview_nearzero_grid4_1p9k.pt`
- test traces: `results/gam_delta_pose_robotview_nearzero_iterative2_test.jsonl`
- summary: `results/gam_delta_pose_robotview_nearzero_summary.json`
- reproduction: `scripts/run_gam_delta_pose_nearzero_refine.sh`

### Wide-Range Adaptive Refinement With Learned Gate

The base-pose range is expanded to a 1 m XY radius and +/-180 degree yaw. A
new 2,000-sample robotview dataset provides 1,600 train, 200 validation, and
200 pure wide-range test poses. The same 400 near, 300 micro, and 200 exact-zero
samples are added; 10% of each added group is reserved for validation so the
continue gate is validated on both continue and stop cases. The final split is
2,410 train, 290 validation, and 200 test.

The pose target normalization is expanded from 0.5 m/90 degrees to
1 m/180 degrees. A separate MLP gate consumes the same frozen GAM spatial
features and predicts whether another RGB observation and correction are
needed. Gate supervision is `continue` whenever ground-truth residual exceeds
2 cm or 2 degrees. Because stop examples are only about 8% of training data,
class-balanced BCE is used; otherwise always predicting continue would obtain
misleadingly high accuracy. On validation, continue recall is 96.6% and stop
recall is 95.5%.

Adaptive execution uses fresh robotview RGB at every iteration, requires at
least one correction, and allows at most six. A candidate correction is checked
for endpoint collision at scales `1, .75, .5, .25, .125, .0625`; the first
collision-free endpoint is accepted. If all scales collide, refinement stops
as `collision_blocked` rather than executing an unsafe command.

On the 200 pure wide-range held-out poses (mean initial error 69.1 cm and
84.5 degrees):

- mean final error: 3.43 cm and 3.71 degrees;
- median final error: 1.63 cm and 1.54 degrees;
- strict 5 cm/10 degree success: 94.5%;
- relaxed 10 cm/20 degree success: 96.0%;
- mean corrections: 2.62;
- learned-gate stops: 192/200;
- collision-blocked stops: 8/200;
- rejected collision candidates: 178;
- accepted correction endpoints collision-free: 100%.

The refine-count histogram is `0:2, 1:9, 2:82, 3:83, 4:19, 5:4, 6:1`.
No ordinary trajectory exhausted the maximum without either gate stop or
collision blocking. Of 11 strict failures, eight are collision-blocked and
three are gate stops just beyond 5 cm. One source test pose (sample 1981)
showed contact when reconstructed in the independent evaluation process even
though collection marked it collision-free, producing 99.5% initial-pose
collision consistency; every accepted refine endpoint passed the live check.

Artifacts:

- adaptive evaluator: `scripts/eval_gam_delta_pose_adaptive_sim.py`
- wide dataset: `data/gam_delta_pose/libero_spatial_task2_robotview_wide_2k/`
- augmented dataset: `data/gam_delta_pose/libero_spatial_task2_robotview_wide_nearzero_2p9k/`
- checkpoint: `checkpoints/gam_delta_pose/libero_spatial_task2_robotview_wide_nearzero_gate_grid4_2p9k.pt`
- test traces: `results/gam_delta_pose_robotview_wide_adaptive_safe_test.jsonl`
- summary: `results/gam_delta_pose_robotview_wide_adaptive_summary.json`
- reproduction: `scripts/run_gam_delta_pose_wide_adaptive.sh`
