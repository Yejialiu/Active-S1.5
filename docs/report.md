# WM Sensing for Generalizable and Adaptive Base-Pose Refinement

## Summary

The current LIBERO GAM pose experiments show that frozen GAM/DA3 robot-camera
features can support closed-loop SE(2) base-pose correction. On heldout tasks
from trained suites, fresh-RGB adaptive refinement reduces the average error
from 34.30 cm / 42.53 deg to 3.69 cm / 4.64 deg. On the safe `libero_90`
cross-suite subset, it reduces the average error from 39.19 cm / 34.62 deg to
5.04 cm / 2.14 deg.

These results support pose refinement, but the current formulation still uses a
task canonical/default pose as the supervised target and as the main evaluation
reference. This is the central limitation for new scenes: in a genuinely new
environment, the system may not have a predefined default base pose, and the
default pose may not even be safe or manipulation-optimal.

The next direction is therefore to add a WM sensing layer. WM sensing should not
be another direct canonical-pose regressor. It should be a perception and
evaluation module that uses world-model and policy-internal signals to decide
whether the current or candidate base pose is good for manipulation.

## Current Starting Point

The active pose system has the following properties:

- Inputs are onboard robot RGB only: `robot0_robotview` and
  `robot0_eye_in_hand`.
- The pose head predicts a robot-frame delta `[dx, dy, dyaw]`.
- Fresh RGB is rendered after each accepted correction.
- A learned continue gate decides when to stop.
- Collision handling uses both contact checks and explicit
  `mujoco.mj_geomDistance`.
- The current safe handoff threshold is `5 cm / 10 deg`, backed by manipulation
  basin tests for released LIBERO GAM.

The main failure mode is no longer yaw. Cross-suite yaw improves strongly, while
XY convergence remains harder and collision-safe backtracking often blocks
aggressive corrections. This suggests that the system should stop optimizing
toward a single hidden target pose and instead evaluate candidate poses by
their expected downstream usefulness.

Relevant existing code paths:

```text
nwmm/gam_delta_pose.py
nwmm/pose_world_model.py
nwmm/success_critic.py
scripts/eval_gam_delta_pose_adaptive_sim.py
scripts/train_success_critic.py
docs/gam_libero_pose_teacher_report.md
docs/success_critic_pipeline.md
```

## What WM Sensing Means Here

WM sensing means using model-internal predictions and representations as
sensors for pose quality.

Instead of asking:

```text
Where is the canonical/default pose?
```

the system should ask:

```text
At this base pose, does the robot observe the task-relevant scene well enough,
and is the manipulation policy likely to succeed?
```

This turns base-pose refinement into a candidate selection problem:

```text
sample candidate SE(2) poses
reject colliding or invalid poses
render onboard RGB at each candidate
encode each observation with GAM/DA3 or WM features
score candidate manipulation readiness
move to the best safe candidate
repeat until score saturates or uncertainty is high
```

## Role 1: Generability Without Default Pose

Generability is the ability to work in new scenes where there is no default pose
target. The current supervised delta target is useful for bootstrapping, but it
does not by itself solve this setting.

The proposed solution is to optimize an implicit objective over candidate poses.
The objective can combine several sensing signals:

```text
score(candidate) =
  manipulation readiness
+ world-model latent consistency
+ task-relevant object visibility
+ predicted success probability
- collision and FOV penalties
- OOD uncertainty
- unnecessary motion cost
```

Candidate score inputs should include:

- DA3 spatial tokens from robotview and wrist RGB.
- GAM future-predictor latent or action-conditioned future features.
- Pose-head residual magnitude and continue probability.
- Action chunk stability under fresh RGB and temporal ensemble.
- Embedding distance to training or successful-pose feature banks.
- Candidate-conditioned success critic probability.
- Collision, geometric clearance, and FOV validity.

In this setting, the canonical/default pose is used only for offline analysis
when available. It should not be used by the inference-time selector.

## Role 2: Adaptivity Across Policies and Models

Adaptivity means the pose module should make different decisions for different
downstream manipulation policies. A fixed `5 cm / 10 deg` threshold is sensible
for the current released LIBERO GAM handoff, but it is not a universal rule.

Different policies have different pose basins:

- A robust policy may tolerate larger XY or yaw residuals.
- A brittle behavior-cloning policy may require a stricter visual state.
- A temporal-ensemble policy may prefer poses where action variance is low.
- A finetuned GAM predictor may expose stronger future-latent consistency
  signals than a frozen predictor.

The next controller should therefore condition on policy identity and observed
policy behavior:

```text
input:
  policy/checkpoint id
  task language
  current RGB and DA3/WM features
  candidate pose
  pose-head delta and continue gate
  action chunk mean and variance
  future latent consistency
  critic score
  OOD distance
  collision-backtrack history

output:
  continue refinement / stop and hand off
  choose delta-regression / candidate search / wider exploration
  policy-specific handoff threshold
  max refinement count and backtracking behavior
```

A simple first version can be a calibrated rule table rather than a large
learned model:

| Downstream policy | Main sensing signal | Expected controller behavior |
| --- | --- | --- |
| Released LIBERO GAM | pose gate + residual + clearance | conservative handoff near `5 cm / 10 deg` |
| RoboCasa frozen GAM | action variance + critic | stricter stop; prefer candidate search |
| GAM with finetuned future predictor | future latent consistency | use WM score more heavily |
| BC / ACT baseline | rollout-labeled success critic | policy-specific success threshold |

After the rule table is validated, it can be distilled into a
policy-conditioned router.

## Proposed System

The next system should have three layers.

### 1. Delta Prior

Reuse the current GAM delta-pose head as a proposal prior. It is already strong
at producing useful first moves, especially for yaw. Instead of executing only
one delta, use it to seed a local candidate set:

```text
candidate set =
  current pose
  predicted delta at scales [1, .75, .5, .25, .125]
  lateral/yaw perturbations around the predicted endpoint
  short-horizon random safe SE(2) samples
```

### 2. WM Sensing Evaluator

For each candidate, render onboard RGB and compute sensing features:

```text
robotview DA3 feature
wrist DA3 feature
task-language feature
EEF proprio feature
pose-head predicted residual
continue probability
action chunk variance
future latent consistency
success critic score
collision and clearance metadata
```

The evaluator writes all per-candidate signals to JSONL so that later analysis
can determine which signal predicts real manipulation success.

### 3. Adaptive Selector

The selector chooses the next pose with a policy-specific score. It keeps
best-so-far retention so that a later risky step cannot overwrite an earlier
good pose.

The minimum viable score is:

```text
score =
  w_critic * success_probability
- w_gate * continue_probability
- w_delta * predicted_residual_norm
- w_action_var * action_chunk_variance
- w_ood * embedding_distance
- w_motion * motion_cost
+ w_clearance * clearance_margin
```

The first experiment can use hand-set weights and report ablations before
training a learned selector.

## Experiment Plan

### Experiment A: No-Target Candidate Selection

Goal: test whether WM sensing can improve pose without using canonical target
at inference.

Protocol:

- Use the existing LIBERO heldout and safe `libero_90` manifests.
- Hide `default_world_pose` from the controller.
- At each refinement step, generate candidate poses from the delta prior and
  local perturbations.
- Score candidates using WM sensing.
- Move to the best collision-free candidate.
- Evaluate final pose against `default_world_pose` only after the episode.

Main metrics:

- `within_5cm_10deg`
- `within_10cm_20deg`
- mean XY and yaw error
- candidate score versus true residual correlation
- fraction improved over initial pose
- fraction improved over direct delta-only refinement
- collision-free endpoint rate
- stop reason histogram

### Experiment B: Manipulation-Readiness Handoff

Goal: replace pose-error-only stopping with manipulation-readiness stopping.

Protocol:

- Start manipulation only when the selector score is high enough.
- Report pose success and manipulation success separately.
- Compare fixed `5 cm / 10 deg` stopping against WM-sensing stopping.

Required reporting:

```text
pose success
manipulation-given-pose success
end-to-end success
false handoff rate
missed handoff rate
```

### Experiment C: Policy-Conditioned Adaptivity

Goal: show that different manipulation policies need different pose decisions.

Protocol:

- Evaluate the same candidate logs under multiple downstream policies or
  checkpoints.
- Fit a small per-policy calibration table.
- Compare global threshold versus policy-conditioned selector.

Metrics:

- end-to-end success per policy
- selected pose distribution per policy
- handoff threshold chosen per policy
- action variance and critic calibration per policy

## Expected Claims If Successful

If the above experiments work, the next report can make stronger claims:

- The system no longer requires a canonical default pose at inference time.
- Base pose is optimized by sensing manipulation readiness, not by memorizing a
  target coordinate.
- GAM/DA3 and world-model intermediate features provide useful pose-quality
  signals under cross-suite scene shift.
- The controller adapts its stop and handoff decisions to the downstream
  manipulation policy.
- Collision-safe candidate selection improves robustness over single-delta
  refinement.

## Immediate Implementation Checklist

1. Add a candidate-evaluation mode to
   `scripts/eval_gam_delta_pose_adaptive_sim.py`. Done for the initial
   `--selector wm_sensing` path.
2. Save per-candidate RGB-derived sensing signals to JSONL. Done for candidate
   source, motion delta, world pose, collision validity, predicted residual,
   continue probability, score, and selected flag.
3. Implement a hand-weighted selector with best-so-far retention. Partially
   done: the first selector uses gate, predicted residual, and motion cost.
   Best-so-far retention across full trajectories is still pending.
4. Run no-target inference on heldout-task and safe `libero_90` splits. Smoke
   and 5-sample safe `libero_90` runs are complete.
5. Analyze which sensing signals best correlate with true pose residual and
   manipulation success. Pending.
6. Add policy-conditioned thresholds after at least two downstream policies or
   checkpoints are evaluated. Pending.

## Deployable Pipeline

The pipeline must separate training-time sensing from real-world inference.

Training can use simulator privilege:

```text
current RGB + candidate SE(2)
+ simulator-rendered candidate RGB
+ collision / residual / success labels
-> train candidate-conditioned scorer
```

Real-world inference cannot use simulator privilege:

```text
current real RGB + proprio + task language + candidate SE(2)
-> predict score(candidate | current observation)
-> execute only the best selected candidate
-> observe fresh real RGB after arrival
-> repeat closed loop
```

The deployable model should therefore learn an imagined sensing score:

```text
score_hat(candidate | current_obs)
```

It should not require:

```text
teleport candidate
render candidate RGB
evaluate every candidate from its future observation
```

The existing `--selector wm_sensing` implementation is a simulator teacher and
analysis tool. It is useful for generating labels and checking whether the
signals are meaningful, but it is not the final real-world inference path.

### Implemented No-Render Inference Path

`scripts/eval_gam_delta_pose_adaptive_sim.py` now also provides:

```text
--selector wm_imagined
```

This path uses `CandidateSuccessCritic` to batch-score all candidate robot-frame
deltas from one current RGB observation:

```text
current robotview RGB + [N, 3] candidate deltas
-> [N] predicted success probabilities
-> select one candidate
-> execute only the selected motion
```

Candidate evaluation does not teleport the simulator, render future candidate
views, or query fresh observations. The simulator is still used by this LIBERO
evaluation script to initialize the episode, execute the one selected endpoint,
and report endpoint collision and offline pose error. Those operations are not
inputs to the WM score.

Example:

```bash
python scripts/eval_gam_delta_pose_adaptive_sim.py \
  --checkpoint checkpoints/gam_delta_pose/POSE_HEAD.pt \
  --selector wm_imagined \
  --wm-critic-checkpoint checkpoints/gam_delta_pose/LIBERO_CANDIDATE_CRITIC.pt \
  --wm-camera robot0_robotview \
  --wm-motion-weight 0.05 \
  --output results/gam_delta_pose_wm_imagined.jsonl
```

Each logged step includes `candidate_render_count: 0`, the raw
`wm_success_probability`, the candidate delta, motion norm, final selection
score, and selected flag.

The code path has been smoke-tested, but a meaningful LIBERO comparison is not
yet runnable because the repository currently contains no trained LIBERO
candidate-critic checkpoint. The existing rollout-success label found in the
workspace is for a RoboCasa held-out layout and must not be used to claim
LIBERO generalization. The next required experiment is to export LIBERO
candidate teacher labels on training tasks, train the critic using only
current-observation inputs, and compare `wm_imagined` against `delta` and
rendered `wm_sensing` on held-out tasks.

The teacher-distillation and offline evaluation entry points are now:

```bash
python scripts/train_imagined_wm_scorer.py \
  --results results/TRAIN_TASK_WM_SENSING.jsonl \
  --manifests data/gam_delta_pose/TRAIN_TASK/manifest.jsonl \
  --image-encoder vjepa2_ac_droid \
  --output checkpoints/gam_delta_pose/libero_imagined_wm.pt

python scripts/eval_imagined_wm_scorer.py \
  --checkpoint checkpoints/gam_delta_pose/libero_imagined_wm.pt \
  --results results/HELDOUT_TASK_WM_SENSING.jsonl \
  --manifests data/gam_delta_pose/HELDOUT_TASK/manifest.jsonl
```

Training deliberately consumes only `refine_index=0` from existing teacher
logs. Its current RGB is recoverable exactly from the manifest; later
refinement observations were not saved and would otherwise introduce an
incorrect image/label pairing. Offline evaluation reports candidate MSE, MAE,
Pearson correlation, and per-candidate-set top-1 agreement.

![WM sensing pipeline](figures/wm_sensing_report/wm_sensing_pipeline.png)

### A. Training-Time Simulator Teacher

The simulator teacher generates supervised data for candidate scoring. For each
training state, it can evaluate many candidate poses using simulator teleport
and fresh rendering.

Input available to the final real-world scorer:

```text
current robotview RGB
current wrist RGB
current EEF proprio
task language
candidate robot-frame SE(2) delta
```

Training-only privileged signals:

```text
candidate robotview RGB rendered by simulator
candidate wrist RGB rendered by simulator
candidate collision / clearance result
candidate pose residual to default target, if available
candidate gate / residual from the current pose head
candidate manipulation rollout success, when collected
```

The training sample should be saved as:

```text
{
  "current_obs_features": ...,
  "candidate_delta_robot": [dx, dy, dyaw],
  "candidate_is_collision_free": true/false,
  "teacher_score": float,
  "teacher_continue_probability": float,
  "teacher_predicted_residual_norm": float,
  "teacher_motion_norm": float,
  "offline_xy_error_m": optional,
  "offline_yaw_error_deg": optional,
  "manip_success": optional
}
```

The important contract is that the scorer input uses only fields available
before motion execution. Candidate-rendered RGB and target/default pose metrics
are labels only.

### B. Candidate-Conditioned Scorer Training

The deployable scorer should be trained as:

```text
f_theta(current_obs, candidate_delta, task, proprio, policy_id) -> candidate value
```

Minimum output heads:

```text
score_hat
collision_risk_hat
residual_norm_hat
continue_probability_hat
```

Optional output heads:

```text
manip_readiness_hat
success_probability_hat
ood_uncertainty_hat
action_variance_hat
```

A first training objective can distill the current simulator teacher score:

```text
L_score = MSE(score_hat, teacher_score)
L_gate = BCE(continue_probability_hat, teacher_continue_label)
L_residual = SmoothL1(residual_norm_hat, teacher_predicted_residual_norm)
L_collision = BCE(collision_risk_hat, not candidate_is_collision_free)
```

When manipulation rollouts are available, the final objective should prefer
success labels over pose-only labels:

```text
L_success = BCE(success_probability_hat, manip_success)
```

The candidate scorer is the bridge from simulator sensing to deployable
inference. It learns to predict what the simulator teacher would have observed
at the candidate pose, but from the current observation only.

### C. Real-World Inference

At deployment, one control iteration is:

1. Capture current real robot RGB and proprio.
2. Generate candidate robot-frame SE(2) deltas from the delta prior and local
   exploration pattern.
3. Reject candidates that are invalid under available real-world constraints,
   such as map collision, base kinematic limits, or known keep-out regions.
4. Run the candidate-conditioned scorer once on the current observation and all
   candidates.
5. Select the highest-value candidate subject to safety constraints.
6. Execute only that selected base motion.
7. Capture fresh real RGB after arrival.
8. Stop if the scorer predicts high manipulation readiness or low continuation
   value; otherwise repeat.

Deploy-time score:

```text
deploy_score =
  + w_success * success_probability_hat
  + w_ready * manip_readiness_hat
  - w_continue * continue_probability_hat
  - w_residual * residual_norm_hat
  - w_collision * collision_risk_hat
  - w_motion * motion_norm
  - w_ood * ood_uncertainty_hat
```

Only `motion_norm` is directly computed from the candidate command at
inference. The other terms must be predicted from current observation and
candidate conditioning.

### D. What Changes From The Current Code

The current code computes:

```text
score(candidate_observation)
```

by moving the simulator to each candidate and rendering candidate RGB.

The deployable system must compute:

```text
score_hat(candidate | current_observation)
```

without seeing candidate RGB.

Therefore the next implementation step is not to make the current
`--selector wm_sensing` controller larger. The next step is to add a data export
mode and train a scorer:

```text
scripts/eval_gam_delta_pose_adaptive_sim.py --selector wm_sensing
-> candidate teacher JSONL
-> train_candidate_wm_scorer.py
-> real_world_selector uses scorer(current_obs, candidate_delta)
```

## Current Simulator Teacher Pipeline

The first executable WM-sensing path is implemented in:

```text
scripts/eval_gam_delta_pose_adaptive_sim.py
```

The original controller remains the default:

```text
--selector delta
```

The simulator teacher is enabled with:

```text
--selector wm_sensing
```

This path evaluates candidate poses by moving the simulator to each candidate.
It should be reported as teacher/data-collection logic, not as real-world
inference logic.

### 0. Evaluation Data And Task Setup

Current executable setting:

```text
checkpoint:
checkpoints/gam_delta_pose/libero_multisuite_robotview_wrist_pose_clean_targets_xy50_yaw90_gate.pt

cross-suite data:
data/gam_delta_pose/libero90_unseen_suite_robotview_wrist_pose_safe_targets_25

within-suite heldout data:
data/gam_delta_pose/libero_multisuite_robotview_wrist_pose_clean_targets_2p991
```

The script reads `manifest.jsonl` and `metadata.json` from `--data-dir`.
Rows are filtered by:

```text
--split train|val|test
--generalization-split seen_task|heldout_task
--max-samples N
--samples-per-task N
--sample-indices i,j,k
```

For each row, the simulator:

1. loads the official LIBERO task and init state;
2. sets the robot base to `current_world_pose`;
3. checks that the initial pose is collision-free;
4. keeps `default_world_pose` only for offline error reporting.

Important no-target rule:

```text
wm_sensing does not use default_world_pose when selecting a candidate.
default_world_pose is read only after the step to compute evaluation metrics.
```

### 1. Simulator And Camera Setting

The evaluator creates the LIBERO environment through:

```text
create_rollout_env_libero(...)
```

Current simulator setting:

| Field | Value |
| --- | --- |
| suites | `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`, `libero_90` |
| control frequency | `20 Hz` |
| camera size | from dataset metadata, currently `224 x 224` |
| camera names | from checkpoint config |
| default cameras | `robot0_robotview`, `robot0_eye_in_hand` |
| render backend | MuJoCo offscreen EGL |
| render GPU argument | `--render-gpu-device-id` |

The image orientation flags match the existing GAM/LIBERO data contract:

```text
env_image_hflip=True
env_image_vflip=True
env_image_rotate180=True
```

The local execution environment used:

```text
CUDA_VISIBLE_DEVICES=0
MUJOCO_EGL_DEVICE_ID=0
LIBERO_CONFIG_PATH=vendor/Geometric-Action-Model/.libero_config_da3
PYTHONPATH=vendor/Geometric-Action-Model/.gam_eval_deps:
           vendor/Geometric-Action-Model/LIBERO:
           vendor/Geometric-Action-Model/src:
           NWMM
```

### 2. Observation Contract

At every current pose or candidate pose, the script calls:

```text
env.get_observation()
```

The model consumes only onboard robot observations:

```text
robot0_robotview_image
robot0_eye_in_hand_image
robot0_eef_pos
robot0_eef_quat
robot0_gripper_qpos
task language
```

The RGB tensors are converted as:

```text
uint8 HWC -> float32 CHW
range: [0, 255] -> [0, 1]
batch shape before backbone: [num_cameras, 3, 224, 224]
```

The current implementation does not use external `agentview`, birdview,
galleryview, depth, segmentation, or privileged object state as model input.

### 3. Frozen Visual And Language Encoding

Visual backbone:

```text
GAMSpatialRGBBackbone
```

Settings are restored from the checkpoint config:

| Component | Setting |
| --- | --- |
| DA3 model | GAM DA3-Giant student |
| train state | frozen |
| DA3 level | `config["gam_da3_level"]` |
| feature mode | `config["feature_mode"]`, currently spatial grid |
| spatial grid | `config["spatial_grid_size"]`, currently `4 x 4` |
| projection dim | `config["spatial_projection_dim"]`, currently `128` |
| per-camera feature | `4 x 4 x 128 = 2048` |
| two-camera feature | `4096` |

The active GAM policy checkpoint is suite-aware when the checkpoint provides a
map:

```text
config["gam_policy_ckpt_map"]
```

For `libero_90`, the current run falls back to the spatial GAM checkpoint:

```text
vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/spatial/gam.pt
```

Language encoding:

```text
TextConditioner encoder_type=t5
model=config["task_language_model"]
pooled dimension=768
```

Proprio encoding:

```text
canonical_proprio_7d:
  EEF position
  EEF orientation
  gripper qpos
```

The final pose-head feature is:

```text
robotview DA3 feature
+ wrist DA3 feature
+ normalized proprio, if enabled
+ task-language feature, if enabled
```

Current full dimension from the teacher report:

```text
4871
```

### 4. Delta Prior

The delta prior is the existing trained pose head:

```text
DeltaPoseHead
```

It predicts a normalized robot-frame delta and rescales it with:

```text
target_scales = [0.5 m, 0.5 m, 90 deg]
```

Output:

```text
predicted_delta_robot = [dx_robot, dy_robot, dyaw]
```

Coordinate convention:

```text
dx_robot, dy_robot are expressed in the current robot base frame.
dyaw is wrapped relative yaw.
```

The predicted delta is converted into a world pose with:

```text
apply_robot_delta_to_world(current_world_pose, predicted_delta_robot)
```

In `--selector delta`, this predicted delta is directly applied after collision
backtracking.

In `--selector wm_sensing`, this predicted delta is only a proposal prior. The
final executed pose is chosen after candidate sensing.

### 5. Continue Gate

The continue gate is the existing trained gate head:

```text
ContinueGateHead
```

Output:

```text
continue_probability = sigmoid(gate(features))
```

Default stop setting:

```text
--gate-threshold 0.5
--min-refines 1
--max-refines 6
```

Behavior:

```text
if refine_index >= min_refines and continue_probability < gate_threshold:
    stop_reason = "gate"
```

The gate is still trained using canonical-pose residual supervision, so in the
current WM-sensing version it is best understood as a residual/uncertainty
proxy, not yet as a true manipulation-readiness classifier.

### 6. Candidate Generation

The WM-sensing controller builds a local candidate set in robot coordinates.
The current candidate generator always includes the current pose:

```text
candidate 0:
  source = current
  delta_robot = [0, 0, 0]
```

Then it adds scaled versions of the pose-head proposal:

```text
--sensing-delta-scales 1.0,0.75,0.5,0.25,0.125
```

For each scaled proposal, it can add lateral perturbations:

```text
--sensing-lateral-offsets-m -0.05,0.05
```

and yaw perturbations:

```text
--sensing-yaw-offsets-degrees -10,10
```

Default candidate count:

```text
1 current
+ 5 scaled proposals
+ 5 * 2 lateral perturbations
+ 5 * 2 yaw perturbations
= 26 candidates per refinement step
```

The small 5-sample execution used a reduced candidate set:

```text
--sensing-delta-scales 1.0,0.75,0.5
--sensing-lateral-offsets-m 0
--sensing-yaw-offsets-degrees 0
```

Reduced candidate count:

```text
1 current + 3 scaled proposals = 4 candidates per step
```

### 7. Collision And Safety Filtering

For each candidate:

```text
candidate_world_pose = apply_robot_delta_to_world(current_pose, candidate_delta)
pose_info = env.set_robot_base_world_pose(candidate_world_pose)
```

The candidate is retained for sensing only if:

```text
pose_info["collision_free"] == True
```

The environment collision checker is the same collision-clean path used in the
teacher report. It combines ordinary contact checks with explicit geometric
distance checks for robot/environment geoms.

Logged safety fields:

```text
collision_free
num_collision_free_sensing_candidates
rejected_collision_candidates
collision_free_all_steps
accepted_refine_endpoints_collision_free
```

In the original `--selector delta` path, the controller still uses backtracking
over:

```text
--collision-backtrack-scales 1.0,0.75,0.5,0.25,0.125,0.0625
```

In the current `--selector wm_sensing` path, each candidate is already checked
before scoring and application. It does not additionally backtrack the selected
candidate.

### 8. WM Sensing Evaluation

For every safe candidate, the evaluator:

1. sets the simulator to the candidate pose;
2. renders fresh onboard RGB;
3. recomputes DA3/GAM features;
4. recomputes pose-head delta;
5. recomputes continue probability;
6. computes a candidate score;
7. resets the simulator back to the current pose before testing the next
   candidate.

Current per-candidate signals:

```text
candidate_index
source
proposal_scale
lateral_offset_m
yaw_offset_deg
motion_delta_robot
world_pose
collision_free
predicted_delta_robot
continue_probability
predicted_residual_norm
motion_norm
score
score_improvement_over_current
selected
```

The current residual norm is:

```text
predicted_residual_norm =
  ||predicted_delta_xy||_2 + sensing_yaw_weight_m * abs(predicted_delta_yaw)
```

Default yaw conversion:

```text
--sensing-yaw-weight-m 0.15
```

Current score:

```text
score =
  - gate_weight * continue_probability
  - residual_weight * predicted_residual_norm
  - motion_weight * motion_norm
```

Default weights:

```text
--sensing-gate-weight 1.0
--sensing-residual-weight 1.0
--sensing-motion-weight 0.15
```

Interpretation:

- low `continue_probability` means the candidate looks closer to a stop state;
- low `predicted_residual_norm` means the pose head sees little remaining
  correction;
- low `motion_norm` avoids unnecessary base movement when two candidates look
  similarly good.

This is the first WM-sensing proxy. It is deliberately simple so that the logs
can reveal whether richer signals are needed.

### 9. Candidate Selection And Stop Logic

Selection:

```text
selected = argmax(score) over collision-free candidates
```

The selected candidate is compared against the current-pose candidate:

```text
score_gain = selected_score - current_pose_score
```

Additional WM-sensing stop condition:

```text
if refine_index >= min_refines and (
    selected source is current
    or score_gain < sensing_score_min_improvement
):
    stop_reason = "sensing_plateau"
```

Default plateau threshold:

```text
--sensing-score-min-improvement 0.01
```

Otherwise the selected candidate pose is applied:

```text
env.set_robot_base_world_pose(selected_world_pose)
```

The current implementation keeps the selected endpoint collision-free, but does
not yet retain the best score across all previous trajectory steps. That
trajectory-level best-so-far retention is the next safety/stability extension.

### 10. Logging And Metrics

Each sample is written as one JSONL row. Top-level fields include:

```text
sample_index
suite
task_id
task_name
generalization_split
num_refines
stop_reason
final_xy_m
final_yaw_deg
collision_free
rejected_collision_candidates
trajectory
```

Each `trajectory[]` element includes ordinary pose-refinement state:

```text
refine_index
world_pose
xy_error_m
yaw_error_deg
predicted_delta_robot
predicted_delta_norm
continue_probability
```

For WM sensing, each step may also include:

```text
candidate_sensing[]
selected_candidate_index
selected_candidate_source
selected_candidate_score
selected_candidate_score_gain
num_sensing_candidates
num_collision_free_sensing_candidates
```

Aggregate metrics are saved beside the JSONL file:

```text
<output>.metrics.json
```

Core metrics:

```text
initial_xy_mean_m
xy_mean_m
initial_yaw_mean_deg
yaw_mean_deg
within_5cm_10deg
within_10cm_20deg
xy_improved_fraction
yaw_improved_fraction
collision_free_all_steps
accepted_refine_endpoints_collision_free
rejected_collision_candidates
stopped_by_gate
stopped_by_sensing_plateau
selected_candidate_score_mean
selected_candidate_continue_probability_mean
selected_candidate_predicted_residual_norm_mean
```

Metrics are also grouped by:

```text
generalization_split
suite
task
```

## Current Implementation Status

At each refinement step, the script:

1. predicts the current robot-frame delta and continue probability;
2. creates candidate deltas from scaled versions of the pose-head proposal;
3. optionally adds robot-frame lateral and yaw perturbations;
4. teleports each candidate into the simulator only for sensing;
5. rejects colliding candidates;
6. re-renders onboard RGB at each safe candidate;
7. runs the same frozen GAM/DA3 feature path, pose head, and continue gate;
8. scores each candidate using low gate, low predicted residual, and low motion
   cost;
9. applies the best safe candidate and records all candidate signals.

The current hand-written score is:

```text
score =
  - gate_weight * continue_probability
  - residual_weight * predicted_residual_norm
  - motion_weight * motion_norm
```

This is intentionally a minimal sensing proxy. It does not yet use a rollout
success critic, action variance, future-predictor latent consistency, or
embedding-distance OOD score.

This status describes the simulator teacher. In real-world inference, these
same quantities must be predicted by a candidate-conditioned scorer from the
current observation; they cannot be obtained by rendering each candidate pose.

The main new arguments are:

```text
--selector wm_sensing
--sensing-delta-scales 1.0,0.75,0.5,0.25,0.125
--sensing-lateral-offsets-m -0.05,0.05
--sensing-yaw-offsets-degrees -10,10
--sensing-yaw-weight-m 0.15
--sensing-gate-weight 1.0
--sensing-residual-weight 1.0
--sensing-motion-weight 0.15
--sensing-score-min-improvement 0.01
```

Each trajectory step may now include:

```text
candidate_sensing[]
selected_candidate_index
selected_candidate_source
selected_candidate_score
selected_candidate_score_gain
num_sensing_candidates
num_collision_free_sensing_candidates
```

## Execution Results

Two small safe-`libero_90` checks were executed after implementation.

The following figures show the intermediate behavior of sample 0: the executed
trajectory and safe candidates, the candidate scores at each refine step, and
the gate/residual signals used by the current WM-sensing proxy.

![WM sensing sample trajectory](figures/wm_sensing_report/wm_sensing_sample0_trajectory.png)

![WM sensing candidate scores](figures/wm_sensing_report/wm_sensing_sample0_candidate_scores.png)

![WM sensing signal evolution](figures/wm_sensing_report/wm_sensing_sample0_signals.png)

Smoke, one sample, one refine:

```text
output:
results/gam_delta_pose_libero90_wm_sensing_smoke.jsonl

initial: 46.78 cm / 81.07 deg
final:    3.11 cm /  2.47 deg
within 5 cm / 10 deg: 1/1
collision-free accepted endpoints: 100%
```

Small evaluation, five samples, at most two refines:

```text
output:
results/gam_delta_pose_libero90_wm_sensing_n5.jsonl
metrics:
results/gam_delta_pose_libero90_wm_sensing_n5.metrics.json
```

| Metric | Value |
| --- | ---: |
| samples | 5 |
| initial mean XY | 33.45 cm |
| final mean XY | 4.55 cm |
| initial mean yaw | 49.88 deg |
| final mean yaw | 5.37 deg |
| `<=5 cm / 10 deg` | 60.0% |
| `<=10 cm / 20 deg` | 100.0% |
| XY improved | 100.0% |
| yaw improved | 100.0% |
| collision-free all steps | 100.0% |
| collision blocked | 0 |

![WM sensing n5 summary](figures/wm_sensing_report/wm_sensing_n5_summary.png)

This result should be treated as a wiring and feasibility check, not as a final
benchmark. The evaluated candidate set was intentionally small:

```text
--sensing-delta-scales 1.0,0.75,0.5
--sensing-lateral-offsets-m 0
--sensing-yaw-offsets-degrees 0
```

The important outcome is that the simulator teacher now produces candidate
sensing labels without reading the target pose for decision making. These logs
contain the intermediate signals needed to train a deployable
candidate-conditioned scorer.

## Reporting Rule

When presenting this line of work, separate three quantities:

```text
pose refinement quality
manipulation success conditioned on selected pose
end-to-end success
```

This avoids overclaiming from pose-only results and makes it clear whether WM
sensing improves navigation, manipulation handoff, or both.
