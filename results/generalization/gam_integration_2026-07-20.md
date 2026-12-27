# GAM Integration For CloseSingleDoor

Date: 2026-07-20

## Goal

Use `cvlab-kaist/Geometric-Action-Model` as the manipulation-policy direction,
and reuse its geometric physical-world backbone for navigation / base-pose
adjustment before manipulation.

## Repository And Assets

Cloned:

- `/data/yjliu/robot/NWMM/vendor/Geometric-Action-Model`
- GAM commit: `18f5cf0`

Added DA3 source:

- `/data/yjliu/robot/NWMM/vendor/Geometric-Action-Model/Depth-Anything-3`
- DA3 commit: `2c21ea849ceec7b469a3e62ea0c0e270afc3281a`
- Compatibility symlink:
  - `/data/yjliu/robot/NWMM/vendor/Geometric-Action-Model/src/Depth-Anything-3 -> ../Depth-Anything-3`

Downloaded:

- `/data/yjliu/robot/NWMM/vendor/Geometric-Action-Model/checkpoints/track4world_da3.pth`
- Size: about `5.2G`
- `/data/yjliu/robot/NWMM/vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/spatial/gam.pt`
- Size: about `14G`
- `/data/yjliu/robot/NWMM/vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/spatial/config.yaml`

Asset check:

```bash
/home/yjliu/miniconda3/envs/mobipi/bin/python scripts/check_gam_assets.py
```

## What Was Integrated

The existing NWMM pose world model now supports:

```bash
IMAGE_ENCODER=gam_da3
```

Code entry:

- `nwmm/pose_world_model.py`
  - `GAMDA3ContextEncoder`
  - uses GAM's DA3-Giant / Track4World geometric backbone
  - pools final DA3 patch/camera-token features
  - projects them into the existing 256D pose-WM latent
- `scripts/train_pose_jepa.py`
  - `--image-encoder gam_da3`
  - `--gam-repo-dir`
  - `--gam-da3-ckpt-path`
  - `--gam-da3-model-name`
  - `--gam-da3-level`
- `scripts/train_image_pose_jepa_close_single_door.sh`
  - forwards GAM paths and DA3 options

This means the navigation / base-pose adjustment module can now be trained with
GAM's geometric physical-world encoder instead of scratch, JEPA-WM, or VJEPA2.

## Smoke Tests

Forward smoke test:

- DA3 checkpoint loaded with `missing=0`, `unexpected=0`.
- Output shapes:
  - poses: `(1, 4, 3)`
  - latents: `(1, 4, 256)`
  - context: `(1, 256)`

Training smoke test:

```bash
CUDA_VISIBLE_DEVICES=5 \
FREEZE_PRETRAINED_IMAGE_ENCODER=1 \
IMAGE_ENCODER=gam_da3 \
PRETRAINED_MODEL_NAME=gam_da3 \
IMAGE_SIZE=224 \
TARGET_FRAME=robot_delta \
TEACHER_POSE_SOURCE=score \
SUCCESS_POSE_JSON=/data/yjliu/robot/NWMM/results/generalization/close_single_door_5scene_oracle_success_poses_2026-07-14.json \
DELTA_MAX_XY_STEP=0 \
DELTA_MAX_THETA_STEP=0 \
NUM_CANDIDATES=8 \
EPOCHS=1 \
BATCH_SIZE=1 \
REPEAT=1 \
OUTPUT=/data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/gam_da3_rgb_robot_delta_oracle_default_pose_layout1_smoke_e1.pt \
LOCAL_LOG_DIR=/data/yjliu/robot/NWMM/runs/fixed_default_pose_teacher_5scene_10ep_seed1/CloseSingleDoor/n2m_fixed_pose/bc_xfmr/layout1_style1_seed1 \
MOBIPI_LOG_DIR=/data/yjliu/robot/NWMM/runs/fixed_default_pose_teacher_5scene_10ep_seed1/CloseSingleDoor/n2m_fixed_pose/bc_xfmr/layout1_style1_seed1 \
/data/yjliu/robot/NWMM/scripts/train_image_pose_jepa_close_single_door.sh
```

Result:

- checkpoint saved:
  - `/data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/gam_da3_rgb_robot_delta_oracle_default_pose_layout1_smoke_e1.pt`
- final smoke loss:
  - `5.35612`

This verifies that GAM/DA3 features can train the NWMM base-pose head.

## Manipulation Policy Replacement

GAM's released closed-loop policy is LIBERO / LIBERO-Plus oriented. It has now
been connected to the Mobi-pi RoboCasa eval path through a compatibility
adapter.

Code added:

- `vendor/mobipi/mobipi/utils/gam_policy_utils.py`
  - loads GAM's released Stage-1 policy via `eval_libero_unified.load_stage1_policy`
  - aliases RoboCasa RGB observations into GAM's `agentview_image` and
    `robot0_eye_in_hand_image` keys
  - converts stacked RoboCasa image history into the latest HWC RGB frame
  - aliases RoboCasa `robot0_base_to_eef_*` proprio keys to GAM's expected
    `robot0_eef_*` keys
  - buffers GAM's 8-action low-level chunk and executes it sequentially before
    the next GAM forward pass, matching the released policy's chunked rollout
    protocol more closely than taking only the first action
  - maps GAM's 7D arm action into RoboCasa's 12D mobile-manipulator action
- `vendor/mobipi/mobipi/eval/eval_mobipi.py`
  - new `--policy_name gam_libero` branch
  - new GAM policy flags:
    - `--gam_policy_ckpt`
    - `--gam_policy_config`
    - `--gam_policy_da3_ckpt`
    - `--gam_policy_task_desc`
    - `--gam_policy_agentview_key`
    - `--gam_policy_wrist_key`
    - `--gam_policy_horizon`
    - `--gam_policy_history_horizon`
    - `--gam_policy_decode_horizon`
    - `--gam_policy_env_config_policy_name`
- `scripts/check_gam_libero_policy_adapter.py`
  - loads the GAM checkpoint and verifies that a dummy RoboCasa observation
    produces a 12D RoboCasa action

Important action-interface difference:

- Current RoboCasa `bc_xfmr` policy outputs 12D actions.
- Released LIBERO GAM outputs arm-only 7D actions.
- The adapter maps predicted 7D arm action back into the 12D RoboCasa action:
  - fill base / unused dims with zero
  - write GAM action `0:6` into RoboCasa action `5:11`
  - write GAM gripper into RoboCasa action `11`

This is appropriate after navigation because the base should already be stopped
near the pre-manipulation pose.

Smoke tests:

```bash
CUDA_VISIBLE_DEVICES=5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/yjliu/miniconda3/envs/mobipi/bin/python \
scripts/check_gam_libero_policy_adapter.py
```

Result:

- GAM checkpoint loaded with:
  - `student_da3`
  - `action_head`
  - `future_predictor`
  - `action_normalizer`
  - `proprio_normalizer`
  - `text_conditioner_proj`
- Adapter output shape: `(12,)`
- Example action:
  - `[0, 0, 0, 0, 0, 0.0334, 0.0798, -0.0303, -0.0011, -0.0022, -0.0090, 1.0]`

Simulator smoke:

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

- Env construction uses the original `bc_xfmr` config only for RoboCasa metadata.
- Manipulation rollout uses the LIBERO GAM checkpoint.
- GAM actions were executed in the RoboCasa `CloseSingleDoor` env for 3 steps.
- The 3-step smoke rollout failed the task, as expected for a very short horizon
  and a LIBERO-domain checkpoint, but the policy replacement path is functional.

Follow-up diagnosis:

- The first adapter version only used the first action from GAM's 8-action
  chunk. This was fixed with an action buffer.
- After the fix, one-episode horizon-80 smoke tests were run from the verified
  layout1 default/oracle pose:
  - right-view alias: `robot0_agentview_right_image -> agentview_image`
  - left-view alias: `robot0_agentview_left_image -> agentview_image`
- Both horizon-80 runs failed.

Interpretation:

- The 3-step failure itself was not meaningful, but the longer chunk-buffered
  failures show that the remaining problem is not just rollout length or chunk
  execution.
- The likely bottleneck is cross-domain mismatch:
  - LIBERO tabletop Franka observations/actions/tasks
  - RoboCasa mobile-manipulator CloseSingleDoor camera geometry
  - different action distribution and success predicate
- Therefore task accuracy needs RoboCasa / CloseSingleDoor finetuning rather
  than only an adapter.

## Robot-Camera Delta Vs Direct Target Eval

After the smoke test, the 5-scene oracle/default-pose experiment was run with
GAM/DA3 as the RGB encoder and only the robot onboard camera as input:

- camera: `robot0_agentview_right`
- data: 50 fixed/default-pose RGB logs, 10 per scene
- target: scene-matched oracle/default success pose converted to robot-frame pose
- result JSON:
  - `/data/yjliu/robot/NWMM/results/generalization/gam_da3_robotcam_delta_vs_target_eval_2026-07-20.json`

Two variants were compared:

| Variant | Eval steps | Success | Mean final XY error to oracle | Mean final heading error | Mean nav residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| clipped multi-step delta | 6 | `0/5` | `1.091 m` | `1.317 rad` | `0.985 m` |
| full-delta direct target | 1 | `0/5` | `0.763 m` | `0.768 rad` | `0.146 m` |

Checkpoints:

- clipped multi-step delta:
  - `/data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/gam_da3_rgb_robot_delta_oracle_default_pose_clipped_5scene50_e4_r2.pt`
- full-delta direct target:
  - `/data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/gam_da3_rgb_robot_delta_oracle_default_pose_full_delta_5scene50_e4_r2.pt`

Interpretation:

- The realtime robot-camera loop is working. The evaluator captures a fresh
  `robot0_agentview_right` RGB frame after each navigation/refinement step and
  writes per-step images such as `ep0_local_postnav_step*.png`.
- The current GAM/DA3 training run does not yet produce manipulation success.
- Full-delta direct target is better than clipped multi-step delta on geometric
  closeness to the oracle poses.
- The multi-step delta field accumulates error and drifts, so it needs
  intermediate replay-state supervision and a stop/convergence critic before it
  is likely to outperform a one-shot target-pose prediction.
- These runs still use the existing RoboCasa `bc_xfmr` manipulation policy
  after navigation. GAM is currently integrated as the navigation WM's
  geometric RGB encoder, not yet as the manipulation action policy.

## Recommended Next Steps

1. Add navigation-conditioned metrics:
   - WM predicted pose error to oracle
   - actual pre-policy pose error to oracle
   - nav residual from predicted pose
   - manipulation success conditioned on nav residual threshold

2. Improve closed-loop delta supervision:
   - train on intermediate replay states, not only initial-state RGB
   - supervise the remaining delta from each replay state to the verified
     pre-manipulation success pose
   - add a stop/convergence head to avoid overshooting once near the basin

3. Run longer GAM manipulation rollouts:
   - use `--policy_name gam_libero`
   - start from verified oracle/default navigation poses
   - compare against `bc_xfmr` at the same poses

4. Fine-tune GAM on CloseSingleDoor if necessary:
   - use current RoboCasa BC demonstrations or successful canonical/default logs
   - preserve DA3/GAM geometric backbone
   - train action head for CloseSingleDoor camera keys:
     - `robot0_agentview_left_image`
     - `robot0_agentview_right_image`
     - `robot0_eye_in_hand_image`

## Current Status

GAM is now usable as the physical-world/geometric encoder for navigation pose
prediction. The released LIBERO GAM manipulation checkpoint is also now wired
into the Mobi-pi RoboCasa rollout path through `--policy_name gam_libero`.

Important limitation: this is a cross-domain LIBERO checkpoint, not a
CloseSingleDoor-finetuned GAM checkpoint. The adapter verifies that actions can
be produced and executed, but task accuracy should be expected to require
RoboCasa / CloseSingleDoor finetuning.
