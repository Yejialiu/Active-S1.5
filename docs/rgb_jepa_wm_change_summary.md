# RGB JEPA-WM Change Summary

## Current Route Note (2026-07-21)

The gated DINOv3 weight described below only blocks the older
`jepa_wm_droid` RGB navigation-encoder path. It does not block the active
GAM/DA3 RoboCasa manipulation experiments, which use the released GAM
pretrained checkpoint and realtime three-view RGB. See
`docs/gam_robocasa_close_single_door_plan.md` for the authoritative current
data split, runtime contract, checkpoint metrics, simulator results, and
accuracy status.

## Goal

This update changes NWMM from a point-cloud-only pose world model into a two-path pose world model:

- Existing baseline: local RGB-D point cloud -> base-pose candidates.
- New pretrained path: RGB image -> `facebook/jepa-wms` / `jepa_wm_droid` visual encoder -> base-pose candidates.

The purpose is to fine-tune a world model with pretrained general physical knowledge, then compare its cross-scene generalization against the current scratch-trained WM.

## Main Files Changed

- `nwmm/pose_world_model.py`
  - Keeps `PoseJEPAWorldModel` for point-cloud input.
  - Adds `ImagePoseJEPAWorldModel` for RGB input.
  - Adds `JepaWMSContextEncoder`, which loads the official `facebookresearch/jepa-wms` repo and initializes `jepa_wm_droid`.
  - Adds `build_pose_world_model(config)` so training and evaluation reconstruct the right model from checkpoint config.
  - Adds compatibility for the current `torch==2.2.0` environment where `torch.nn.attention` is absent.

- `scripts/train_pose_jepa.py`
  - Adds `--input-modality point_cloud|image`.
  - Adds `--image-encoder scratch|jepa_wm_droid`.
  - Adds `--freeze-pretrained-image-encoder` for a head-only ablation.
  - Adds configurable candidate diversity controls:
    `--num-candidates`, `--diversity-loss-weight`, and `--diversity-temperature`.
  - Saves all modality/pretrained settings into checkpoint config.

- `vendor/mobipi/mobipi/eval/eval_mobipi.py`
  - Saves realtime RGB images as `ep*_local_realtime.png`.
  - Saves post-nav RGB images as `ep*_local_postnav.png`.
  - Automatically feeds RGB to image checkpoints and point clouds to point-cloud checkpoints.

- `scripts/train_image_pose_jepa_close_single_door.sh`
  - Convenience finetune entry for the RGB pretrained WM.
  - Defaults to `IMAGE_ENCODER=jepa_wm_droid`, `IMAGE_SIZE=256`, and output checkpoint `checkpoints/close_single_door_scene1/jepa_wm_droid_image_pose_world_model.pt`.

- `scripts/run_v3wm_scene_generalization_eval.sh`
  - Runs scratch and pretrained checkpoints on multiple scene ids.
  - Writes comparison logs and summary JSON.

- `scripts/summarize_scene_success.py`
  - Aggregates `ep*_info.npz` success fields into per-scene success rates.

## Available Model Modes

Point-cloud scratch baseline:

```json
{
  "input_modality": "point_cloud"
}
```

RGB scratch model:

```json
{
  "input_modality": "image",
  "image_encoder": "scratch"
}
```

RGB pretrained JEPA-WM model:

```json
{
  "input_modality": "image",
  "image_encoder": "jepa_wm_droid",
  "pretrained_model_name": "jepa_wm_droid"
}
```

## Current Blocker

The code path for `jepa_wm_droid` is implemented, but the pretrained DINOv3 visual backbone weight is gated.

Required file:

```text
/data/yjliu/robot/NWMM/vendor/pretrained/dinov3/dinov3_vitl16_pretrain_lvd1689m-7c1da9a5.pth
```

Current access status:

- `/home/yjliu/dinov3` has been cloned from the official DINOv3 repo.
- Required Python dependencies for `jepa-wms` were installed in the `mobipi` env.
- `numpy` was restored to `1.23.3` after dependency installation.
- Downloading the DINOv3 weight from Hugging Face was rejected by the gated repo.
- Downloading from the fbaipublicfiles URL returned `403 Forbidden`.

After DINOv3 access is granted, place the `.pth` file at the required path above. Alternatively set `JEPAWM_OSSCKPT` to a directory containing:

```text
${JEPAWM_OSSCKPT}/dinov3/dinov3_vitl16_pretrain_lvd1689m-7c1da9a5.pth
```

## How To Generate RGB Training Logs

Old logs may only contain `.pcd` files. Run the updated evaluator once to generate RGB images:

```bash
/data/yjliu/robot/NWMM/scripts/run_v3wm_close_single_door_eval.sh
```

Each episode log should then contain:

```text
ep*_local_realtime.pcd
ep*_local_realtime.png
ep*_info.npz
```

## How To Fine-Tune `jepa_wm_droid`

After the DINOv3 `.pth` weight is available:

```bash
/data/yjliu/robot/NWMM/scripts/train_image_pose_jepa_close_single_door.sh
```

Useful overrides:

```bash
EPOCHS=100 \
BATCH_SIZE=2 \
LR=1e-4 \
NUM_CANDIDATES=64 \
DIVERSITY_LOSS_WEIGHT=0.08 \
/data/yjliu/robot/NWMM/scripts/train_image_pose_jepa_close_single_door.sh
```

Head-only ablation:

```bash
FREEZE_PRETRAINED_IMAGE_ENCODER=1 \
/data/yjliu/robot/NWMM/scripts/train_image_pose_jepa_close_single_door.sh
```

Expected output:

```text
checkpoints/close_single_door_scene1/jepa_wm_droid_image_pose_world_model.pt
checkpoints/close_single_door_scene1/jepa_wm_droid_image_pose_world_model.json
```

## How To Evaluate Generalization

Compare the scratch point-cloud baseline against the fine-tuned pretrained RGB WM:

```bash
PRETRAINED_CKPT=/data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/jepa_wm_droid_image_pose_world_model.pt \
SCENE_IDS=1,4,7,8,9 \
NUM_EPISODES=10 \
/data/yjliu/robot/NWMM/scripts/run_v3wm_scene_generalization_eval.sh
```

Outputs:

```text
runs/generalization_scratch
runs/generalization_pretrained
results/generalization/pretrained_vs_scratch_summary.json
```

## What Evaluation Does Automatically

At runtime, `eval_mobipi.py` loads the checkpoint config:

- If `input_modality == "point_cloud"`, it captures RGB-D, builds a local point cloud, and calls `PoseJEPAWorldModel.propose(point_cloud)`.
- If `input_modality == "image"`, it captures RGB, saves `ep*_local_realtime.png`, and calls `ImagePoseJEPAWorldModel.propose(image)`.

The downstream policy rollout is unchanged:

1. Select candidate medoid from the WM pose proposals.
2. Navigate to the selected pose.
3. Execute the frozen RoboCasa manipulation policy.
4. Save `success` into `ep*_info.npz`.

## Verification Already Done

- Python syntax check passed for:
  - `nwmm/pose_world_model.py`
  - `scripts/train_pose_jepa.py`
  - `vendor/mobipi/mobipi/eval/eval_mobipi.py`
- Existing point-cloud checkpoint still loads and outputs `(1, 32, 3)`.
- Scratch image model forward works and outputs `(1, 32, 3)`.
- `jepa_wm_droid` path now fails early with a clear DINOv3 gated-weight message when the required `.pth` is missing.

## Known Baseline

Existing point-cloud scratch checkpoint:

```text
checkpoints/close_single_door_scene1/pose_jepa_world_model.pt
```

Existing scene-1 result:

```text
CloseSingleDoor layout/style 1/1
success: 10/10
success_rate: 1.0
```

The meaningful comparison is held-out scenes, because scene 1 is already saturated by the scratch baseline.

Official-split scratch smoke after filling scene assets:

```text
scene_ids: 1,4,7,8,9
num_episodes: 1
success: 1 / 5 = 0.20
```

Per-scene result:

```text
layout1_style1: 1/1
layout4_style4: 0/1
layout7_style7: 0/1
layout8_style8: 0/1
layout9_style9: 0/1
```

Detailed record:

```text
results/generalization/official_split_assets_scratch_baseline_2026-07-12.md
```

## Multi-Suite, Multi-Task Delta-Pose Generalization

The earlier wide-range adaptive result (94.5% within 5 cm / 10 degrees) was obtained
on one scene/task only: `libero_spatial`, task 2, init state 0. It must not be reported
as multi-scene generalization.

The new grouped dataset covers all 40 LIBERO tasks from four suites:

```text
libero_spatial, libero_object, libero_goal, libero_10
```

For every suite, tasks `0,2,4,6,8` are used for training and tasks `1,3,5,7,9` are
completely held out. The dataset has 4,640 robot-view RGB samples: 2,900 train, 540
validation, and 1,200 test. Wide samples cover `XY < 1 m`, `|yaw| < 180 degrees`;
seen tasks additionally include near-default, micro-offset, and exact-zero samples.

Dataset:

```text
data/gam_delta_pose/libero_multisuite_even_odd_wide_4p64k
```

The first unified baseline used the official `spatial/gam.pt` backbone for every
suite. A balanced smoke test with one test pose per each of the 40 tasks produced:

```text
overall strict (5 cm / 10 deg):   65.0%
overall relaxed (10 cm / 20 deg): 72.5%
seen-task strict:                  60.0%
held-out-task strict:              70.0%
spatial / object / goal / long:    90% / 60% / 100% / 10% strict
```

This 40-sample run is diagnostic rather than a final accuracy estimate. It shows a
large suite-domain bias, especially on `libero_10`; it does not show a seen-vs-held-out
task collapse in this small sample.

The primary general model uses one official `pretrained/pretrained-gam.pt` RGB
backbone and one shared pose/gate head, without suite or task input. Run it with:

```bash
GPU=0 BACKBONE_MODE=general scripts/run_gam_delta_pose_multisuite.sh
```

The suite-aware ablation uses the matching official GAM checkpoint for RGB feature
extraction (`spatial`, `object`, `goal`, or `long`) and trains one shared delta-pose
head and one shared continue gate across all suites. At evaluation time the simulator
suite selects the backbone; task ID is never given to the pose model. This is a
performance upper bound because it uses suite metadata. Run it with:

```bash
GPU=0 BACKBONE_MODE=suiteaware scripts/run_gam_delta_pose_multisuite.sh
```

Relevant files:

```text
scripts/collect_gam_delta_pose_multitask.py
scripts/train_gam_delta_pose_head.py
scripts/eval_gam_delta_pose_adaptive_sim.py
scripts/run_gam_delta_pose_multisuite.sh
results/gam_delta_pose_multisuite_adaptive_1pertask.metrics.json
```

For deployment without suite metadata, a learned RGB suite router is still required.
The held-out-task split measures task generalization within the four known suites; a
separate held-out-layout/simulator split is needed to claim unseen-scene transfer.

### Balanced 200-Pose Backbone Comparison

Both models were evaluated on exactly five test poses from every one of the 40 tasks:

```text
                              strict    relaxed   seen strict   held-out strict
spatial/gam.pt                 53.5%      68.5%       55.0%          52.0%
pretrained/pretrained-gam.pt   46.5%      61.5%       46.0%          47.0%
```

Strict accuracy by suite:

```text
                              spatial   object   goal   libero_10
spatial/gam.pt                  78%       38%     88%      10%
pretrained/pretrained-gam.pt    60%       32%     76%      18%
```

Therefore the general pretrained checkpoint is not an accuracy improvement in the
current frozen-feature setup: overall strict and relaxed accuracy both decrease by
7 percentage points. It improves `libero_10` by 8 points, but loses 6-18 points on
the other suites. The near-equal seen/held-out strict rates suggest suite/scene domain
shift is currently a larger problem than memorization of the 20 training task IDs.

Full outputs:

```text
results/gam_delta_pose_multisuite_spatialonly_adaptive_5pertask.metrics.json
results/gam_delta_pose_multisuite_general_adaptive_5pertask.metrics.json
results/gam_delta_pose_multisuite_backbone_comparison.json
```
