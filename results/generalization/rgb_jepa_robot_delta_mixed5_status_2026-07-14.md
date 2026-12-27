# RGB JEPA Robot-Delta Mixed 5-Scene Status

Date: 2026-07-14

## Current state

- RGB JEPA pretrained path used for runnable experiments: `vjepa2_ac_droid`.
- Exact `jepa_wm_droid` path is still blocked until the raw gated DINOv3 ViT-L/16 `.pth` is available.
- Target frame has been changed to support robot-current-relative delta pose via `--target-frame robot_delta`.
- Mixed multi-scene RGB paired logs are supported by comma-separated `--local-log-dir` and `--mobipi-log-dir`.

## DINOv3 / jepa_wm_droid unblock path

`facebookresearch/jepa-wms` hard-codes this DINOv3 file:

```text
vendor/pretrained/dinov3/dinov3_vitl16_pretrain_lvd1689m-7c1da9a5.pth
```

The local DINOv3 repo at `/home/yjliu/dinov3` is present, but the raw `.pth` file is not present under:

```text
vendor/pretrained/dinov3
/home/yjliu/.cache/torch/hub/checkpoints
```

The Hugging Face model repo exposes Transformers `model.safetensors`, but this JEPA-WM DINO hub path expects a raw PyTorch state dict `.pth`. The helper now supports the two reliable unblock methods:

```bash
# If the raw .pth has already been downloaded:
/home/yjliu/miniconda3/envs/mobipi/bin/python scripts/prepare_dinov3_vitl16.py \
  --source-file /path/to/dinov3_vitl16_pretrain_lvd1689m-*.pth

# If Meta emails a direct gated .pth URL:
/home/yjliu/miniconda3/envs/mobipi/bin/python scripts/prepare_dinov3_vitl16.py \
  --url '<Meta emailed DINOv3 ViT-L/16 .pth URL>'
```

After that, `IMAGE_ENCODER=jepa_wm_droid PRETRAINED_MODEL_NAME=jepa_wm_droid` should load through the existing JEPA-WM adapter path.

## Code changes

- `scripts/prepare_dinov3_vitl16.py`
  - Added `--source-file` for local raw `.pth` placement.
  - Added `--url` for direct gated Meta URL download.
  - Removed the dead public URL fallback and improved the HF safetensors error.
- `nwmm/pose_world_model.py`
  - Improved `jepa_wm_droid` DINOv3 asset error message with exact setup command.
- `scripts/train_pose_jepa.py`
  - Added `--target-frame {global,robot_delta}`.
  - For `robot_delta`, target poses are converted from global `[x, y, theta]` into robot-local delta using `world_mobi_context_pose` or `base_pos_history/base_mat_history`.
  - Added multi-directory mixed training support through comma-separated log dirs.
- `scripts/train_image_pose_jepa_close_single_door.sh`
  - Added `TARGET_FRAME`.
  - Added `REPEAT`; this fixes the previous hard-coded `--repeat 128`.
- `vendor/mobipi/mobipi/eval/eval_mobipi.py`
  - Saves `world_mobi_context_pose` in RGB paired logs.
  - Converts `robot_delta` WM candidates back to global poses before Mobi-pi selection/evaluation.

## Mixed RGB JEPA training

Training data:

```text
runs/generalization_rgb_vjepa2_official_5scene_1ep_medoid/.../layout1_style1_seed1
runs/generalization_rgb_vjepa2_official_5scene_1ep_medoid/.../layout4_style4_seed1
runs/generalization_rgb_vjepa2_official_5scene_1ep_medoid/.../layout7_style7_seed1
runs/generalization_rgb_vjepa2_official_5scene_1ep_medoid/.../layout8_style8_seed1
runs/generalization_rgb_vjepa2_official_5scene_1ep_medoid/.../layout9_style9_seed1
```

Command used:

```bash
DIRS='comma-separated 5 scene dirs above'
FREEZE_PRETRAINED_IMAGE_ENCODER=1 \
IMAGE_ENCODER=vjepa2_ac_droid \
PRETRAINED_MODEL_NAME=vjepa2_ac_droid \
TARGET_FRAME=robot_delta \
NUM_CANDIDATES=64 \
DIVERSITY_LOSS_WEIGHT=0.08 \
EPOCHS=5 \
BATCH_SIZE=1 \
OUTPUT=/data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/vjepa2_ac_droid_image_pose_world_model_robot_delta_mixed5_e5.pt \
LOCAL_LOG_DIR="$DIRS" \
MOBIPI_LOG_DIR="$DIRS" \
/data/yjliu/robot/NWMM/scripts/train_image_pose_jepa_close_single_door.sh
```

Final metrics:

```text
loss=0.39903
pose_loss=0.35000
latent_loss=0.69931
diversity_loss=0.17581
num_items=5
```

Checkpoint:

```text
checkpoints/close_single_door_scene1/vjepa2_ac_droid_image_pose_world_model_robot_delta_mixed5_e5.pt
```

## 5-scene evaluation

Command used: `CloseSingleDoor`, scene ids `1,4,7,8,9`, `num_episodes=1`, `world_mobi_wm_select=medoid`.

Result:

```text
results/generalization/rgb_vjepa2_global_vs_robot_delta_mixed5_official_5scene_1ep_2026-07-14.json
```

Accuracy:

| Model/run | Success |
| --- | --- |
| Previous RGB V-JEPA2 global target | 1/5 |
| RGB V-JEPA2 robot-delta mixed5 | 0/5 |

Robot-delta selected poses are no longer exactly one fixed global pose, but they are still poor:

| Scene | Success | Selected global pose | Context robot pose |
| --- | --- | --- | --- |
| layout1_style1_seed1 | 0 | `[0.809, -1.381, 1.439]` | `[0.560, -3.441, 1.047]` |
| layout4_style4_seed1 | 0 | `[1.189, -1.061, 1.249]` | `[1.360, -4.840, 1.047]` |
| layout7_style7_seed1 | 0 | `[0.748, -1.245, 2.245]` | `[1.360, -3.840, 1.571]` |
| layout8_style8_seed1 | 0 | `[0.777, -1.360, 1.495]` | `[1.760, -3.040, 0.524]` |
| layout9_style9_seed1 | 0 | `[0.957, -1.358, 1.315]` | `[1.360, -1.890, -1.571]` |

## Accuracy bottleneck

The current RGB paired logs from realtime WM eval contain only one `sampled_points` target per episode with score `1`. That is enough to test plumbing, but it is weak supervision for learning a robust candidate distribution. The model can reduce training loss by imitating bad/biased selected points, which does not necessarily improve task success.

## Highest-impact accuracy improvements

1. Generate richer labels: save top-K Mobi-pi BO/proxy sampled points and scores, not only the final WM-selected point.
2. Collect more episodes per scene after the `world_mobi_context_pose` logging change, then train mixed batches with `TARGET_FRAME=robot_delta`.
3. Use object-relative or handle-relative target pose if the simulator can expose door/cabinet geometry; this should generalize better than global XY and usually better than robot-delta alone.
4. Train a small adapter/head while freezing RGB JEPA, then unfreeze only the last JEPA block for a short low-LR stage.
5. Evaluate both `medoid` and proxy-score selection only after candidates cover plausible modes; proxy selection cannot rescue collapsed candidates.
6. Add RGB augmentation and scene-balanced sampling so scene1 does not dominate the pose prior.

## Verification

```bash
/home/yjliu/miniconda3/envs/mobipi/bin/python -m py_compile \
  scripts/prepare_dinov3_vitl16.py \
  scripts/train_pose_jepa.py \
  nwmm/pose_world_model.py \
  vendor/mobipi/mobipi/eval/eval_mobipi.py
```

This check passed.
