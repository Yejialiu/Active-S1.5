# RGB JEPA Pretrained WM Smoke + 5-Scene Eval

Date: 2026-07-14

## What changed

- Added `vjepa2_ac_droid` support as a RGB pretrained JEPA-WMs encoder option.
- Kept exact `jepa_wm_droid` support, but that path still requires gated DINOv3 ViT-L/16 weights:
  `vendor/pretrained/dinov3/dinov3_vitl16_pretrain_lvd1689m-7c1da9a5.pth`.
- Installed missing runtime dependency in the `mobipi` env:
  `clusterscope`.
- Downloaded required public V-JEPA2 assets:
  - `vendor/pretrained/vjepa2_opensource/vjepa2_vit_giant.pth`
  - `/home/yjliu/.cache/torch/hub/checkpoints/droid_vj2ac_noprop.pth.tar`
  - `/home/yjliu/.cache/torch/hub/checkpoints/vm2m_lpips_vj2vitgnorm_vitldec_dup_256_INet.pth.tar`

## Code entry points

- `nwmm/pose_world_model.py`
  - `JepaWMSContextEncoder` now registers `vjepa2_ac_droid`.
  - The V-JEPA2 feature dim is set to 1408.
  - DINOv3 asset checks only run for `jepa_wm_droid`.
- `scripts/train_pose_jepa.py`
  - `--image-encoder` accepts `vjepa2_ac_droid`.
- `scripts/train_image_pose_jepa_close_single_door.sh`
  - `PRETRAINED_MODEL_NAME` now follows `IMAGE_ENCODER` by default.

## Training command

```bash
FREEZE_PRETRAINED_IMAGE_ENCODER=1 \
IMAGE_ENCODER=vjepa2_ac_droid \
PRETRAINED_MODEL_NAME=vjepa2_ac_droid \
NUM_CANDIDATES=64 \
DIVERSITY_LOSS_WEIGHT=0.08 \
EPOCHS=10 \
BATCH_SIZE=2 \
OUTPUT=/data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/vjepa2_ac_droid_image_pose_world_model_e10.pt \
LOCAL_LOG_DIR=/data/yjliu/robot/NWMM/runs/generalization_scratch_5scene_2ep/CloseSingleDoor/world_mobi_v3wm_realtime/bc_xfmr/layout1_style1_seed1 \
MOBIPI_LOG_DIR=/data/yjliu/robot/NWMM/runs/generalization_scratch_5scene_2ep/CloseSingleDoor/world_mobi_v3wm_realtime/bc_xfmr/layout1_style1_seed1 \
/data/yjliu/robot/NWMM/scripts/train_image_pose_jepa_close_single_door.sh
```

Final training metrics:

```text
epoch=0009 loss=0.14578 pose_loss=0.11542 latent_loss=0.11064 diversity_loss=0.31037
```

Checkpoint:

```text
checkpoints/close_single_door_scene1/vjepa2_ac_droid_image_pose_world_model_e10.pt
```

Load/propose verification:

```text
missing 0 unexpected 0
poses (1, 64, 3)
```

## Official split smoke eval

Command used: `CloseSingleDoor`, scene ids `1,4,7,8,9`, `num_episodes=1`, `world_mobi_wm_select=medoid`.

Result JSON:

```text
results/generalization/rgb_vjepa2_vs_scratch_official_5scene_1ep_2026-07-14.json
```

Accuracy:

| Model | Success |
| --- | --- |
| Scratch point-cloud WM | 1/5 |
| RGB V-JEPA2 pretrained WM | 1/5 |

Per scene:

| Layout | Scratch | RGB V-JEPA2 |
| --- | --- | --- |
| 1 | 1/1 | 1/1 |
| 4 | 0/1 | 0/1 |
| 7 | 0/1 | 0/1 |
| 8 | 0/1 | 0/1 |
| 9 | 0/1 | 0/1 |

Observed failure mode:

- Selected pose is still nearly fixed across scenes, around `[0.83, -1.07, 1.69]`.
- This means the current model is still mostly learning a scene1 pose prior, not a scene-conditioned world model.
- The pretrained RGB encoder alone does not solve generalization when finetuning data only has 1-2 RGB observations from scene1.

## Highest-priority ways to improve accuracy

1. Train on multi-scene RGB logs, not only scene1.
   The current RGB dataset has too few paired RGB observations. Generate or collect RGB `ep*_local_realtime.png` and `ep*_info.npz` for layouts `1,4,7,8,9`, then train with mixed scene batches.

2. Add scene/layout metadata or relative target supervision.
   Predict poses relative to detected object/door/cabinet frame instead of absolute global XY. Absolute pose targets encourage memorizing layout1 coordinates.

3. Use score-proxy selection after improving candidate diversity.
   Medoid selection picks the center of candidate cloud; it can ignore a useful outlier. Proxy selection only helps if candidates cover good poses in each scene.

4. Reduce checkpoint and runtime overhead.
   Save only NWMM adapter/head weights plus pretrained model name, then load JEPA-WMs from cache. Current checkpoints are about 5 GB because full pretrained state is saved.

5. Add RGB augmentation and negative scene contrast.
   Random crop/color jitter plus contrastive scene labels can force the adapter to use visual differences instead of collapsing to one pose prior.
