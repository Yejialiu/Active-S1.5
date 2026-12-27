# Official Split Assets and Scratch Baseline

## Date

2026-07-12

## Asset Refill

Filled the remaining official Mobi-pi `CloseSingleDoor` test-time scenes:

```text
layout7_style7
layout8_style8
layout9_style9
```

Together with the existing/refilled scenes, local scene assets now include:

```text
layout1_style1
layout2_style2
layout3_style3
layout4_style4
layout5_style5
layout7_style7
layout8_style8
layout9_style9
```

Verified every listed scene has:

```text
pc.ply
model/splatfacto/*/nerfstudio_models/step-000029999.ckpt
```

Source:

```text
https://download.cs.stanford.edu/juno/mobipi/gs/
```

This is the base URL used by the official Mobi-pi `mobipi/scripts/download_scene_models.py`.

## Scratch WM Official-Split Smoke

Command:

```bash
cd /data/yjliu/robot/NWMM/vendor/mobipi/mobipi/eval
PYTHONPATH="/data/yjliu/robot/NWMM/vendor/mobipi:/data/yjliu/robot/NWMM/vendor/mobipi/external/robocasa:/data/yjliu/robot/NWMM/vendor/mobipi/external/robomimic:/data/yjliu/robot/NWMM/vendor/mobipi/external/mimicgen:/data/yjliu/robot/NWMM" \
/home/yjliu/miniconda3/envs/mobipi/bin/python eval_mobipi.py \
  --env_name CloseSingleDoor \
  --scene_ids 1,4,7,8,9 \
  --seed 1 \
  --num_episodes 1 \
  --world_mobi_v1_realtime \
  --world_mobi_variant v3wm \
  --world_mobi_wm_select medoid \
  --world_mobi_candidate_model /data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/pose_jepa_world_model.pt \
  --log_root_dir /data/yjliu/robot/NWMM/runs/generalization_scratch_official_5scene_1ep
```

Results:

| Scene | Episodes | Successes | Success Rate |
| --- | ---: | ---: | ---: |
| layout1_style1 | 1 | 1 | 1.00 |
| layout4_style4 | 1 | 0 | 0.00 |
| layout7_style7 | 1 | 0 | 0.00 |
| layout8_style8 | 1 | 0 | 0.00 |
| layout9_style9 | 1 | 0 | 0.00 |

Overall:

```text
1 / 5 = 0.20
```

Artifacts:

```text
runs/generalization_scratch_official_5scene_1ep/CloseSingleDoor/world_mobi_v3wm_realtime/bc_xfmr/
```

Observed behavior:

```text
Best pose: [ 0.88 -1.09  1.65]
```

The same proposal appeared across different layouts and target objects, which suggests the scratch WM is overfit to the training scene and the candidate set is not diverse enough.

## Pretrained JEPA Status

The `jepa_wm_droid` path is still blocked by the gated DINOv3 ViT-L/16 checkpoint.

Expected local path:

```text
vendor/pretrained/dinov3/dinov3_vitl16_pretrain_lvd1689m-7c1da9a5.pth
```

Once that file is available, run:

```bash
IMAGE_ENCODER=jepa_wm_droid \
NUM_CANDIDATES=64 \
DIVERSITY_LOSS_WEIGHT=0.08 \
EPOCHS=300 \
/data/yjliu/robot/NWMM/scripts/train_image_pose_jepa_close_single_door.sh
```

## Accuracy-Oriented Code Change

Added configurable loss weights to `scripts/train_pose_jepa.py` and `nwmm/pose_world_model.py`:

```text
--latent-loss-weight
--diversity-loss-weight
--diversity-temperature
```

The default loss is backward compatible:

```text
loss = pose_loss + 0.05 * latent_loss + 0.02 * diversity_loss
```

The image JEPA training wrapper now defaults to:

```text
NUM_CANDIDATES=64
DIVERSITY_LOSS_WEIGHT=0.08
DIVERSITY_TEMPERATURE=0.10
```

This targets the current failure mode where generated pose candidates collapse around one scene-specific base pose.
