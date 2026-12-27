# Diverse64 and Proxy Selection Accuracy Experiment

## Date

2026-07-13

## Goal

Test two quick accuracy levers after the official split scratch baseline stayed at `1/5`:

1. Increase WM candidates from `32` to `64`.
2. Increase candidate diversity regularization.
3. Add an optional proxy selector that reranks WM candidates using Mobi-pi sampled pose scores.

## Training

Checkpoint:

```text
checkpoints/close_single_door_scene1/pose_jepa_world_model_diverse64_e60.pt
```

Command:

```bash
/home/yjliu/miniconda3/envs/mobipi/bin/python scripts/train_pose_jepa.py \
  --input-modality point_cloud \
  --local-log-dir /data/yjliu/robot/NWMM/runs/logs_world_mobi_v3wm_realtime/CloseSingleDoor/world_mobi_v3wm_realtime/bc_xfmr/layout1_style1_seed1 \
  --mobipi-log-dir /data/yjliu/robot/NWMM/runs/logs_world_mobi_v3wm_realtime/CloseSingleDoor/world_mobi_v3wm_realtime/bc_xfmr/layout1_style1_seed1 \
  --output /data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/pose_jepa_world_model_diverse64_e60.pt \
  --pointnum 8192 \
  --top-k 20 \
  --repeat 128 \
  --num-candidates 64 \
  --diversity-loss-weight 0.08 \
  --diversity-temperature 0.10 \
  --epochs 60 \
  --batch-size 8 \
  --lr 1e-3 \
  --seed 1
```

Final training metrics:

```text
loss=0.08125
pose_loss=0.03997
latent_loss=0.03705
diversity_loss=0.49292
```

## Eval Results

Official split smoke:

```text
scene_ids=1,4,7,8,9
num_episodes=1
```

| Method | Selector | Success |
| --- | --- | ---: |
| scratch32 | medoid | 1/5 |
| diverse64 | medoid | 1/5 |
| diverse64 | proxy | 0/5 |

Per-scene `diverse64 + medoid`:

| Scene | Success | Selected Pose |
| --- | ---: | --- |
| layout1_style1 | 1/1 | `[0.899, -1.100, 1.605]` |
| layout4_style4 | 0/1 | `[0.899, -1.100, 1.605]` |
| layout7_style7 | 0/1 | `[0.899, -1.100, 1.605]` |
| layout8_style8 | 0/1 | `[0.899, -1.100, 1.605]` |
| layout9_style9 | 0/1 | `[0.899, -1.100, 1.605]` |

Per-scene `diverse64 + proxy`:

| Scene | Success | Selected Pose |
| --- | ---: | --- |
| layout1_style1 | 0/1 | `[0.911, -1.038, 1.621]` |
| layout4_style4 | 0/1 | `[0.911, -1.038, 1.621]` |
| layout7_style7 | 0/1 | `[0.911, -1.038, 1.621]` |
| layout8_style8 | 0/1 | `[0.911, -1.038, 1.621]` |
| layout9_style9 | 0/1 | `[0.911, -1.038, 1.621]` |

## Candidate Spread

The diversity loss increased candidate spread, but not scene dependence.

| Method | XY Std | Theta Std | XY Range |
| --- | --- | ---: | --- |
| scratch32 | `[0.028, 0.040]` | `0.070` | `[0.83, -1.18]` to `[0.95, -1.03]` |
| diverse64 | `[0.099, 0.095]` | `0.221` | `[0.69, -1.47]` to `[1.32, -0.79]` |

The candidate distribution was effectively identical across all official split scenes. This means the current point-cloud WM is still not using the scene observation in a meaningful way; it has learned a broader scene-1 pose prior rather than a scene-conditioned policy.

## Code Changes

Added:

```text
--world_mobi_wm_select proxy
```

to `vendor/mobipi/mobipi/eval/eval_mobipi.py`.

This selector reranks WM candidates using `MobiPiScoreProxy.score(candidates)`. It is optional; default remains `medoid`.

## Conclusion

`64` candidates plus stronger diversity improves candidate spread but does not improve held-out success. Proxy reranking with only scene-1 score logs is not stable and can hurt scene-1 success.

Best next accuracy levers:

1. Train on multiple scenes instead of scene 1 only.
2. Add scene-conditioned inputs that include robot/base pose and target object identity.
3. Use valid-pose supervision from each held-out scene or from generated Mobi-pi score logs.
4. Once available, fine-tune the RGB `jepa_wm_droid` encoder with the same multi-scene supervision.
