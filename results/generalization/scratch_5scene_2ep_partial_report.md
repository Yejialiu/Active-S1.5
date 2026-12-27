# Scratch WM Multi-Scene Smoke Experiment

## Date

2026-07-12

## Goal

Run the current scratch-trained NWMM point-cloud world model on multiple RoboCasa `CloseSingleDoor` simulator scenes as a quick generalization smoke test.

## Command

```bash
NWMM_ROOT=/data/yjliu/robot/NWMM
MOBIPI_ROOT=${NWMM_ROOT}/vendor/mobipi
cd ${MOBIPI_ROOT}/mobipi/eval
PYTHONPATH="${MOBIPI_ROOT}:${MOBIPI_ROOT}/external/robocasa:${MOBIPI_ROOT}/external/robomimic:${MOBIPI_ROOT}/external/mimicgen:${NWMM_ROOT}" \
/home/yjliu/miniconda3/envs/mobipi/bin/python eval_mobipi.py \
  --env_name CloseSingleDoor \
  --scene_ids 1,2,3,4,5 \
  --seed 1 \
  --num_episodes 2 \
  --world_mobi_v1_realtime \
  --world_mobi_variant v3wm \
  --world_mobi_wm_select medoid \
  --world_mobi_candidate_model "${NWMM_ROOT}/checkpoints/close_single_door_scene1/pose_jepa_world_model.pt" \
  --log_root_dir "${NWMM_ROOT}/runs/generalization_scratch_5scene_2ep"
```

## Completed Results

| Scene | Episodes | Successes | Success Rate | Status |
| --- | ---: | ---: | ---: | --- |
| layout1_style1 | 2 | 2 | 1.00 | completed |
| layout2_style2 | 0 | 0 | N/A | blocked: missing scene asset |
| layout3_style3 | 0 | 0 | N/A | not reached |
| layout4_style4 | 0 | 0 | N/A | not reached |
| layout5_style5 | 0 | 0 | N/A | not reached |

Log root:

```text
/data/yjliu/robot/NWMM/runs/generalization_scratch_5scene_2ep
```

Machine-readable partial summary:

```text
/data/yjliu/robot/NWMM/results/generalization/scratch_5scene_2ep_partial_summary.json
```

## Episode Artifacts

Scene 1 produced:

```text
ep0_info.npz
ep0_local_realtime.pcd
ep0_local_realtime.png
ep0_nav.mp4
CloseSingleDoor_epoch_ep0_rollout_s.mp4

ep1_info.npz
ep1_local_realtime.pcd
ep1_local_realtime.png
ep1_nav.mp4
CloseSingleDoor_epoch_ep1_rollout_s.mp4
```

Both `ep*_info.npz` files contain `success=1.0`.

## Blocker

The vendored runtime only contains scene data for:

```text
vendor/mobipi/scene_data/close_single_door/layout1_style1
```

The evaluator failed when switching to scene 2 because this file pattern had no match:

```text
vendor/mobipi/scene_data/close_single_door/layout2_style2/model/splatfacto/*/nerfstudio_models/step-000029999.ckpt
```

Observed exception:

```text
IndexError: list index out of range
```

The `v3wm` path does not use 3DGS rendering for pose scoring, but it still uses the scene `pc.ply` derived from the scene model to construct `PCVacancyDistribution` for navigation collision checking. Therefore, additional layouts/styles need their scene assets before a strict multi-scene evaluation can run.

## Next Step

Add the missing RoboCasa/Mobi-pi scene assets for:

```text
close_single_door/layout2_style2
close_single_door/layout3_style3
close_single_door/layout4_style4
close_single_door/layout5_style5
```

Each should include at least:

```text
model/splatfacto/*/nerfstudio_models/step-000029999.ckpt
pc.ply
```

Then rerun the same command or the longer formal version with `--num_episodes 10`.
