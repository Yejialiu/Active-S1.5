# Scene Assets Refill and 5-Scene Smoke

## Date

2026-07-12

## Source

The missing `CloseSingleDoor` scene assets were filled from the official Mobi-pi scene model download source.

- GitHub repo: `yjy0625/mobipi`
- Official script: `mobipi/scripts/download_scene_models.py`
- Base URL used by that script: `https://download.cs.stanford.edu/juno/mobipi/gs/`
- Downloaded archives:
  - `close_single_door_layout2_style2.zip`
  - `close_single_door_layout3_style3.zip`
  - `close_single_door_layout4_style4.zip`
  - `close_single_door_layout5_style5.zip`

Note: the Mobi-pi README states the official test-time scene IDs are `1,4,7,8,9`. This refill targeted `1,2,3,4,5` because the current NWMM multi-scene smoke was configured for those IDs and had failed at missing `layout2_style2`.

## Local Asset State

Assets are now present under:

```text
vendor/mobipi/scene_data/close_single_door/
```

Verified directories:

```text
layout1_style1
layout2_style2
layout3_style3
layout4_style4
layout5_style5
```

Verified each scene has:

```text
pc.ply
model/splatfacto/*/nerfstudio_models/step-000029999.ckpt
```

## Validation Command

```bash
PYTHONPATH="/data/yjliu/robot/NWMM/vendor/mobipi:/data/yjliu/robot/NWMM/vendor/mobipi/external/robocasa:/data/yjliu/robot/NWMM/vendor/mobipi/external/robomimic:/data/yjliu/robot/NWMM/vendor/mobipi/external/mimicgen:/data/yjliu/robot/NWMM" \
/home/yjliu/miniconda3/envs/mobipi/bin/python eval_mobipi.py \
  --env_name CloseSingleDoor \
  --scene_ids 1,2,3,4,5 \
  --seed 1 \
  --num_episodes 1 \
  --world_mobi_v1_realtime \
  --world_mobi_variant v3wm \
  --world_mobi_wm_select medoid \
  --world_mobi_candidate_model /data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/pose_jepa_world_model.pt \
  --log_root_dir /data/yjliu/robot/NWMM/runs/generalization_scratch_5scene_1ep_after_assets
```

Run location:

```text
vendor/mobipi/mobipi/eval
```

## Smoke Result

This run verified that all five scenes load and roll out without the previous missing-asset `IndexError`.

| Scene | Episodes | Successes | Success Rate |
| --- | ---: | ---: | ---: |
| layout1_style1 | 1 | 1 | 1.00 |
| layout2_style2 | 1 | 0 | 0.00 |
| layout3_style3 | 1 | 0 | 0.00 |
| layout4_style4 | 1 | 0 | 0.00 |
| layout5_style5 | 1 | 0 | 0.00 |

Overall scratch WM smoke success:

```text
1 / 5 = 0.20
```

Artifacts include `ep0_info.npz`, `ep0_local_realtime.png`, and rollout videos under:

```text
runs/generalization_scratch_5scene_1ep_after_assets/CloseSingleDoor/world_mobi_v3wm_realtime/bc_xfmr/
```

## Remaining Asset Work

For the official Mobi-pi test split, still download:

```text
close_single_door/layout7_style7
close_single_door/layout8_style8
close_single_door/layout9_style9
```

Scene `layout4_style4` is already present, and `layout1_style1` was present before this refill.
