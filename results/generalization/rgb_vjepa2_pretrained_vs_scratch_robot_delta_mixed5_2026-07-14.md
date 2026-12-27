# RGB V-JEPA2 Pretrained vs Scratch, Robot-Delta Mixed5

Date: 2026-07-14

## Question

Verify whether RGB pretrained JEPA-WM finetuning improves scene generalization, using `vjepa2_ac_droid` instead of the gated `jepa_wm_droid` path.

## Fair setup

- Task: `CloseSingleDoor`
- Scenes: `1,4,7,8,9`
- Episodes: `1` per scene
- Input: RGB local realtime image
- Target: robot-current-relative delta pose, `TARGET_FRAME=robot_delta`
- Training logs: same 5 mixed scene RGB paired logs
- Selection: `world_mobi_wm_select=medoid`
- Candidates: `64`
- Training: `5` epochs, `REPEAT=128`, `BATCH_SIZE=1`

## Models

| Model | Encoder | Pretrained | Checkpoint |
| --- | --- | --- | --- |
| Scratch RGB | `scratch` | no | `checkpoints/close_single_door_scene1/scratch_rgb_image_pose_world_model_robot_delta_mixed5_e5.pt` |
| RGB V-JEPA2 | `vjepa2_ac_droid` | yes | `checkpoints/close_single_door_scene1/vjepa2_ac_droid_image_pose_world_model_robot_delta_mixed5_e5.pt` |

## Training metrics

| Model | Loss | Pose loss | Latent loss | Diversity loss |
| --- | ---: | ---: | ---: | ---: |
| Scratch RGB | 0.68183 | 0.58498 | 1.74469 | 0.12011 |
| RGB V-JEPA2 | 0.39903 | 0.35000 | 0.69931 | 0.17581 |

The pretrained encoder fits the current 5 paired logs better.

## Generalization eval

| Scene | Scratch RGB | RGB V-JEPA2 |
| --- | ---: | ---: |
| layout1_style1_seed1 | 1 | 0 |
| layout4_style4_seed1 | 0 | 0 |
| layout7_style7_seed1 | 0 | 0 |
| layout8_style8_seed1 | 0 | 0 |
| layout9_style9_seed1 | 0 | 0 |
| Total | 1/5 | 0/5 |

Result JSON:

```text
results/generalization/rgb_vjepa2_pretrained_vs_scratch_robot_delta_mixed5_2026-07-14.json
```

## Selected poses

| Scene | Scratch selected pose | V-JEPA2 selected pose |
| --- | --- | --- |
| layout1_style1_seed1 | `[0.539, -0.793, 1.835]` | `[0.809, -1.381, 1.439]` |
| layout4_style4_seed1 | `[1.385, -2.839, 1.543]` | `[1.189, -1.061, 1.249]` |
| layout7_style7_seed1 | `[0.206, -1.820, 2.138]` | `[0.748, -1.245, 2.245]` |
| layout8_style8_seed1 | `[2.601, -1.675, 0.936]` | `[0.777, -1.360, 1.495]` |
| layout9_style9_seed1 | `[2.129, -3.316, -1.153]` | `[0.957, -1.358, 1.315]` |

## Conclusion

With the current data, RGB V-JEPA2 pretrained finetuning improves training loss but does not improve simulator generalization accuracy. The bottleneck is likely label quality and coverage: the realtime WM paired logs contain only one final selected `sampled_points` target per episode, usually with constant score `1`, not a rich top-K or BO score distribution.

## Next experiment

The next useful step is not more epochs on these same labels. Generate richer RGB paired logs that save multiple high-scoring Mobi-pi sampled poses and scores per scene, then train the same scratch vs `vjepa2_ac_droid` comparison again.
