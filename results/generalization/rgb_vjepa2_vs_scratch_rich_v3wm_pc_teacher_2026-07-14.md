# RGB V-JEPA2 vs Scratch With Rich Candidate Logs

Date: 2026-07-14

## What changed

- Added `--save_rgb_paired_logs` to save local RGB/PCD/context from standard Mobi-pi/BO eval.
- Added `--world_mobi_rich_logs` to save all realtime WM candidates into `sampled_points/sampled_scores` instead of only the selected pose.
- Added candidate score export in `eval_mobipi.py`.

## BO status

The intended BO rich-log path is implemented, but blocked by local `gsplat` CUDA extension compilation:

```text
CUDA 11.5 nvcc does not support compute_89.
Forcing TORCH_CUDA_ARCH_LIST=8.6+PTX passes the arch issue but fails compiling gsplat with GCC/std_function template errors.
```

So this run uses the fallback rich-log path: realtime v3wm candidates from the existing point-cloud teacher:

```text
checkpoints/close_single_door_scene1/pose_jepa_world_model_diverse64_e60.pt
```

## Rich logs generated

Path:

```text
runs/rich_rgb_v3wm_teacher_pc_diverse64_5scene_1ep_medoid
```

Each scene has:

- `ep0_local_realtime.png`
- `ep0_local_realtime.pcd`
- `ep0_info.npz`
- 64 `sampled_points`
- 64 `sampled_scores`
- `world_mobi_context_pose`

Important caveat: the teacher top pose is identical across all 5 scenes:

```text
[0.899, -1.100, 1.605]
```

This means these are richer than single-point logs, but still not high-quality scene-conditioned BO labels.

## Training setup

- Input: RGB
- Target frame: `robot_delta`
- Scenes: `1,4,7,8,9`
- Training items: 5 scenes
- Candidates: 64
- Quick setting: `EPOCHS=1`, `REPEAT=8`, `BATCH_SIZE=1`
- Selection for eval: `medoid`

## Training metrics

| Model | Loss | Pose loss | Latent loss | Diversity loss |
| --- | ---: | ---: | ---: | ---: |
| Scratch RGB | 1.62912 | 1.40820 | 4.22036 | 0.12377 |
| RGB V-JEPA2 | 1.70958 | 1.54155 | 3.15347 | 0.12950 |

Checkpoints:

```text
checkpoints/close_single_door_scene1/scratch_rgb_robot_delta_rich_v3wm_pc_teacher_mixed5_e1_r8.pt
checkpoints/close_single_door_scene1/vjepa2_ac_droid_rgb_robot_delta_rich_v3wm_pc_teacher_mixed5_e1_r8.pt
```

## Eval result

| Scene | Scratch RGB | RGB V-JEPA2 |
| --- | ---: | ---: |
| layout1_style1_seed1 | 0 | 0 |
| layout4_style4_seed1 | 0 | 0 |
| layout7_style7_seed1 | 0 | 0 |
| layout8_style8_seed1 | 0 | 0 |
| layout9_style9_seed1 | 0 | 1 |
| Total | 0/5 | 1/5 |

Selected poses:

| Scene | Scratch pose | RGB V-JEPA2 pose |
| --- | --- | --- |
| layout1_style1_seed1 | `[-0.795, 1.610, -1.929]` | `[0.309, -2.435, 1.780]` |
| layout4_style4_seed1 | `[1.048, -2.380, 1.422]` | `[1.033, -3.494, 2.024]` |
| layout7_style7_seed1 | `[-0.748, -1.551, -3.098]` | `[0.596, -3.091, 2.329]` |
| layout8_style8_seed1 | `[2.547, -1.127, 0.834]` | `[2.137, -1.857, 1.394]` |
| layout9_style9_seed1 | `[2.857, -3.863, -1.199]` | `[2.168, -2.719, -0.754]` |

## Conclusion

With this fallback rich-candidate supervision, RGB V-JEPA2 reaches `1/5` while scratch reaches `0/5`. This is a weak positive signal for pretrained RGB JEPA, but not yet a strong generalization result because the teacher rich labels are themselves collapsed around a fixed global pose.

The real next step is still to unblock true BO rich logs, or generate object-relative labels from simulator geometry, so the targets vary with each scene rather than teaching another fixed pose prior.
