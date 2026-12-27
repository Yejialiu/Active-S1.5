# NWMM

NWMM is the WM-only pose proposal variant for the RoboCasa kitchen door
experiments. It removes the N2M/SIR proposal set and the Mobi-pi / N2M
scorers at inference time.

## What Is Included

- `nwmm/pose_world_model.py`: JEPA-style local world model that maps a realtime
  local RGB-D point cloud to a set of base-pose candidates.
- `scripts/train_pose_jepa.py`: finetuning script for the pose world model.
- `docs/rgb_jepa_wm_change_summary.md`: summary and runbook for the RGB
  `jepa_wm_droid` pretrained world-model path.
- `scripts/run_v3wm_close_single_door_eval.sh`: self-contained V3wm evaluation
  runner.
- `checkpoints/close_single_door_scene1/pose_jepa_world_model.pt`: checkpoint
  used by the current `v3wm` run.
- `results/close_single_door_scene1/v3wm_realtime_eval_summary.json`: WM-only
  evaluation summary on RoboCasa `CloseSingleDoor`, layout/style `1/1`.
- `vendor/mobipi`: vendored Mobi-pi/RoboCasa runtime, including policy
  checkpoints, RoboCasa scene data, datasets used by policy normalization, and
  external packages needed by the evaluator.

## Inference Flow

1. Capture local RGB-D from the robot cameras.
2. Backproject RGB-D into a local point cloud.
3. Run `PoseJEPAWorldModel.propose(...)` to produce 32 candidate base poses.
4. Select the candidate medoid from the world-model output set.
5. Navigate to the selected pose and execute the frozen manipulation policy.

No SIR samples, Mobi-pi score proxy, or N2M scorer are used in the `v3wm` pose
selection path.

## Self-Contained Runtime

The V3wm runner uses only paths under this `NWMM` directory plus the existing
Python/conda environment. The top-level sibling `N2M/` and `mobipi/` directories
are not required for V3wm inference after this packaging step.

The vendored runtime is intentionally large because it includes the RoboCasa
policy checkpoint, policy normalization data, scene model data, and Mobi-pi
evaluation/runtime code.

## Reproduce V3wm Evaluation

```bash
/data/yjliu/robot/NWMM/scripts/run_v3wm_close_single_door_eval.sh
```

Current result:

```text
success: 10/10
mean pose: [0.878, -1.088, 1.651]
num candidates: 32
```
