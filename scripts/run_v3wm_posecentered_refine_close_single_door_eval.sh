#!/usr/bin/env bash
set -euo pipefail

NWMM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MOBIPI_ROOT="${NWMM_ROOT}/vendor/mobipi"

cd "${MOBIPI_ROOT}/mobipi/eval"
PYTHONPATH="${MOBIPI_ROOT}:${MOBIPI_ROOT}/external/robocasa:${MOBIPI_ROOT}/external/robomimic:${MOBIPI_ROOT}/external/mimicgen:${NWMM_ROOT}" \
/home/yjliu/miniconda3/envs/mobipi/bin/python eval_mobipi.py \
  --env_name CloseSingleDoor \
  --scene_ids 1 \
  --seed 1 \
  --num_episodes 10 \
  --world_mobi_v1_realtime \
  --world_mobi_variant v3wm \
  --world_mobi_wm_select medoid \
  --world_mobi_post_nav_refine \
  --world_mobi_candidate_model "${NWMM_ROOT}/checkpoints/close_single_door_scene1/pose_jepa_world_model_posecentered.pt" \
  --log_root_dir "${NWMM_ROOT}/runs/logs_world_mobi_v3wm_posecentered_refine" \
  --vis
