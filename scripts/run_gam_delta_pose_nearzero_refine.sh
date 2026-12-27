#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GAM_ROOT="${ROOT}/vendor/Geometric-Action-Model"
PYTHON_BIN="${PYTHON_BIN:-/home/yjliu/miniconda3/envs/mobipi/bin/python}"
GPU="${GPU:-7}"
SOURCE_DATA="${SOURCE_DATA:-${ROOT}/data/gam_delta_pose/libero_spatial_task2_onboard_1k}"
DATA_DIR="${DATA_DIR:-${ROOT}/data/gam_delta_pose/libero_spatial_task2_onboard_nearzero_1p9k}"
CHECKPOINT="${CHECKPOINT:-${ROOT}/checkpoints/gam_delta_pose/libero_spatial_task2_robotview_nearzero_grid4_1p9k.pt}"

export CUDA_VISIBLE_DEVICES="${GPU}"
export LIBERO_CONFIG_PATH="${GAM_ROOT}/.libero_config_da3"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${GPU}"
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${GAM_ROOT}/.gam_eval_deps:${GAM_ROOT}/LIBERO:${GAM_ROOT}/src:${ROOT}:${PYTHONPATH:-}"
cd "${ROOT}"

if [[ ! -f "${DATA_DIR}/manifest.jsonl" ]]; then
  "${PYTHON_BIN}" scripts/augment_gam_delta_pose_near_zero.py \
    --source-data-dir "${SOURCE_DATA}" \
    --output-dir "${DATA_DIR}" \
    --near-samples 400 --near-radius 0.15 --near-yaw-degrees 15 \
    --micro-samples 300 --micro-radius 0.05 --micro-yaw-degrees 5 \
    --zero-samples 200 \
    --render-gpu-device-id "${GPU}"
fi

"${PYTHON_BIN}" scripts/train_gam_delta_pose_head.py \
  --data-dir "${DATA_DIR}" \
  --output "${CHECKPOINT}" \
  --cameras robot0_robotview \
  --feature-mode spatial_grid \
  --spatial-grid-size 4 \
  --spatial-projection-dim 128 \
  --hidden-dim 512 \
  --epochs 500 \
  --patience 60

for split in val test; do
  "${PYTHON_BIN}" scripts/eval_gam_delta_pose_iterative_sim.py \
    --checkpoint "${CHECKPOINT}" \
    --split "${split}" \
    --second-step-min-translation-m 0 \
    --output "${ROOT}/results/gam_delta_pose_robotview_nearzero_iterative2_${split}.jsonl" \
    --render-gpu-device-id "${GPU}"
done
