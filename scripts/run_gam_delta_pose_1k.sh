#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/yjliu/miniconda3/envs/mobipi/bin/python}"
GPU="${GPU:-7}"
DATA_DIR="${DATA_DIR:-${ROOT}/data/gam_delta_pose/libero_spatial_task2_1k}"
CHECKPOINT="${CHECKPOINT:-${ROOT}/checkpoints/gam_delta_pose/libero_spatial_task2_gam_spatial_grid4_1k.pt}"
export CUDA_VISIBLE_DEVICES="${GPU}"
GAM_ROOT="${ROOT}/vendor/Geometric-Action-Model"
export LIBERO_CONFIG_PATH="${GAM_ROOT}/.libero_config_da3"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${GPU}"
export PYOPENGL_PLATFORM=egl
export PYTHONPATH="${GAM_ROOT}/.gam_eval_deps:${GAM_ROOT}/LIBERO:${GAM_ROOT}/src:${ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

cd "${ROOT}"
if [[ ! -f "${DATA_DIR}/manifest.jsonl" ]]; then
  "${PYTHON_BIN}" scripts/collect_gam_delta_pose_rgb.py \
    --output-dir "${DATA_DIR}" \
    --num-samples 1000 \
    --radius 0.5 \
    --yaw-degrees 90 \
    --task-id 2 \
    --render-gpu-device-id "${GPU}"
fi

"${PYTHON_BIN}" scripts/train_gam_delta_pose_head.py \
  --data-dir "${DATA_DIR}" \
  --output "${CHECKPOINT}" \
  --feature-mode spatial_grid \
  --spatial-grid-size 4 \
  --spatial-projection-dim 128 \
  --hidden-dim 512 \
  --epochs 500 \
  --patience 60

"${PYTHON_BIN}" scripts/eval_gam_delta_pose_refine.py \
  --checkpoint "${CHECKPOINT}" \
  --split test \
  --batch-size 8
