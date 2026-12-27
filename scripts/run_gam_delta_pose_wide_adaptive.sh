#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GAM_ROOT="${ROOT}/vendor/Geometric-Action-Model"
PYTHON_BIN="${PYTHON_BIN:-/home/yjliu/miniconda3/envs/mobipi/bin/python}"
GPU="${GPU:-7}"
WIDE_DATA="${WIDE_DATA:-${ROOT}/data/gam_delta_pose/libero_spatial_task2_robotview_wide_2k}"
DATA_DIR="${DATA_DIR:-${ROOT}/data/gam_delta_pose/libero_spatial_task2_robotview_wide_nearzero_2p9k}"
CHECKPOINT="${CHECKPOINT:-${ROOT}/checkpoints/gam_delta_pose/libero_spatial_task2_robotview_wide_nearzero_gate_grid4_2p9k.pt}"

export CUDA_VISIBLE_DEVICES="${GPU}"
export LIBERO_CONFIG_PATH="${GAM_ROOT}/.libero_config_da3"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${GPU}"
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${GAM_ROOT}/.gam_eval_deps:${GAM_ROOT}/LIBERO:${GAM_ROOT}/src:${ROOT}:${PYTHONPATH:-}"
cd "${ROOT}"

if [[ ! -f "${WIDE_DATA}/manifest.jsonl" ]]; then
  "${PYTHON_BIN}" scripts/collect_gam_delta_pose_rgb.py \
    --output-dir "${WIDE_DATA}" --num-samples 2000 \
    --radius 1.0 --yaw-degrees 180 \
    --cameras robot0_robotview --seed 20260728 \
    --render-gpu-device-id "${GPU}"
fi

if [[ ! -f "${DATA_DIR}/manifest.jsonl" ]]; then
  "${PYTHON_BIN}" scripts/augment_gam_delta_pose_near_zero.py \
    --source-data-dir "${WIDE_DATA}" --output-dir "${DATA_DIR}" \
    --near-samples 400 --near-radius 0.15 --near-yaw-degrees 15 \
    --micro-samples 300 --micro-radius 0.05 --micro-yaw-degrees 5 \
    --zero-samples 200 --extra-val-fraction 0.1 --seed 20260729 \
    --render-gpu-device-id "${GPU}"
fi

"${PYTHON_BIN}" scripts/train_gam_delta_pose_head.py \
  --data-dir "${DATA_DIR}" --output "${CHECKPOINT}" \
  --cameras robot0_robotview --feature-mode spatial_grid \
  --spatial-grid-size 4 --spatial-projection-dim 128 --hidden-dim 512 \
  --target-xy-scale 1.0 --target-yaw-scale-degrees 180 \
  --train-continue-gate --gate-hidden-dim 128 --gate-loss-weight 0.25 \
  --gate-stop-xy-m 0.02 --gate-stop-yaw-degrees 2 \
  --epochs 500 --patience 60 --seed 20260730

"${PYTHON_BIN}" scripts/eval_gam_delta_pose_adaptive_sim.py \
  --checkpoint "${CHECKPOINT}" --split test \
  --max-refines 6 --min-refines 1 --gate-threshold 0.5 \
  --output "${ROOT}/results/gam_delta_pose_robotview_wide_adaptive_safe_test.jsonl" \
  --render-gpu-device-id "${GPU}"
