#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GAM_ROOT="${ROOT}/vendor/Geometric-Action-Model"
PYTHON_BIN="${PYTHON_BIN:-/home/yjliu/miniconda3/envs/mobipi/bin/python}"
GPU="${GPU:-0}"
BACKBONE_MODE="${BACKBONE_MODE:-general}"
DATA_DIR="${DATA_DIR:-${ROOT}/data/gam_delta_pose/libero_multisuite_even_odd_wide_4p64k}"
HF_DIR="${GAM_ROOT}/checkpoints_hf/3da-libero-gam"
CKPT_MAP="libero_spatial=${HF_DIR}/spatial/gam.pt,libero_object=${HF_DIR}/object/gam.pt,libero_goal=${HF_DIR}/goal/gam.pt,libero_10=${HF_DIR}/long/gam.pt"
if [[ "${BACKBONE_MODE}" == "general" ]]; then
  CHECKPOINT="${CHECKPOINT:-${ROOT}/checkpoints/gam_delta_pose/libero_multisuite_general_wide_gate_grid4_4p64k.pt}"
  FEATURE_CACHE="${FEATURE_CACHE:-${DATA_DIR}/gam_robotview_spatial_grid4_proj128_general_features.pt}"
  BACKBONE_ARGS=(--gam-policy-ckpt "${HF_DIR}/pretrained/pretrained-gam.pt")
elif [[ "${BACKBONE_MODE}" == "suiteaware" ]]; then
  CHECKPOINT="${CHECKPOINT:-${ROOT}/checkpoints/gam_delta_pose/libero_multisuite_suiteaware_wide_gate_grid4_4p64k.pt}"
  FEATURE_CACHE="${FEATURE_CACHE:-${DATA_DIR}/gam_robotview_spatial_grid4_proj128_suiteaware_features.pt}"
  BACKBONE_ARGS=(--gam-policy-ckpt-map "${CKPT_MAP}")
else
  echo "BACKBONE_MODE must be general or suiteaware, got ${BACKBONE_MODE}" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${GPU}"
export LIBERO_CONFIG_PATH="${GAM_ROOT}/.libero_config_da3"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${GPU}"
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${GAM_ROOT}/.gam_eval_deps:${GAM_ROOT}/LIBERO:${GAM_ROOT}/src:${ROOT}:${PYTHONPATH:-}"
cd "${ROOT}"

"${PYTHON_BIN}" scripts/train_gam_delta_pose_head.py \
  --data-dir "${DATA_DIR}" --output "${CHECKPOINT}" --feature-cache "${FEATURE_CACHE}" \
  "${BACKBONE_ARGS[@]}" \
  --cameras robot0_robotview --feature-mode spatial_grid \
  --spatial-grid-size 4 --spatial-projection-dim 128 --hidden-dim 512 --extract-batch-size 2 \
  --target-xy-scale 1.0 --target-yaw-scale-degrees 180 \
  --train-continue-gate --gate-hidden-dim 128 --gate-loss-weight 0.25 \
  --gate-stop-xy-m 0.02 --gate-stop-yaw-degrees 2 \
  --epochs 500 --patience 60 --seed 20260731

"${PYTHON_BIN}" scripts/eval_gam_delta_pose_adaptive_sim.py \
  --checkpoint "${CHECKPOINT}" --split test --samples-per-task 5 \
  --max-refines 6 --min-refines 1 --gate-threshold 0.5 \
  --output "${ROOT}/results/gam_delta_pose_multisuite_${BACKBONE_MODE}_adaptive_5pertask.jsonl" \
  --render-gpu-device-id "${GPU}"
