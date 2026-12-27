#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GAM_ROOT="$ROOT/vendor/Geometric-Action-Model"
PYTHON_BIN="${PYTHON:-/home/yjliu/miniconda3/envs/mobipi/bin/python}"
CONFIG="${GAM_ROBOCASA_CONFIG:-configs/training/robocasa_close_single_door/gam_chunk16_short.yaml}"
RESULTS_DIR="${GAM_ROBOCASA_RESULTS_DIR:-$ROOT/runs/gam_robocasa_close_single_door_short}"
MAX_STEPS="${GAM_ROBOCASA_MAX_STEPS:-1000}"

export DA3_ROOT="$ROOT"
export PYTHONPATH="$GAM_ROOT/src:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

DATASET="$ROOT/data/gam_robocasa/CloseSingleDoor/close_single_door_gam.hdf5"
if [[ ! -f "$DATASET" ]]; then
  "$PYTHON_BIN" "$ROOT/scripts/prepare_gam_robocasa_close_single_door.py"
fi

if [[ -z "${GAM_ROBOCASA_STAGE1_CKPT:-}" ]]; then
  export GAM_ROBOCASA_STAGE1_CKPT="$ROOT/vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/pretrained/pretrained-gam.pt"
fi
if [[ ! -f "$GAM_ROBOCASA_STAGE1_CKPT" ]]; then
  echo "Missing GAM_ROBOCASA_STAGE1_CKPT=$GAM_ROBOCASA_STAGE1_CKPT" >&2
  echo "Download with: hf download SeonghuJeon/3da-libero-gam pretrained/pretrained-gam.pt --local-dir vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam" >&2
  exit 2
fi

cd "$GAM_ROOT"
"$PYTHON_BIN" src/train_robot.py \
  --config "$CONFIG" \
  --single-gpu \
  --ckpt "$GAM_ROBOCASA_STAGE1_CKPT" \
  --refresh-action-stats \
  --reset-schedule \
  --results-dir "$RESULTS_DIR" \
  --set training.max_steps="$MAX_STEPS"
