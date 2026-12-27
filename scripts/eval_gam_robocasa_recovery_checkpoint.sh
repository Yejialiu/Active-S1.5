#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: $0 CHECKPOINT [RESULTS_DIR]" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GAM_ROOT="$ROOT/vendor/Geometric-Action-Model"
PYTHON_BIN="${PYTHON:-/home/yjliu/miniconda3/envs/mobipi/bin/python}"
CONFIG="${GAM_ROBOCASA_CONFIG:-configs/training/robocasa_close_single_door/gam_chunk16_short.yaml}"
CHECKPOINT="$(realpath "$1")"
STEP="$(basename "$CHECKPOINT" .pt)"
RESULTS_DIR="$(realpath -m "${2:-$ROOT/runs/gam_robocasa_recovery_eval_${STEP}}")"
ACTION_SOURCE="${GAM_ROBOCASA_EVAL_ACTION_SOURCE:-refine}"
EVAL_MASK_KEY="${GAM_ROBOCASA_EVAL_MASK_KEY:-close_single_door_eval_layout_6}"

if [[ "$ACTION_SOURCE" == "direct" ]]; then
  LAMBDA_ACTION_DIRECT=1.0
else
  ACTION_SOURCE=refine
  LAMBDA_ACTION_DIRECT=0.0
fi

export DA3_ROOT="$ROOT"
export PYTHONPATH="$GAM_ROOT/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cd "$GAM_ROOT"
"$PYTHON_BIN" src/train_robot.py \
  --config "$CONFIG" \
  --single-gpu \
  --ckpt "$CHECKPOINT" \
  --eval-only \
  --refresh-action-stats \
  --results-dir "$RESULTS_DIR" \
  --set training.freeze_future_predictor=false \
  --set training.lambda_action_direct="$LAMBDA_ACTION_DIRECT" \
  --set training.lambda_action_refine=1.0 \
  --set training.eval_action_source="$ACTION_SOURCE" \
  --set predictor.rollout_action_source="$ACTION_SOURCE" \
  --set predictor.H_choices='[1]' \
  --set predictor.H_weights='[1.0]' \
  --set predictor.deep_gradient_checkpointing=true \
  --set dataset.hdf5_eval_mask_key="$EVAL_MASK_KEY" \
  --set dataset.eval_window_stride="${GAM_ROBOCASA_EVAL_WINDOW_STRIDE:-16}" \
  --set dataset.eval_start_only="${GAM_ROBOCASA_EVAL_START_ONLY:-false}"
