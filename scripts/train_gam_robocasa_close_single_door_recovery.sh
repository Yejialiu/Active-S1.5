#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GAM_ROOT="$ROOT/vendor/Geometric-Action-Model"
PYTHON_BIN="${PYTHON:-/home/yjliu/miniconda3/envs/mobipi/bin/python}"
CONFIG="${GAM_ROBOCASA_CONFIG:-configs/training/robocasa_close_single_door/gam_chunk16_short.yaml}"
SOURCE_CKPT="${GAM_ROBOCASA_RECOVERY_CKPT:-$GAM_ROOT/runs/gam_robocasa_close_single_door_short_2k/robot-20260720-185514/checkpoints/0002000.pt}"
RESULTS_DIR="${GAM_ROBOCASA_RESULTS_DIR:-$ROOT/runs/gam_robocasa_close_single_door_recovery}"
MAX_STEPS="${GAM_ROBOCASA_MAX_STEPS:-20000}"
UNFREEZE_PREDICTOR="${GAM_ROBOCASA_UNFREEZE_PREDICTOR:-true}"
GRAD_ACCUM_STEPS="${GAM_ROBOCASA_GRAD_ACCUM_STEPS:-8}"
PREDICTOR_LR_MULT="${GAM_ROBOCASA_PREDICTOR_LR_MULT:-2.0}"
ACTION_ONLY_LOW_MEMORY="${GAM_ROBOCASA_ACTION_ONLY_LOW_MEMORY:-false}"
EVAL_EVERY="${GAM_ROBOCASA_EVAL_EVERY:-500}"
CKPT_EVERY="${GAM_ROBOCASA_CKPT_EVERY:-$EVAL_EVERY}"

if [[ "$ACTION_ONLY_LOW_MEMORY" == "true" ]]; then
  SHARE_TEACHER_STUDENT=true
  LAMBDA_FEAT_FUTURE=0.0
else
  SHARE_TEACHER_STUDENT=false
  LAMBDA_FEAT_FUTURE=1.0
fi

if [[ "$UNFREEZE_PREDICTOR" == "true" ]]; then
  FREEZE_PREDICTOR=false
  ACTION_SOURCE=refine
  LAMBDA_ACTION_DIRECT=0.0
  LAMBDA_ACTION_REFINE=1.0
else
  FREEZE_PREDICTOR=true
  ACTION_SOURCE=direct
  LAMBDA_ACTION_DIRECT=1.0
  LAMBDA_ACTION_REFINE=0.0
fi

if [[ ! -f "$SOURCE_CKPT" ]]; then
  echo "Missing recovery checkpoint: $SOURCE_CKPT" >&2
  exit 2
fi

export DA3_ROOT="$ROOT"
export PYTHONPATH="$GAM_ROOT/src:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cd "$GAM_ROOT"
"$PYTHON_BIN" src/train_robot.py \
  --config "$CONFIG" \
  --single-gpu \
  --ckpt "$SOURCE_CKPT" \
  --reset-schedule \
  --reset-optimizer-state \
  --refresh-action-stats \
  --results-dir "$RESULTS_DIR" \
  --set training.max_steps="$MAX_STEPS" \
  --set training.global_batch_size="$GRAD_ACCUM_STEPS" \
  --set training.grad_accum_steps="$GRAD_ACCUM_STEPS" \
  --set training.predictor_lr_mult="$PREDICTOR_LR_MULT" \
  --set training.eval_every="$EVAL_EVERY" \
  --set training.ckpt_every="$CKPT_EVERY" \
  --set training.freeze_future_predictor="$FREEZE_PREDICTOR" \
  --set training.share_teacher_student_for_action_only="$SHARE_TEACHER_STUDENT" \
  --set training.lambda_action_direct="$LAMBDA_ACTION_DIRECT" \
  --set training.lambda_action_refine="$LAMBDA_ACTION_REFINE" \
  --set predictor.lambda_feat_future="$LAMBDA_FEAT_FUTURE" \
  --set predictor.rollout_action_source="$ACTION_SOURCE" \
  --set predictor.H_choices='[1]' \
  --set predictor.H_weights='[1.0]' \
  --set predictor.deep_gradient_checkpointing=true \
  --set dataset.uniform_action_sampling=true \
  --set dataset.action_stats_samples=-1 \
  --set dataset.proprio_stats_samples=-1
