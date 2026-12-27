#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GAM_ROOT="$ROOT/vendor/Geometric-Action-Model"
PYTHON_BIN="${PYTHON:-/home/yjliu/miniconda3/envs/mobipi/bin/python}"

export DA3_ROOT="$ROOT"
export PYTHONPATH="$GAM_ROOT/src:${PYTHONPATH:-}"

DATASET="$ROOT/data/gam_robocasa/CloseSingleDoor/close_single_door_gam.hdf5"
if [[ ! -f "$DATASET" ]]; then
  "$PYTHON_BIN" "$ROOT/scripts/prepare_gam_robocasa_close_single_door.py"
else
  echo "Using existing GAM RoboCasa dataset: $DATASET" >&2
fi

if [[ -z "${GAM_ROBOCASA_STAGE1_CKPT:-}" ]]; then
  PRETRAINED="$ROOT/vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/pretrained/pretrained-gam.pt"
  if [[ -f "$PRETRAINED" ]]; then
    export GAM_ROBOCASA_STAGE1_CKPT="$PRETRAINED"
  else
    export GAM_ROBOCASA_STAGE1_CKPT="$ROOT/vendor/Geometric-Action-Model/checkpoints/track4world_da3.pth"
    echo "WARN: pretrained-gam.pt not found; smoke will initialize from DA3 base: $GAM_ROBOCASA_STAGE1_CKPT" >&2
  fi
fi

cd "$GAM_ROOT"
"$PYTHON_BIN" src/train_robot.py \
  --config configs/training/robocasa_close_single_door/gam_chunk16_smoke.yaml \
  --single-gpu \
  --results-dir "$ROOT/runs/gam_robocasa_close_single_door_smoke"
