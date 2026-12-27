#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRIALS="${GAM_LIBERO_SWEEP_TRIALS:-5}"
GPU="${GAM_LIBERO_GPU:-7}"
SEED="${GAM_LIBERO_RANDOM_BASE_SEED:-20260722}"

run_condition() {
  local name="$1"
  local radius="$2"
  local yaw_degrees="$3"
  echo "[pose-sweep] condition=$name radius=$radius yaw_degrees=$yaw_degrees trials=$TRIALS"
  GAM_LIBERO_GPU="$GPU" \
  GAM_LIBERO_TASK_IDS=2 \
  GAM_LIBERO_TRIALS="$TRIALS" \
  GAM_LIBERO_RANDOM_BASE_RADIUS="$radius" \
  GAM_LIBERO_RANDOM_BASE_YAW_DEGREES="$yaw_degrees" \
  GAM_LIBERO_RANDOM_BASE_SEED="$SEED" \
  GAM_LIBERO_RUN_NAME="task2_pose_sweep_${name}_${TRIALS}trials" \
    bash "$ROOT/scripts/eval_gam_hf_libero_spatial.sh"
}

for radius in 0.1 0.2 0.3; do
  run_condition "xy_${radius}m" "$radius" 0
done

for yaw_degrees in 10 20 45; do
  run_condition "yaw_${yaw_degrees}deg" 0 "$yaw_degrees"
done
