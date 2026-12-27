#!/usr/bin/env bash
set -euo pipefail

NWMM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MOBIPI_ROOT="${NWMM_ROOT}/vendor/mobipi"
PYTHON_BIN="${PYTHON_BIN:-/home/yjliu/miniconda3/envs/mobipi/bin/python}"
NUM_EPISODES="${NUM_EPISODES:-10}"
SEED="${SEED:-1}"
ENV_SEEDS="${ENV_SEEDS:-0,1,2,3,4,5,6,7,8,9}"
LOG_ROOT="${LOG_ROOT:-${NWMM_ROOT}/runs/policy_feasibility_default_pose_${NUM_EPISODES}ep}"
OUTPUT="${OUTPUT:-${NWMM_ROOT}/results/generalization/policy_feasibility_default_pose_${NUM_EPISODES}ep.json}"

cd "${MOBIPI_ROOT}/mobipi/eval"
PYTHONPATH="${MOBIPI_ROOT}:${MOBIPI_ROOT}/external/robocasa:${MOBIPI_ROOT}/external/robomimic:${MOBIPI_ROOT}/external/mimicgen:${NWMM_ROOT}" \
  "${PYTHON_BIN}" eval_baseline.py \
    --env_name CloseSingleDoor \
    --layout_id -1 \
    --seed "${SEED}" \
    --env_seeds "${ENV_SEEDS}" \
    --num_episodes "${NUM_EPISODES}" \
    --baseline_name vanilla_policy \
    --randomize_base_init_pose 0.00 \
    --log_root_dir "${LOG_ROOT}"

cd "${NWMM_ROOT}"
"${PYTHON_BIN}" scripts/audit_policy_feasibility.py \
  --log-root "${LOG_ROOT}" \
  --layouts 1,4,7,8,9 \
  --output "${OUTPUT}"
