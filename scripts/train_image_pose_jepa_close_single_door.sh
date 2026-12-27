#!/usr/bin/env bash
set -euo pipefail

NWMM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/yjliu/miniconda3/envs/mobipi/bin/python}"

LOCAL_LOG_DIR="${LOCAL_LOG_DIR:-${NWMM_ROOT}/runs/logs_world_mobi_v3wm_realtime/CloseSingleDoor/world_mobi_v3wm_realtime/bc_xfmr/layout1_style1_seed1}"
MOBIPI_LOG_DIR="${MOBIPI_LOG_DIR:-${LOCAL_LOG_DIR}}"
OUTPUT="${OUTPUT:-${NWMM_ROOT}/checkpoints/close_single_door_scene1/jepa_wm_droid_image_pose_world_model.pt}"
IMAGE_ENCODER="${IMAGE_ENCODER:-jepa_wm_droid}"
PRETRAINED_MODEL_NAME="${PRETRAINED_MODEL_NAME:-${IMAGE_ENCODER}}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
GAM_REPO_DIR="${GAM_REPO_DIR:-${NWMM_ROOT}/vendor/Geometric-Action-Model}"
GAM_DA3_CKPT_PATH="${GAM_DA3_CKPT_PATH:-${GAM_REPO_DIR}/checkpoints/track4world_da3.pth}"
GAM_DA3_MODEL_NAME="${GAM_DA3_MODEL_NAME:-da3-giant}"
GAM_DA3_LEVEL="${GAM_DA3_LEVEL:-3}"
TARGET_FRAME="${TARGET_FRAME:-robot_delta}"
TEACHER_POSE_SOURCE="${TEACHER_POSE_SOURCE:-first}"
REPEAT="${REPEAT:-128}"
NUM_CANDIDATES="${NUM_CANDIDATES:-64}"
DIVERSITY_LOSS_WEIGHT="${DIVERSITY_LOSS_WEIGHT:-0.08}"
DIVERSITY_TEMPERATURE="${DIVERSITY_TEMPERATURE:-0.10}"
SCORE_WEIGHT_TEMPERATURE="${SCORE_WEIGHT_TEMPERATURE:-0.10}"
THETA_WEIGHT="${THETA_WEIGHT:-0.25}"
BEST_POSE_LOSS_WEIGHT="${BEST_POSE_LOSS_WEIGHT:-0.0}"
FIRST_POSE_LOSS_WEIGHT="${FIRST_POSE_LOSS_WEIGHT:-1.0}"
DELTA_MAX_XY_STEP="${DELTA_MAX_XY_STEP:-0.30}"
DELTA_MAX_THETA_STEP="${DELTA_MAX_THETA_STEP:-0.52}"
SUCCESS_POSE_FLAG=()
if [[ -n "${SUCCESS_POSE_JSON:-}" ]]; then
  SUCCESS_POSE_FLAG=(--success-pose-json "${SUCCESS_POSE_JSON}")
fi
FREEZE_FLAG=()
if [[ "${FREEZE_PRETRAINED_IMAGE_ENCODER:-0}" == "1" ]]; then
  FREEZE_FLAG=(--freeze-pretrained-image-encoder)
fi

cd "${NWMM_ROOT}"
"${PYTHON_BIN}" scripts/train_pose_jepa.py \
  --input-modality image \
  --image-encoder "${IMAGE_ENCODER}" \
  --pretrained-model-name "${PRETRAINED_MODEL_NAME}" \
  --gam-repo-dir "${GAM_REPO_DIR}" \
  --gam-da3-ckpt-path "${GAM_DA3_CKPT_PATH}" \
  --gam-da3-model-name "${GAM_DA3_MODEL_NAME}" \
  --gam-da3-level "${GAM_DA3_LEVEL}" \
  --local-log-dir "${LOCAL_LOG_DIR}" \
  --mobipi-log-dir "${MOBIPI_LOG_DIR}" \
  --output "${OUTPUT}" \
  --image-size "${IMAGE_SIZE}" \
  --target-frame "${TARGET_FRAME}" \
  --delta-max-xy-step "${DELTA_MAX_XY_STEP}" \
  --delta-max-theta-step "${DELTA_MAX_THETA_STEP}" \
  --teacher-pose-source "${TEACHER_POSE_SOURCE}" \
  --score-weight-temperature "${SCORE_WEIGHT_TEMPERATURE}" \
  --top-k 20 \
  --repeat "${REPEAT}" \
  --num-candidates "${NUM_CANDIDATES}" \
  --theta-weight "${THETA_WEIGHT}" \
  --diversity-loss-weight "${DIVERSITY_LOSS_WEIGHT}" \
  --diversity-temperature "${DIVERSITY_TEMPERATURE}" \
  --best-pose-loss-weight "${BEST_POSE_LOSS_WEIGHT}" \
  --first-pose-loss-weight "${FIRST_POSE_LOSS_WEIGHT}" \
  "${SUCCESS_POSE_FLAG[@]}" \
  --epochs "${EPOCHS:-300}" \
  --batch-size "${BATCH_SIZE:-8}" \
  --lr "${LR:-1e-3}" \
  --seed "${SEED:-1}" \
  "${FREEZE_FLAG[@]}"
