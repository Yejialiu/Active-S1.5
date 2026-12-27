#!/usr/bin/env bash
set -euo pipefail

NWMM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/yjliu/miniconda3/envs/mobipi/bin/python}"

# Default teacher: BO logs with paired local RGB observations and candidate poses.
DEFAULT_RUN_ROOT="${NWMM_ROOT}/runs/rich_rgb_bo_5scene_1ep_b25_i25_cuda126_fixedpaths/CloseSingleDoor/mobipi_wo-det_ninit-25/bc_xfmr"
LOCAL_LOG_DIR="${LOCAL_LOG_DIR:-${DEFAULT_RUN_ROOT}/layout1_style1_seed1,${DEFAULT_RUN_ROOT}/layout4_style4_seed1,${DEFAULT_RUN_ROOT}/layout7_style7_seed1,${DEFAULT_RUN_ROOT}/layout8_style8_seed1,${DEFAULT_RUN_ROOT}/layout9_style9_seed1}"
MOBIPI_LOG_DIR="${MOBIPI_LOG_DIR:-${LOCAL_LOG_DIR}}"
if [[ -n "${EXTRA_LOG_DIRS:-}" ]]; then
  LOCAL_LOG_DIR="${LOCAL_LOG_DIR},${EXTRA_LOG_DIRS}"
  MOBIPI_LOG_DIR="${MOBIPI_LOG_DIR},${EXTRA_LOG_DIRS}"
fi

IMAGE_ENCODER="${IMAGE_ENCODER:-vjepa2_ac_droid}"
PRETRAINED_MODEL_NAME="${PRETRAINED_MODEL_NAME:-${IMAGE_ENCODER}}"
OUTPUT="${OUTPUT:-${NWMM_ROOT}/checkpoints/close_single_door_scene1/${IMAGE_ENCODER}_delta_pose_wm_clipped_mixed5.pt}"
FREEZE_FLAG=()
if [[ "${FREEZE_PRETRAINED_IMAGE_ENCODER:-1}" == "1" ]]; then
  FREEZE_FLAG=(--freeze-pretrained-image-encoder)
fi
SUCCESS_POSE_FLAG=()
if [[ -n "${SUCCESS_POSE_JSON:-}" ]]; then
  SUCCESS_POSE_FLAG=(--success-pose-json "${SUCCESS_POSE_JSON}")
fi

cd "${NWMM_ROOT}"
"${PYTHON_BIN}" scripts/train_pose_jepa.py \
  --input-modality image \
  --image-encoder "${IMAGE_ENCODER}" \
  --pretrained-model-name "${PRETRAINED_MODEL_NAME}" \
  --local-log-dir "${LOCAL_LOG_DIR}" \
  --mobipi-log-dir "${MOBIPI_LOG_DIR}" \
  --output "${OUTPUT}" \
  --image-size "${IMAGE_SIZE:-256}" \
  --target-frame robot_delta \
  --teacher-pose-source "${TEACHER_POSE_SOURCE:-first}" \
  "${SUCCESS_POSE_FLAG[@]}" \
  --score-weight-temperature "${SCORE_WEIGHT_TEMPERATURE:-0.05}" \
  --delta-max-xy-step "${DELTA_MAX_XY_STEP:-0.30}" \
  --delta-max-theta-step-deg "${DELTA_MAX_THETA_STEP_DEG:-20}" \
  --top-k "${TOP_K:-8}" \
  --repeat "${REPEAT:-128}" \
  --num-candidates "${NUM_CANDIDATES:-16}" \
  --theta-weight "${THETA_WEIGHT:-0.25}" \
  --diversity-loss-weight "${DIVERSITY_LOSS_WEIGHT:-0.03}" \
  --diversity-temperature "${DIVERSITY_TEMPERATURE:-0.10}" \
  --best-pose-loss-weight "${BEST_POSE_LOSS_WEIGHT:-1.0}" \
  --first-pose-loss-weight "${FIRST_POSE_LOSS_WEIGHT:-1.0}" \
  --epochs "${EPOCHS:-100}" \
  --batch-size "${BATCH_SIZE:-4}" \
  --lr "${LR:-1e-4}" \
  --seed "${SEED:-1}" \
  "${FREEZE_FLAG[@]}"
