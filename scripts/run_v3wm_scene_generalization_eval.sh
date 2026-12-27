#!/usr/bin/env bash
set -euo pipefail

NWMM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MOBIPI_ROOT="${NWMM_ROOT}/vendor/mobipi"
PYTHON_BIN="${PYTHON_BIN:-/home/yjliu/miniconda3/envs/mobipi/bin/python}"

SCENE_IDS="${SCENE_IDS:-1,4,7,8,9}"
NUM_EPISODES="${NUM_EPISODES:-10}"
SEED="${SEED:-1}"
SCRATCH_CKPT="${SCRATCH_CKPT:-${NWMM_ROOT}/checkpoints/close_single_door_scene1/pose_jepa_world_model.pt}"
PRETRAINED_CKPT="${PRETRAINED_CKPT:-}"
SUCCESS_CRITIC="${SUCCESS_CRITIC:-}"
WM_SELECT="${WM_SELECT:-medoid}"
POST_NAV_REFINE="${POST_NAV_REFINE:-0}"
SCRATCH_LOG_ROOT="${SCRATCH_LOG_ROOT:-${NWMM_ROOT}/runs/generalization_scratch}"
PRETRAINED_LOG_ROOT="${PRETRAINED_LOG_ROOT:-${NWMM_ROOT}/runs/generalization_pretrained}"
SUMMARY_JSON="${SUMMARY_JSON:-${NWMM_ROOT}/results/generalization/pretrained_vs_scratch_summary.json}"

if [[ -z "${PRETRAINED_CKPT}" ]]; then
  echo "Set PRETRAINED_CKPT to the fine-tuned pretrained-JEPA WM checkpoint before running."
  exit 2
fi

run_eval() {
  local ckpt="$1"
  local log_root="$2"
  local critic_args=()
  if [[ "${WM_SELECT}" == "critic" ]]; then
    if [[ -z "${SUCCESS_CRITIC}" ]]; then
      echo "Set SUCCESS_CRITIC when WM_SELECT=critic."
      exit 2
    fi
    critic_args=(--world_mobi_success_critic "${SUCCESS_CRITIC}")
  fi
  local refine_args=()
  if [[ "${POST_NAV_REFINE}" == "1" ]]; then
    refine_args=(--world_mobi_post_nav_refine)
  fi
  cd "${MOBIPI_ROOT}/mobipi/eval"
  PYTHONPATH="${MOBIPI_ROOT}:${MOBIPI_ROOT}/external/robocasa:${MOBIPI_ROOT}/external/robomimic:${MOBIPI_ROOT}/external/mimicgen:${NWMM_ROOT}" \
    "${PYTHON_BIN}" eval_mobipi.py \
      --env_name CloseSingleDoor \
      --scene_ids "${SCENE_IDS}" \
      --seed "${SEED}" \
      --num_episodes "${NUM_EPISODES}" \
      --world_mobi_v1_realtime \
      --world_mobi_variant v3wm \
      --world_mobi_wm_select "${WM_SELECT}" \
      --world_mobi_candidate_model "${ckpt}" \
      --log_root_dir "${log_root}" \
      --vis \
      "${refine_args[@]}" \
      "${critic_args[@]}"
}

run_eval "${SCRATCH_CKPT}" "${SCRATCH_LOG_ROOT}"
run_eval "${PRETRAINED_CKPT}" "${PRETRAINED_LOG_ROOT}"

cd "${NWMM_ROOT}"
"${PYTHON_BIN}" scripts/summarize_scene_success.py \
  --scratch-log-root "${SCRATCH_LOG_ROOT}" \
  --pretrained-log-root "${PRETRAINED_LOG_ROOT}" \
  --output "${SUMMARY_JSON}"
