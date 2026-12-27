#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GAM_ROOT="$ROOT/vendor/Geometric-Action-Model"
LIBERO_ROOT="$GAM_ROOT/LIBERO"
DEPS_ROOT="$GAM_ROOT/.gam_eval_deps"
PYTHON_BIN="${PYTHON:-/home/yjliu/miniconda3/envs/mobipi/bin/python}"

GPU="${GAM_LIBERO_GPU:-7}"
TASK_IDS="${GAM_LIBERO_TASK_IDS:-}"
TRIALS="${GAM_LIBERO_TRIALS:-1}"
MAX_STEPS="${GAM_LIBERO_MAX_STEPS:-220}"
BASE_RADIUS="${GAM_LIBERO_RANDOM_BASE_RADIUS:-0}"
BASE_YAW_DEGREES="${GAM_LIBERO_RANDOM_BASE_YAW_DEGREES:-0}"
BASE_POSE_SEED="${GAM_LIBERO_RANDOM_BASE_SEED:-42}"
BASE_POSE_ATTEMPTS="${GAM_LIBERO_RANDOM_BASE_MAX_ATTEMPTS:-256}"
RUN_NAME="${GAM_LIBERO_RUN_NAME:-spatial_$(date +%Y%m%d-%H%M%S)}"
OUTPUT_DIR="${GAM_LIBERO_OUTPUT_DIR:-results/eval_libero_native_hf_spatial}"

CONFIG="${GAM_LIBERO_CONFIG:-checkpoints_hf/3da-libero-gam/spatial/config.yaml}"
CHECKPOINT="${GAM_LIBERO_CHECKPOINT:-checkpoints_hf/3da-libero-gam/spatial/gam.pt}"

for path in "$PYTHON_BIN" "$GAM_ROOT/$CONFIG" "$GAM_ROOT/$CHECKPOINT" \
  "$LIBERO_ROOT/setup.py" "$DEPS_ROOT/robosuite"; do
  if [[ ! -e "$path" ]]; then
    echo "Missing required GAM evaluation asset: $path" >&2
    exit 1
  fi
done

export CUDA_VISIBLE_DEVICES="$GPU"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="$GPU"
export PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH="$GAM_ROOT/.libero_config_da3"
export DA3_ROOT="$GAM_ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$DEPS_ROOT:$LIBERO_ROOT:$GAM_ROOT/src:${PYTHONPATH:-}"

args=(
  src/eval_libero_unified.py
  --config "$CONFIG"
  --ckpt "$CHECKPOINT"
  --stage 1
  --preset libero_original_20
  --suites libero_spatial
  --num-trials-per-task "$TRIALS"
  --max-steps "$MAX_STEPS"
  --num-steps-wait 10
  --action-horizon 1
  --action-repeat 1
  --policy-hz 20
  --history-horizon 1
  --rollout-decode-horizon 1
  --env-control-hz 20
  --camera-size 256
  --render-gpu-device-id "$GPU"
  --env-process-isolation
  --env-worker-timeout-sec 900
  --random-base-pose-radius "$BASE_RADIUS"
  --random-base-yaw-degrees "$BASE_YAW_DEGREES"
  --random-base-pose-seed "$BASE_POSE_SEED"
  --random-base-pose-max-attempts "$BASE_POSE_ATTEMPTS"
  --output-dir "$OUTPUT_DIR"
  --run-name "$RUN_NAME"
  --no-registry
  --trace-actions
  --rollout-debug-log
  --seed 42
  --env-seed 42
)

if [[ -n "$TASK_IDS" ]]; then
  args+=(--task-ids "$TASK_IDS")
fi

cd "$GAM_ROOT"
exec "$PYTHON_BIN" "${args[@]}"
