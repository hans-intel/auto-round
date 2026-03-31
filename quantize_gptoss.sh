#!/usr/bin/env bash
set -euo pipefail

export http_proxy="${http_proxy:-http://proxy-dmz.intel.com:912}"
export https_proxy="${https_proxy:-http://proxy-dmz.intel.com:912}"
export HTTP_PROXY="${HTTP_PROXY:-$http_proxy}"
export HTTPS_PROXY="${HTTPS_PROXY:-$https_proxy}"

MODEL_NAME="${MODEL_NAME:-/model/gpt-oss-120b-mxfp4}"
DATASET="${DATASET:-/data/gpt-oss-120b/calib/compliance_unique_sampled1024.parquet}"
DATASET_COLUMN="${DATASET_COLUMN:-text_input}"
OUTPUT_DIR="${OUTPUT_DIR:-/tmp/gpt-oss-120b-w4g128-auto-gptq-cpu}"
FORMAT="${FORMAT:-auto_gptq}"
BITS="${BITS:-4}"
GROUP_SIZE="${GROUP_SIZE:-128}"
NUM_SAMPLES="${NUM_SAMPLES:-1}"
ITERS="${ITERS:-0}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MAX_LENGTH="${MAX_LENGTH:-128}"
DEVICE_MAP="${DEVICE_MAP:-cpu}"
WATCHDOG_SECONDS="${WATCHDOG_SECONDS:-300}"
HEARTBEAT_SECONDS="${HEARTBEAT_SECONDS:-30}"
PRELOAD_DEVICE_MAP="${PRELOAD_DEVICE_MAP:-cpu}"
EXTRA_ARGS=("$@")

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

cd "$SCRIPT_DIR"

PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}" \
python -u "$SCRIPT_DIR/quantize_autoround_gptoss.py" \
  --model_name "$MODEL_NAME" \
  --dataset "$DATASET" \
  --dataset_column "$DATASET_COLUMN" \
  --output_dir "$OUTPUT_DIR" \
  --format "$FORMAT" \
  --bits "$BITS" \
  --group_size "$GROUP_SIZE" \
  --num_samples "$NUM_SAMPLES" \
  --iters "$ITERS" \
  --batch_size "$BATCH_SIZE" \
  --max_length "$MAX_LENGTH" \
  --device_map "$DEVICE_MAP" \
  --trust_remote_code \
  --disable_opt_rtn \
  --preload_model \
  --sym \
  --preload_device_map "$PRELOAD_DEVICE_MAP" \
  --watchdog_seconds "$WATCHDOG_SECONDS" \
  --heartbeat_seconds "$HEARTBEAT_SECONDS" \
  "${EXTRA_ARGS[@]}"
