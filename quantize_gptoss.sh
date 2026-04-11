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
NUM_SAMPLES="${NUM_SAMPLES:-128}"
ITERS="${ITERS:-200}"
BATCH_SIZE="${BATCH_SIZE:-16}"
MAX_LENGTH="${MAX_LENGTH:-2048}"
IGNORE_LAYERS="${IGNORE_LAYERS:-self_attn,router,lm_head}"
DEVICE_MAP="${DEVICE_MAP:-cpu}"
WATCHDOG_SECONDS="${WATCHDOG_SECONDS:-300}"
HEARTBEAT_SECONDS="${HEARTBEAT_SECONDS:-30}"
PRELOAD_MODEL="${PRELOAD_MODEL:-1}"
PRELOAD_DEVICE_MAP="${PRELOAD_DEVICE_MAP:-cpu}"
PRELOAD_TORCH_DTYPE="${PRELOAD_TORCH_DTYPE:-auto}"
EXTRA_ARGS=("$@")

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

cd "$SCRIPT_DIR"

PYTHON_ARGS=(
  --model_name "$MODEL_NAME"
  --dataset "$DATASET"
  --dataset_column "$DATASET_COLUMN"
  --output_dir "$OUTPUT_DIR"
  --format "$FORMAT"
  --bits "$BITS"
  --group_size "$GROUP_SIZE"
  --num_samples "$NUM_SAMPLES"
  --iters "$ITERS"
  --batch_size "$BATCH_SIZE"
  --max_length "$MAX_LENGTH"
  --ignore_layers "$IGNORE_LAYERS"
  --device_map "$DEVICE_MAP"
  --trust_remote_code
  --disable_opt_rtn
  --sym
  --watchdog_seconds "$WATCHDOG_SECONDS"
  --heartbeat_seconds "$HEARTBEAT_SECONDS"
)

if [[ "$PRELOAD_MODEL" == "1" ]]; then
  PYTHON_ARGS+=(
    --preload_model
    --preload_device_map "$PRELOAD_DEVICE_MAP"
    --preload_torch_dtype "$PRELOAD_TORCH_DTYPE"
  )
fi

PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}" \
python -u "$SCRIPT_DIR/quantize_autoround_gptoss.py" \
  "${PYTHON_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"
