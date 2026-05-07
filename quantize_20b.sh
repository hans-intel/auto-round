MODEL_NAME=/model/gpt-oss-20b-mxfp4 \
FORMAT=auto_round \
NUM_SAMPLES=128 \
ITERS=200 \
MAX_LENGTH=2048 \
GROUP_SIZE=128 \
OUTPUT_DIR=/model/gpt-oss-20b-int4-auto-gptq-g128 \
BATCH_SIZE=1 \
DEVICE_MAP=xpu \
PRELOAD_DEVICE_MAP=xpu \
./quantize_gptoss.sh --pack_samples --low_gpu_mem_usage |& tee
log-gptgpt-oss-20b-int4-auto-gptq-g128-n128-l2048-iter200-2.log
