# XPU AutoRound GPT-OSS Completion Guide

## Goal
Quantize GPT-OSS on XPU through layer 0 (and beyond) without out-of-resources/device-lost failures.

## What Is Already Done
- MoE staged offloading was removed because it did not provide critical-stage memory benefit and caused host CPU pressure.
- Token-chunked MoE forward is implemented and remains the main memory control lever.
- Sparse MoE execution remains available but defaults to off.
- Quant and backward telemetry exist, with heavy probes now gated by unified debug controls.
- Wrapper offload knobs that caused extra movement/churn are now defaulted off (`OFFLOAD_MINMAX`, `OFFLOAD_IDLE`).

## Minimal Runtime Knobs (Use These First)
- `AUTOROUND_XPU_MOE_TOKEN_CHUNK_SIZE`
  - Primary memory/performance control.
- `AUTOROUND_XPU_DEBUG`
  - `0`: minimal overhead for stability runs.
  - `1`: basic/root diagnostics.
  - `2`: heavy diagnostics (for short forensic runs).
- `AUTOROUND_XPU_DEBUG_LOG_INTERVAL`
  - Shared debug logging interval.

## Env Classification

### Important (effective for completion)
- `AUTOROUND_XPU_MOE_TOKEN_CHUNK_SIZE`
- `AUTOROUND_XPU_DEBUG`
- `AUTOROUND_XPU_DEBUG_LOG_INTERVAL`
- `AUTOROUND_XPU_BWD_MEM_DEBUG` (for forensic runs)
- `AUTOROUND_XPU_BWD_MEM_LOG_INTERVAL` (forensic resolution)
- `AUTOROUND_XPU_MOE_ACT_CKPT`
- `AUTOROUND_GPT_OSS_MXFP4_TO_BF16` (only when loading MXFP4 packed weights)

### Useful but diagnostic-only (not an optimization)
- `AUTOROUND_XPU_ROOTCAUSE_DEBUG_INTERVAL`
- `AUTOROUND_XPU_ROOTCAUSE_DEBUG_START_SEQ`
- `AUTOROUND_XPU_ROOTCAUSE_DEBUG_TOPK_INTERVAL`
- `AUTOROUND_XPU_DEBUG_PROBES`
- `AUTOROUND_XPU_LABEL_HWM_MIN_DELTA_MB`
- `AUTOROUND_XPU_QUANT_SAVEDSIZE_LOG_INTERVAL`
- `AUTOROUND_XPU_QUANT_SAVEDSIZE_MIN_MB`

### Low-impact or non-effective for this goal (keep off unless testing)
- `AUTOROUND_XPU_MOE_SPARSE_EXEC` (did not materially improve completion in current tests)
- Offload-related XPU envs in MoE/wrapper were removed from these modified core paths.

### Engineering/internal tuning knobs (only for targeted kernel experiments)
- `AUTOROUND_XPU_RECON_INPLACE`
- `AUTOROUND_XPU_RECON_CHUNK_ROWS`
- `AUTOROUND_XPU_CLAMP_CHUNK_ROWS`
- `AUTOROUND_XPU_PRE_ROUND_INPLACE`
- `AUTOROUND_XPU_PRE_ROUND_CHUNK_ROWS`
- `AUTOROUND_XPU_LOW_MEM_MATH`
- `AUTOROUND_XPU_EMPTY_CACHE_INTERVAL`
- `AUTOROUND_XPU_EMPTY_CACHE_THRESHOLD_GB`
- `AUTOROUND_XPU_TENSOR_PROFILE_INTERVAL`
- `AUTOROUND_XPU_TENSOR_PROFILE_LABEL_INTERVAL`
- `AUTOROUND_XPU_QDQ_MOVE_LOG_INTERVAL`

## Optional Knobs (Only If Needed)
- `AUTOROUND_XPU_MOE_ACT_CKPT`
- `AUTOROUND_XPU_MOE_SPARSE_EXEC`
- `AUTOROUND_GPT_OSS_MXFP4_TO_BF16`

## Recommended Operating Mode
1. Default long runs:
   - `AUTOROUND_XPU_DEBUG=0` or `1`
   - Choose chunk size by stability target (`32`, `24`, `16`)
2. Short forensic runs only:
   - `AUTOROUND_XPU_DEBUG=2`
   - Stop early once signal is collected
3. Return to `DEBUG=0/1` for throughput and completion attempts

## Known Risk Pattern
When heavy diagnostics are enabled for full runs, reserved memory can ramp much faster and trigger early OOM/device-lost.

## Practical Next Step
Run with `AUTOROUND_XPU_MOE_TOKEN_CHUNK_SIZE=32` and `AUTOROUND_XPU_DEBUG=1`, then compare:
- max `seq`
- max reserved memory
- final failing label (if any)

If needed, reduce chunk further (`24` or `16`) before adding more diagnostics.

## Appendix: Complete Env List In Modified Core Files

Scope of this appendix:
- `auto_round/data_type/int.py`
- `auto_round/modeling/fused_moe/gpt_oss.py`
- `auto_round/wrapper.py`
- `auto_round/compressors/base.py`

Environment variables read in this scope:
- `AUTOROUND_XPU_BWD_MEM_DEBUG`
- `AUTOROUND_XPU_CLAMP_CHUNK_ROWS`
- `AUTOROUND_XPU_DEBUG`
- `AUTOROUND_XPU_DEBUG_LOG_INTERVAL`
- `AUTOROUND_XPU_DEBUG_PROBES`
- `AUTOROUND_XPU_EMPTY_CACHE_INTERVAL`
- `AUTOROUND_XPU_EMPTY_CACHE_THRESHOLD_GB`
- `AUTOROUND_XPU_LABEL_HWM_MIN_DELTA_MB`
- `AUTOROUND_XPU_LOW_MEM_MATH`
- `AUTOROUND_XPU_MOE_ACT_CKPT`
- `AUTOROUND_XPU_MOE_SPARSE_EXEC`
- `AUTOROUND_XPU_MOE_TOKEN_CHUNK_SIZE`
- `AUTOROUND_XPU_PRE_ROUND_CHUNK_ROWS`
- `AUTOROUND_XPU_PRE_ROUND_INPLACE`
- `AUTOROUND_XPU_QUANT_SAVEDSIZE_LOG_INTERVAL`
- `AUTOROUND_XPU_QUANT_SAVEDSIZE_MIN_MB`
- `AUTOROUND_XPU_RECON_CHUNK_ROWS`
- `AUTOROUND_XPU_RECON_INPLACE`
- `AUTOROUND_XPU_ROOTCAUSE_DEBUG_INTERVAL`
- `AUTOROUND_XPU_ROOTCAUSE_DEBUG_START_SEQ`
- `AUTOROUND_XPU_ROOTCAUSE_DEBUG_TOPK_INTERVAL`
- `AUTOROUND_XPU_TENSOR_PROFILE_INTERVAL`
- `AUTOROUND_XPU_TENSOR_PROFILE_LABEL_INTERVAL`

Plus helper-gated envs in this scope:
- `AUTOROUND_GPT_OSS_MXFP4_TO_BF16`
- `AUTOROUND_XPU_MOE_MEM_LOG`
- `AUTOROUND_XPU_ROOTCAUSE_DEBUG`
- `AUTOROUND_XPU_LABEL_HWM_DEBUG`
- `AUTOROUND_XPU_OP_DELTA_DEBUG`
- `AUTOROUND_XPU_QUANT_SAVEDSIZE_DEBUG`
