#!/usr/bin/env bash
# Peak prompt-processing recipe for Amazon-FMR/Ergo on 4x AMD Instinct MI325X (gfx942).
# Enables online PTPC FP8 dense projections (ERGO_FP8_DENSE=1), FP8 KV cache (8.64x 1M capacity),
# QuickReduce INT8 prefill collectives, and 16,384 batched tokens (non-speculative).
# Verified results:
#   - Cold 32K TTFT:  3.30 s (9,944 input tok/s)
#   - Cold 128K TTFT: 14.55 s (9,011 input tok/s)
#   - Cold 1M TTFT:   207.61 s (5,051 input tok/s, 1/1 needle, 22.0 ms tail decode step)
# Note: Do not combine --kv-cache-dtype fp8 with TRITON_ATTN DSpark drafting on gfx942
# (uncalibrated e4m3fnuz KV cache degrades draft acceptance).
set -euo pipefail

WORK_DIR=${ERGO_WORK_DIR:-/workspace/ergo-rocm}
MODEL_DIR=${ERGO_MODEL_DIR:-/workspace/ergo/model}
VLLM_BIN=${VLLM_BIN:-"$WORK_DIR/env/bin/vllm"}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
MAX_LEN=${MAX_LEN:-1048576}
GPU_UTIL=${GPU_UTIL:-0.90}
MAX_SEQS=${MAX_SEQS:-128}

export VLLM_USE_RUST_FRONTEND=0
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export OMP_NUM_THREADS=3
export VLLM_ROCM_USE_AITER=1
export VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT8
export VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16=1
export VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=32
export VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB=512
export ERGO_FP8_DENSE=1

exec "$VLLM_BIN" serve "$MODEL_DIR" \
  --host "$HOST" --port "$PORT" \
  --served-model-name Amazon-FMR/Ergo \
  --tensor-parallel-size 4 --enable-expert-parallel --distributed-executor-backend mp \
  --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GPU_UTIL" --max-num-seqs "$MAX_SEQS" \
  --max-num-batched-tokens 16384 --long-prefill-token-threshold 512 --dtype bfloat16 \
  --attention-backend ROCM_AITER_UNIFIED_ATTN --kv-cache-dtype fp8 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,16,24,32,48,64,96,128],"max_decode_cudagraph_capture_tokens":800}' \
  --enable-prefix-caching --enable-prompt-tokens-details \
  --disable-uvicorn-access-log \
  --enable-auto-tool-choice --tool-call-parser ergo --reasoning-parser ergo
