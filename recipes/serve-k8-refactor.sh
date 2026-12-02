#!/usr/bin/env bash
# High-acceptance single-stream refactoring recipe (k=8 DSpark + dspark_draft_topk=64).
# Verified: 153.2 tok/s on code refactoring (trades off ~10-20% on greenfield coding and c=64 vs k=4).
set -euo pipefail

WORK_DIR=${ERGO_WORK_DIR:-/workspace/ergo-rocm}
MODEL_DIR=${ERGO_MODEL_DIR:-/workspace/ergo/model}
DSPARK_DIR=${ERGO_DSPARK_DIR:-/workspace/ergo/dspark}
VLLM_BIN=${VLLM_BIN:-"$WORK_DIR/env/bin/vllm"}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
MAX_LEN=${MAX_LEN:-1048576}
GPU_UTIL=${GPU_UTIL:-0.90}
BATCH_TOKENS=${BATCH_TOKENS:-8192}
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
export ERGO_FP8_DENSE=0

exec "$VLLM_BIN" serve "$MODEL_DIR" \
  --host "$HOST" --port "$PORT" \
  --served-model-name Amazon-FMR/Ergo \
  --tensor-parallel-size 4 --enable-expert-parallel --distributed-executor-backend mp \
  --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GPU_UTIL" --max-num-seqs "$MAX_SEQS" \
  --max-num-batched-tokens "$BATCH_TOKENS" --long-prefill-token-threshold 512 --dtype bfloat16 \
  --attention-backend ROCM_AITER_UNIFIED_ATTN \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,16,24,32,48,64,96,128],"max_decode_cudagraph_capture_tokens":800}' \
  --speculative-config "{\"method\":\"dspark\",\"model\":\"$DSPARK_DIR\",\"num_speculative_tokens\":8,\"attention_backend\":\"TRITON_ATTN\",\"dspark_draft_topk\":64}" \
  --enable-prefix-caching --enable-prompt-tokens-details \
  --disable-uvicorn-access-log \
  --enable-auto-tool-choice --tool-call-parser ergo --reasoning-parser ergo
