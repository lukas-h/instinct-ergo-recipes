# instinct-ergo-recipes

ROCm (`gfx942`) kernels, vLLM overlay, launch recipes, and benchmark results for serving **Amazon Ergo** (`Amazon-FMR/Ergo` — 1.1T total / 55B active MXFP4 MoE, 1M context window) and its **DSpark** speculative draft model (`Amazon-FMR/Ergo-dspark`) on **4× AMD Instinct MI325X** GPUs.

Amazon's launch covered AWS Trainium and NVIDIA GPUs, and upstream vLLM's day-0 Ergo support (`vllm-project/vllm#71117`) shipped only an `nvidia/` implementation. We started 1 hour after launch, had Ergo running on 4× MI325X an hour later, and spent the next day profiling and tuning it down from **12.6 tok/s** and an **11.3-minute** 1M-token prompt to:

- **Cold 128K prompt:** `67.06 s → 14.55 s` (**9,011 input tok/s**, **4.61× faster**, 100% needle match)
- **Cold 1M prompt (`1,048,564` in + `12` out):** `678.3 s → 207.61 s` (**5,051 input tok/s**, **3.27× faster**, `22.0 ms` tail decode step)
- **32K long-context decode (`256 out`):** `76.8 → 157.0 tok/s`, ITL p95 cut **3×** (`78.0 → 26.0 ms`)
- **Single-stream coding (`640 out`):** `43.9 → 123.3–137.2 tok/s` greenfield (`153.2 tok/s` on refactoring with `k=8`)
- **64 concurrent streams:** `267.4 → 806.0 tok/s` sustained 5-min (`512/128`), `942.9 tok/s` burst (`128/32`), `1,156.8 tok/s` output-heavy (`128/256`)
- **Mixed interactive load (128K prefill + 1 short chat/s):** `0.624 s` short-chat p95 TTFT (`42/42` needles)

---

## Repository Layout

| Path | Description |
|---|---|
| [`rocm_adapter/`](rocm_adapter/) | Custom `gfx942` ROCm implementation (`rocm_model.py`, `experts.py`, `activation.py`, `overlay.py`, `upstream-files.json`) |
| [`recipes/install.sh`](recipes/install.sh) | Standalone setup script for a 4× MI325X ROCm container (pinned vLLM wheel, upstream Ergo overlay, checkpoints) |
| [`recipes/serve-production.sh`](recipes/serve-production.sh) | **Recommended lossless BF16 recipe** (`b=8192`, `k=4` DSpark over `TRITON_ATTN`, `QuickReduce INT8 >= 32 MiB`, fused Triton top-8 router, FP32 `split_k`) |
| [`recipes/serve-peak-prefill.sh`](recipes/serve-peak-prefill.sh) | **Peak prompt-processing recipe** (`b=16384`, `ERGO_FP8_DENSE=1`, `--kv-cache-dtype fp8` → `8.64×` 1M KV capacity, `14.55 s` 128K, `207.6 s` 1M, non-speculative) |
| [`recipes/serve-k8-refactor.sh`](recipes/serve-k8-refactor.sh) | **High-acceptance refactoring recipe** (`k=8` DSpark + `dspark_draft_topk=64` → `153.2 tok/s`) |
| [`benchmarks/`](benchmarks/) | SSE streaming & needle-retrieval benchmark (`benchmark.py`), smoke test (`check_chat.py`), and 4-GPU AllReduce + Layer-1 MoE microbenchmark (`microbench_allreduce_moe.py`) |
| [`baseline/`](baseline/) | **Non-speculative (no DSpark / no MTP) baselines** — initial vLLM bring-up vs tuned ROCm kernels across `c=1..64` and `4K..1M` context (`49.8–53.0 tok/s` single-stream, `1,007.2 agg tok/s` at `c=64`) |
| [`results/sprint-20261202/`](results/sprint-20261202/) | Raw JSONL benchmark outputs and microbenchmark logs from our 4× MI325X test runs |

---

## Quickstart (4× AMD Instinct MI325X)

Tested on **4× AMD Instinct MI325X (`gfx942`, CDNA3)** (256 GB HBM3e/GPU, 1 TB total HBM3e, 304 CUs/GPU, full-mesh 1-hop XGMI, ~1.2 TB free scratch space for checkpoints).

```bash
# 1. Install pinned ROCm vLLM wheel, apply gfx942 adapter, and download checkpoints
./recipes/install.sh

# 2. Launch the recommended lossless production server (TP=4 + EP=4, 1M context, DSpark k=4)
./recipes/serve-production.sh

# 3. Verify responses and run a 128K or 1M needle-retrieval benchmark
python3 benchmarks/check_chat.py
python3 benchmarks/benchmark.py --input 131072 --output 16 --concurrency 1 --tag cold-128k
python3 benchmarks/benchmark.py --input 1048564 --output 12 --concurrency 1 --tag cold-1m
```

---

## Optimization Progression (4× MI325X)

All measurements use independent pretokenized prompts with fresh needle codes, exact token-count verification, and streaming SSE timing.

| Stage | Single-Stream Coding (`640 out`) | 32K Decode (`256 out`, ITL p50 / p95) | 64-Stream `512/128` (Agg tok/s) | 64-Stream `128/32` (Agg tok/s) | `c=16` `128/32` (Agg / Stream) | Cold 128K TTFT (Input tok/s) | Cold 1M TTFT (Input tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Day 0: Standalone Torch/Triton** | 12.6 tok/s (2K max) | — | — | — | — | — | — |
| **Stage 1: Initial vLLM bring-up** | 43.9 tok/s (short) | — | 267.4 (`17.69 s` p95) | 293–323 | 81.8 / 7.9 | 67.06 s (`1,955/s`) | 678.3 s (`1,546/s`) |
| **Stage 2+3: Tuned `a16w4` + Local EP + DSpark `k=4`** | 106.6–124.1 tok/s | 76.8 tok/s (`39.3 / 78.0 ms`) | **806.0** (5-min, `1.07 s` p95) | 875.0 | 513.1 / 61.6 | 19.85 s (`6,603/s`) | 320.9 s (`3,267/s`) |
| **Stage 4A: Production Recipe (`serve-production.sh`)** | **123.3–137.2 tok/s** (`134.4` refactor) | **157.0 tok/s (`24.6 / 26.0 ms`)** | **802.7** (burst; mixed p95 **`0.624 s`**) | **942.9** | 505.3 / 56.6 | **18.28 s (`7,172/s`)** | — |
| **Stage 4B: Lossless `b=16384` + `k=4` (`topk=64`)** | 118.0–129.5 tok/s | 135.6 tok/s (`24.4 / 44.0 ms`) | 760.3 | 899.2 | — | **16.21 s (`8,085/s`)** | — |
| **Stage 4C: Peak Refactor (`serve-k8-refactor.sh`)** | 104.8–112.9 greenfield / **153.2 refactor** | 72.0 tok/s (`29.0 / 78.0 ms`) | 618.1 | 759.0 | — | — | — |
| **Stage 4D: Peak Prefill (`serve-peak-prefill.sh`)** | 53.0 tok/s (`19.05 ms` raw step) | — | — | — | — | **14.55 s (`9,011/s`)** *(32K: `3.30 s` = `9,944/s`)* | **207.61 s (`5,051/s`)** (`22.0 ms` tail ITL, `1/1` needle) |

---

## Key Technical Findings on AMD Instinct MI325X (`gfx942`)

### 1. Missing AITER `DEFAULT.json` Shapes Caused an 8× MoE Slowdown
Our initial vLLM run spent **83% of prefill** (`27.75 ms/layer` across 63 layers) inside `_moe_gemm_a16w4`. Because Ergo's shapes `(N=4096, K=8192)` and `(N=8192, K=4096)` were missing from AITER's `gfx942` config table, it fell back to `BLOCK_N=512, BLOCK_K=256, num_warps=8, num_stages=1`, overflowing VGPRs (~3% MFU).

Replacing global 256-expert routing with rank-local 64-expert `ep_sort_routing()` (zero host sync, static CUDA-graph shapes), sweeping `gfx942` `a16w4` tile configs, fusing `relu2` into `round_mx8`, and adding a single-pass `_gemv_fast` for `M < 4` sped up Layer-1 MoE by up to **7.82×**:

| Token Rows `M` | Old Triton (ms) | Untuned AITER (ms) | Tuned Local AITER (ms) | Speedup | Max Rel. Error |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.192 | — | 0.143 (`_gemv_fast`) | **1.34×** | `0.0` |
| 4 | 0.424 | — | **0.277** | **1.53×** | `6.6e-5` |
| 16 | 1.347 | 1.161 | **0.325** | **3.81×** | `7.7e-6` |
| 32 | 3.093 | 1.512 | **0.453** | **6.83×** | `1.0e-7` |
| 4,096 | — | 26.642 | **3.408** | **7.82×** | `8.1e-6` |
| 8,192 | — | 41.913 | **6.011** | **6.97×** | `1.0e-5` |
| 16,384 | — | 71.040 | **10.542** | **6.74×** | `1.4e-5` |

### 2. The 2-CU Long-Context Bug in DSpark (`78 ms → 26 ms` in 1 Flag)
At 32K context, decode slowed to `39.3 ms` median / `78.0 ms` p95 ITL (`76.8 tok/s`). Four-rank traces showed DSpark's default `ROCM_ATTN` dispatching `_fwd_kernel.kd` without split-KV: just **`1 × 2 = 2` workgroups across 304 CUs (0.66% occupancy!)**, spending **`13.61 ms`** (`83.8%` of the draft step).

Setting `"attention_backend": "TRITON_ATTN"` (3D split-KV) on DSpark while keeping target layers on `ROCM_AITER_UNIFIED_ATTN` immediately dropped 32K ITL p50 to **`24.55 ms`**, cut p95 **3×** (`78.0 → 26.0 ms`), jumped 32K throughput to **`157.0 tok/s`**, and lifted 128K decode tail from `42 → 76.7 tok/s`.

### 3. Fused Triton Top-8 Router + FP32 `SPLIT_K` MoE
- **Fused router (`_fused_route_topk8` in [`rocm_adapter/experts.py`](rocm_adapter/experts.py)):** Collapsed 6 PyTorch router ops (`sigmoid`, bias add, `topk`, gather, normalize, scale) into one 4-warp Triton kernel with **100% bit-exact top-8 expert IDs** (`max_diff <= 1.2e-7`), cutting 63-layer routing from `4.23 → 1.99 ms` at `M=5` and `4.71 → 2.24 ms` at `M=320`.
- **Independent up/down `a16w4` configs with FP32 `split_k`:** Using `split_k=4/2` for `M <= 8` and `2/1` for `M <= 16` cut 63-layer MoE from `12.84 → 11.25 ms` at `M=5` and `18.79 → 15.76 ms` at `M=9`. Accumulating partial K-sums in BF16 caused `8.5e-3` relative error; accumulating in **`torch.float32`** before summing dropped relative error to **`0.000000e+00`**.

### 4. 4-GPU XGMI AllReduce Shootout & EP Straggler Skew
On `M=8192` prefill chunks, `ncclDevKernel_Generic_2` consumed **39.1%** of wall time (`3.61 ms/call`): `2.17 ms` real XGMI transfer + **`1.44 ms` EP rank-imbalance wait** (e.g., Rank 1 received 81.6K rows vs Rank 0's 51.3K in Layer 1 — a `1.59×` natural routing skew).

Isolated 4-GPU XGMI benchmarks ([`results/sprint-20261202/part_a_allreduce.log`](results/sprint-20261202/part_a_allreduce.log)):

| Shape (Tensor Size) | PyNCCL | `AITER_CUSTOM` (Lamport) | `QuickReduce FP` | `QuickReduce INT8` (`0.77%` err) | `QuickReduce INT6` (`3.0%` err) |
|---|---:|---:|---:|---:|---:|
| `M=5` (80 KB / 160 KB) | 29.3 / 36.4 µs | **12.4 / 9.3 µs (2.4–3.9×)** | — | — | — |
| `M=320` (5 MB / 10 MB) | 88.9 / 145.0 µs | **78.1** / 156.9 µs | — | 84.9 / 158.7 µs | 68.1 / 130.2 µs |
| `M=8192` (128 MB / 256 MB) | 1.464 / 2.878 ms | — | 1.645 / 3.157 ms *(slower)* | **1.108 / 1.989 ms (1.32–1.45×)** | 0.875 / 1.569 ms |

Setting `VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=32` keeps all decode steps on lossless `AITER_CUSTOM` two-shot Lamport while automatically accelerating large prefill collectives with `QuickReduce INT8`. Skipping `torch.stack((res, shared))` above `num_tokens=2048` also eliminated `12 ms` of `CatArrayBatchedCopy` and `268 MiB` peak transient VRAM per chunk.

### 5. CDNA3 (`gfx942`) Traps & Dead Ends We Verified Live
- **`moe_gemm_a8w4`:** **2.4× slower** (`4.04 ms` vs `1.70 ms`) than tuned `a16w4` at `M=4096` because CDNA3 implements `e4m3fnuz` (bias 8) rather than MXFP8's `e4m3fn` (bias 7), forcing software emulation.
- **`ROCM_AITER_FA`:** Regressed `c=64` (`873 → 656 tok/s`) and triggered **2.7–13 s runtime `hipcc` JIT stalls** inside `pa_v1` whenever requests crossed a new `npar_loops` bucket (`3,084 ms` chat ITL p95). Stick with `ROCM_AITER_UNIFIED_ATTN`.
- **Online PTPC FP8 dense (`ERGO_FP8_DENSE=1`) + `--kv-cache-dtype fp8`:** Doubled KV capacity to **9.06M tokens (`8.64×` 1M)** and accelerated cold prefill to **`14.55 s` (128K)** and **`207.61 s` (1M)** with 100% target needle accuracy (Ergo applies QK-RMSNorm before caching). However, global FP8 KV collapsed DSpark's `TRITON_ATTN` acceptance from **`51.1% → 2.5%`**, and on memory-bound decode (`M=5`, `M=320`) dynamic per-token FP8 quant launch overhead made lossless BF16 dense both faster and cleaner.
- **Upstream `dspark_draft_topk` crash + MI325X tradeoff:** vLLM's `DSparkMarkovHead.apply_bias_gathered` crashed with a FP32/BF16 dtype mismatch inside `baddbmm_`; [`rocm_adapter/rocm_model.py`](rocm_adapter/rocm_model.py) includes an FP32-safe wrapper so `dspark_draft_topk` works cleanly. On MI325X, however, truncating to top-64 reduced acceptance by 4–10% for `<0.1 ms` speedup at `c=1`, so full-vocab Markov (`k=4`) wins overall.
- **Draft-length sweep (`k=3` vs `k=4` vs `k=5` vs `k=8`):** `k=3` reached `820.5` (`512/128`) and `1,156.8` (`128/256`) agg tok/s on 5-min sustained runs; `k=4` hit `806.0` / `1,079.4` with the best mixed-load latency (`0.624 s` p95); `k=8` peaked at `153.2 tok/s` on high-predictability code refactoring (`+4.1 ms/step` from activating ~16 vs ~10 local experts/GPU).

---

## Hardware Roofline: Why 4× MI325X Tops Out Around ~137–157 tok/s Single-Stream

At `k=4` (`M=5` verification tokens), each GPU reads ~10 distinct local routed MXFP4 experts/layer (`~22.4 GB`) plus dense BF16 weights (`~10.2 GB`) = **`~32.6 GB/GPU`** per step:
- Sustained HBM3e weight transfer (~4.5 TB/s): `~7.2 ms`
- 128× XGMI AllReduces (`~12 µs` wire + `~18 µs` Poisson EP straggler wait across 4 GPUs): `~3.8–4.0 ms`
- Fused router + `ep_sort` + `round_mx8` + `combine` + norms + 64-layer attention: `~6.0 ms`
- 5-layer DSpark draft step: `~2.5–4.5 ms`

Total physical step floor: **`~19–23 ms/step`** — confirmed experimentally by our **`19.05 ms` (`53.0 tok/s`)** raw non-speculative step. Reaching 400 tok/s on greenfield single-stream coding requires 8× MI325X or CDNA4 / MI350X (native hardware MXFP4 MFMA + higher HBM3e bandwidth).

---

## License

MIT — see [`LICENSE`](LICENSE). Model weights are subject to Amazon's respective checkpoint licenses (`Amazon-FMR/Ergo`, `Amazon-FMR/Ergo-dspark`).
