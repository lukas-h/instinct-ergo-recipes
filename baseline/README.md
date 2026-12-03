# Non-Speculative Baselines (No DSpark / No MTP)

All measurements in this folder run **pure target-model decoding** on **4× AMD Instinct MI325X (`gfx942`)** (`TP=4 + EP=4`, 1,048,576 context window) with **no speculative decoding, no DSpark draft model, and no MTP**.

They isolate the exact gains from ROCm kernel and collective optimization before adding DSpark speculative drafting.

---

## Summary Table (No Speculative Decoding)

| Workload | Initial vLLM Baseline (`untuned AITER`, `b=4096`) | Tuned ROCm (`BF16`, `b=4096` / `b=8192`) | Tuned ROCm (`FP8 dense + FP8 KV`, `b=16384`) |
|---|---:|---:|---:|
| **Single stream (`c=1`, `128/128`)** | 43.9 tok/s (`0.147 s` TTFT) | **49.8 tok/s** (`20.08 ms` ITL, `0.070 s` TTFT) | — |
| **Single stream at 32K context** | — (`16.32 s` TTFT) | **48.0 tok/s** (`20.93 ms` ITL, `4.37 s` TTFT) | **53.0 tok/s** (`19.05 ms` ITL, `3.30 s` TTFT) |
| **Single stream at 128K context** | — (`67.06 s` TTFT) | **46.8 tok/s** (`21.57 ms` ITL, `19.64 s` TTFT) | **52.1 tok/s** (`19.38 ms` ITL, `14.55 s` TTFT) |
| **Single stream at 1M context (`1,048,564` in)** | ~35 tok/s (`678.3 s` TTFT) | — | **~45.5 tok/s** (`22.0 ms` median gap, `207.6 s` TTFT) |
| **Cold prefill TTFT (`4K / 32K / 128K / 1M`)** | `2.11 s / 16.32 s / 67.06 s / 678.3 s` | **`0.58 s / 4.37 s / 19.64 s`** / — | — / **`3.30 s / 14.55 s / 207.6 s`** |
| **`c=16` concurrent (`128/32`)** | 81.8 agg (`7.9/stream`) | **415.8 agg (`38.9/stream`, `26.3 ms` ITL)** | — |
| **`c=32` concurrent (`128/32` / `128/256`)** | 223.2 agg (`19.6/stream`) / — | **522.8 agg (`25.2/stream`)** / **675.4 agg (`22.2/stream`)** | — |
| **`c=64` concurrent (`128/32`)** | 293–323 agg (`6.8–7.8/stream`) | **872.6 agg (`25.7/stream`, `39.6 ms` ITL)** | — |
| **`c=64` concurrent (`512/128`)** | 267.4 agg (`6.1/stream`, `17.69 s` TTFT p95) | **640.0 agg (`12.8/stream`)** *(at `b=4096`)* | — |
| **`c=64` concurrent (`128/256`)** | — | **1,007.2 agg (`16.9/stream`)** *(at `b=4096`)* | — |

### What this separates
- **ROCm kernel + collective tuning alone** delivered all of the prefill speedups (`67.06 s → 14.55 s` on 128K, `678.3 s → 207.6 s` on 1M), eliminated the `c=16` cliff (`81.8 → 415.8 tok/s`), pushed `c=64` past **1,007 agg tok/s** (`128/256`) and **872.6 agg tok/s** (`128/32`), and lifted raw single-stream decode from `43.9 → 49.8–53.0 tok/s`.
- **Adding DSpark speculative decoding** (see root [`README.md`](../README.md)) multiplies single-stream decode ~2.5–3× from `~50–53 tok/s` up to **123–157 tok/s** and adds another ~15–25% on `c=64 (512/128)` (`640 → 806 tok/s`).

---

## Files in This Folder

- [`initial-vllm-sweep.jsonl`](initial-vllm-sweep.jsonl) — Initial vLLM bring-up (`c=1, 4, 16, 32, 64, 128`, showing the `c=16` cliff at `81.8 agg tok/s`)
- [`initial-vllm-warm.jsonl`](initial-vllm-warm.jsonl) — Initial vLLM warm runs (`c=64 128/32` 3×, `c=64 512/128` at `267.4 tok/s`, `c=1 128/128` at `43.9 tok/s` post-first-token)
- [`initial-vllm-cold-4k.jsonl`](initial-vllm-cold-4k.jsonl), [`initial-vllm-cold-32k.jsonl`](initial-vllm-cold-32k.jsonl), [`initial-vllm-cold-128k.jsonl`](initial-vllm-cold-128k.jsonl), [`initial-vllm-1m.jsonl`](initial-vllm-1m.jsonl) — Initial cold prefill curve (`2.11 s` / `16.32 s` / `67.06 s` / `678.3 s`)
- [`tuned-nospec-bf16-b4096.jsonl`](tuned-nospec-bf16-b4096.jsonl) — Tuned `gfx942` `a16w4` + local 64-expert EP + merged BF16 all-reduce (`b=4096`, no DSpark; includes `c=64 128/256` at `1,007.2 agg tok/s`)
- [`tuned-nospec-bf16-b8192.jsonl`](tuned-nospec-bf16-b8192.jsonl) — Same tuned BF16 stack at `b=8192`, no DSpark (`c=1` `49.8 tok/s`, `c=16` `415.8`, `c=64` `872.6`, `128K` `19.64 s`)
- Non-speculative FP8 peak prefill runs are also archived in [`../results/sprint-20261202/sprintD2-prefill-fp8-b16384.jsonl`](../results/sprint-20261202/sprintD2-prefill-fp8-b16384.jsonl) and [`../results/sprint-20261202/sprintD2-peak-1m.jsonl`](../results/sprint-20261202/sprintD2-peak-1m.jsonl).
