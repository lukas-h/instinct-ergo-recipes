"""90-second MI325X Layer-1 + 4-GPU AllReduce sprint microbenchmark.

Part A (4-GPU): PyNCCL vs AITER_CUSTOM vs QuickReduce (FP/INT8/INT6/INT4) at M=5, 320, 8192.
Part B (1-GPU real Layer-1 weights):
  1. Fused Triton Router (_fused_route_topk8) vs PyTorch eager router (exactness + latency).
  2. _moe_gemm_a16w4 deep sweep (SPLIT_K, BM, BN, BK, warps, stages, mdim, group_m)
     independently for up_proj and down_proj at M=5, 6, 9, 320, 8192, 16384.
  3. Custom split-K MXFP4 GEMV prototype for M=1..9.
  4. BF16 vs FP8 (e4m3fnuz) dense linear (wqkv, wo, shared_up, shared_down) at M=5 and M=8192.
"""
import argparse
import json
import os
import sys
import time
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_route_topk8(
    Logits, Bias, Ids, Gates, scale, stride_m,
    E: tl.constexpr, TOP: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, E)
    logit = tl.load(Logits + tok * stride_m + cols).to(tl.float32)
    score = tl.sigmoid(logit)
    cur = score + tl.load(Bias + cols).to(tl.float32)
    r_idx = tl.arange(0, TOP)
    ids_vec = tl.zeros((TOP,), dtype=tl.int32)
    gates_vec = tl.zeros((TOP,), dtype=tl.float32)
    for r in tl.static_range(TOP):
        idx = tl.argmax(cur, axis=0).to(tl.int32)
        is_best = cols == idx
        g = tl.sum(tl.where(is_best, score, 0.0), axis=0)
        cur = tl.where(is_best, -float("inf"), cur)
        ids_vec = tl.where(r_idx == r, idx, ids_vec)
        gates_vec = tl.where(r_idx == r, g, gates_vec)
    gates_vec = (gates_vec / tl.sum(gates_vec, axis=0)) * scale
    tl.store(Ids + tok * TOP + r_idx, ids_vec)
    tl.store(Gates + tok * TOP + r_idx, gates_vec)


def fused_route(logits, bias, scale, top=8):
    m, e = logits.shape
    ids = torch.empty((m, top), dtype=torch.int32, device=logits.device)
    gates = torch.empty((m, top), dtype=torch.float32, device=logits.device)
    _fused_route_topk8[(m,)](logits, bias, ids, gates, scale, logits.stride(0), e, top, num_warps=4)
    return ids, gates


def bench_gpu(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def run_part_b():
    from safetensors import safe_open
    from aiter.ops.triton.moe.moe_routing.routing import (
        ExptData, RoutingData, _compute_expt_data_internal, _ep_sort_scratch, ep_sort_routing
    )
    from aiter.ops.triton._triton_kernels.moe.moe_op_gemm_a16w4 import _moe_gemm_a16w4 as _a16w4_kernel
    from aiter.ops.triton.moe.moe_op_gemm_a16w4 import should_upcast_indices
    from aiter.ops.triton.utils.device_info import get_num_xcds

    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rocm_adapter"))
    from activation import round_mx8
    from experts import a16w4_local_gemm, select_a16w4_configs, combine

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    model_dir = Path(os.environ.get("ERGO_MODEL_DIR", "/workspace/ergo/model"))
    idx = json.load(open(model_dir / "model.safetensors.index.json"))["weight_map"]
    prefix = "layers.1.feed_forward."
    tensors = {}
    for k in ("gate_kernel", "router_bias", "up_proj", "up_proj_scale", "down_proj", "down_proj_scale", "expert_output_norm.scale", "shared_up_proj", "shared_down_proj"):
        fk = prefix + k
        with safe_open(str(model_dir / idx[fk]), framework="pt", device="cpu") as f:
            t = f.get_tensor(fk)
            if k in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale", "expert_output_norm.scale"):
                t = t[:64]
            tensors[k] = t.to(device)

    gate_kernel = tensors["gate_kernel"].float()
    gate_bf16 = gate_kernel.bfloat16().contiguous()
    router_bias = tensors["router_bias"].float()
    up_w = tensors["up_proj"].transpose(1, 2)
    up_s = tensors["up_proj_scale"].transpose(1, 2)
    dn_w = tensors["down_proj"].transpose(1, 2)
    dn_s = tensors["down_proj_scale"].transpose(1, 2)
    scale = 2.8284271247461903
    local_ids = torch.arange(256, dtype=torch.int32, device=device)
    local_ids = torch.where((local_ids >= 0) & (local_ids < 64), local_ids, -1)
    _ep_sort_scratch(device, 128)

    print("=== PART B1: FUSED TRITON ROUTER ===")
    for M in (5, 6, 9, 64, 320, 8192):
        x = torch.randn((M, 8192), dtype=torch.bfloat16, device=device) * 0.5
        def ref_route():
            logits = x.float() @ gate_kernel
            scores = logits.sigmoid()
            ids = (scores + router_bias).topk(8, dim=-1).indices.to(torch.int32).contiguous()
            gates = scores.gather(1, ids.long())
            gates = ((gates / gates.sum(-1, keepdim=True)) * scale).contiguous()
            return ids, gates
        def opt_route_fp32():
            logits = x.float() @ gate_kernel
            return fused_route(logits, router_bias, scale, 8)
        def opt_route_bf16():
            logits = x @ gate_bf16
            return fused_route(logits, router_bias, scale, 8)

        r_ids, r_g = ref_route()
        o_ids, o_g = opt_route_fp32()
        b_ids, b_g = opt_route_bf16()
        exact_fp32 = bool(torch.equal(r_ids, o_ids))
        max_g_diff = (r_g - o_g).abs().max().item()
        bf16_id_match = (r_ids == b_ids).float().mean().item()
        t_ref = bench_gpu(ref_route, warmup=10, iters=40)
        t_fp32 = bench_gpu(opt_route_fp32, warmup=10, iters=40)
        t_bf16 = bench_gpu(opt_route_bf16, warmup=10, iters=40)
        print(json.dumps({
            "M": M,
            "ref_ms": round(t_ref, 4), "ref_63L_ms": round(t_ref * 63, 2),
            "fused_fp32_ms": round(t_fp32, 4), "fused_fp32_63L_ms": round(t_fp32 * 63, 2),
            "fused_bf16_ms": round(t_bf16, 4), "fused_bf16_63L_ms": round(t_bf16 * 63, 2),
            "exact_ids_fp32": exact_fp32, "max_g_diff": round(max_g_diff, 8),
            "bf16_id_match": round(bf16_id_match, 5),
        }), flush=True)

    print("\n=== PART B2: A16W4 SPLIT_K + INDEPENDENT UP/DOWN SWEEP ===")
    def run_a16w4_cfg(x_in, w_t, s_t, rd, tk, n_rows, bm, bn, bk, nw, ns, mdim, kp, wpe, grp_m, split_k):
        n = w_t.shape[2]
        k = x_in.shape[1]
        ex = rd.expt_data
        y_buf = torch.empty((split_k, n_rows, n), dtype=torch.bfloat16, device=x_in.device)
        grid_m = rd.n_blocks(n_rows, bm)
        grid_n = triton.cdiv(n, bn)
        _a16w4_kernel[(grid_m * grid_n * split_k,)](
            y_buf, y_buf.stride(0), y_buf.stride(1), y_buf.stride(2),
            x_in, x_in.stride(0), x_in.stride(1),
            w_t, w_t.stride(0), w_t.stride(1), w_t.stride(2),
            s_t, s_t.stride(0), s_t.stride(1), s_t.stride(2),
            None, None, None, n, k,
            tk, ex.hist, ex.token_offs_raw, ex.token_offs_pad[-1], ex.block_pid_map,
            None, grid_m, grid_n,
            False, 1.0, 1.0, 1, True, rd.n_expts_act, False,
            bm, bn, bk, grp_m, get_num_xcds(), None, k % bk == 0, k % bk, split_k,
            ".cg" if bm <= 32 else None,
            num_warps=nw, num_stages=ns,
            UPCAST_INDICES=should_upcast_indices(x_in, w_t, y_buf),
            waves_per_eu=wpe, matrix_instr_nonkdim=mdim, kpack=kp,
        )
        return y_buf.sum(0) if split_k > 1 else y_buf[0]

    for M in (5, 6, 9, 320, 8192):
        x = torch.randn((M, 8192), dtype=torch.bfloat16, device=device) * 0.5
        rx = round_mx8(x)
        logits = x.float() @ gate_kernel
        ids, gates = fused_route(logits, router_bias, scale, 8)
        n_gates = M * 8

        cur_up_cfg, cur_dn_cfg = select_a16w4_configs(M)
        bm_cur = cur_up_cfg[0]
        bufs_cur = _compute_expt_data_internal(64, n_gates, bm_cur, device)
        hist, tk, gi, gs, _, _ = ep_sort_routing(gates, ids, local_ids, 64, None, M, 8, n_gates, bufs_cur)
        ex = ExptData(hist[:64], bufs_cur[0], bufs_cur[1], bufs_cur[2])
        rd = RoutingData(block_m=bm_cur, gate_scal=gs, expt_hist=hist[:64], n_expts_tot=64, n_expts_act=8, expt_data=ex, topk_ids=ids)
        up_ref = a16w4_local_gemm(rx, up_w, up_s, rd, tk, n_gates, cur_up_cfg)
        rup = round_mx8(up_ref, relu2=True)
        t_cur_up = bench_gpu(lambda: a16w4_local_gemm(rx, up_w, up_s, rd, tk, n_gates, cur_up_cfg), warmup=5, iters=20)
        t_cur_dn = bench_gpu(lambda: a16w4_local_gemm(rup, dn_w, dn_s, rd, None, n_gates, cur_dn_cfg), warmup=5, iters=20)

        if M <= 16:
            cands = [
                # (bm, bn, bk, nw, ns, mdim, kp, wpe, grp_m, split_k)
                (16, 64, 256, 4, 2, 16, 2, 2, 4, 1),
                (16, 32, 256, 4, 2, 16, 2, 2, 4, 1),
                (16, 32, 256, 2, 2, 16, 2, 2, 4, 1),
                (16, 32, 512, 4, 2, 16, 2, 2, 4, 1),
                (16, 64, 512, 4, 2, 16, 2, 2, 4, 1),
                (16, 64, 256, 4, 2, 16, 2, 2, 4, 2),
                (16, 64, 256, 4, 2, 16, 2, 2, 4, 4),
                (16, 32, 256, 4, 2, 16, 2, 2, 4, 2),
                (16, 32, 256, 2, 2, 16, 2, 4, 4, 1),
                (16, 64, 256, 4, 1, 16, 2, 4, 4, 1),
                (16, 128, 256, 4, 2, 16, 2, 2, 4, 2),
                (16, 128, 256, 4, 2, 16, 2, 2, 4, 4),
            ]
        elif M <= 512:
            cands = [
                (32, 64, 256, 4, 2, 16, 2, 2, 4, 1),
                (32, 128, 128, 4, 2, 16, 2, 2, 4, 1),
                (32, 128, 256, 4, 2, 16, 2, 2, 4, 1),
                (32, 128, 256, 8, 2, 16, 2, 2, 4, 1),
                (16, 64, 256, 4, 2, 16, 2, 2, 4, 1),
                (16, 128, 256, 4, 2, 16, 2, 2, 4, 1),
                (32, 64, 256, 4, 2, 16, 2, 2, 4, 2),
                (32, 64, 512, 4, 2, 16, 2, 2, 4, 1),
                (32, 128, 128, 4, 2, 32, 2, 2, 4, 1),
            ]
        else:
            cands = [
                (64, 128, 128, 4, 2, 16, 2, 2, 4, 1),
                (64, 128, 256, 4, 2, 16, 2, 2, 4, 1),
                (64, 128, 256, 8, 2, 16, 2, 2, 4, 1),
                (64, 256, 128, 8, 2, 16, 2, 2, 4, 1),
                (64, 256, 128, 4, 2, 16, 2, 2, 4, 1),
                (64, 128, 128, 4, 2, 16, 2, 2, 8, 1),
                (64, 128, 128, 8, 2, 16, 2, 2, 4, 1),
                (128, 128, 128, 8, 2, 16, 2, 2, 4, 1),
                (128, 128, 128, 4, 2, 16, 2, 2, 4, 1),
                (128, 128, 64, 4, 2, 16, 2, 0, 4, 1),
                (128, 256, 64, 8, 2, 16, 2, 0, 4, 1),
                (64, 128, 128, 4, 2, 32, 2, 2, 4, 1),
                (128, 128, 128, 8, 2, 32, 2, 2, 4, 1),
            ]

        best_up = (t_cur_up, cur_cfg)
        best_dn = (t_cur_dn, cur_cfg)
        rd_cache = {bm_cur: (rd, tk)}
        for c in cands:
            bm = c[0]
            if bm not in rd_cache:
                b_i = _compute_expt_data_internal(64, n_gates, bm, device)
                h_i, tk_i, _, gs_i, _, _ = ep_sort_routing(gates, ids, local_ids, 64, None, M, 8, n_gates, b_i)
                ex_i = ExptData(h_i[:64], b_i[0], b_i[1], b_i[2])
                rd_cache[bm] = (RoutingData(block_m=bm, gate_scal=gs_i, expt_hist=h_i[:64], n_expts_tot=64, n_expts_act=8, expt_data=ex_i, topk_ids=ids), tk_i)
            rd_i, tk_i = rd_cache[bm]
            try:
                tu = bench_gpu(lambda: run_a16w4_cfg(rx, up_w, up_s, rd_i, tk_i, n_gates, *c), warmup=3, iters=12)
                if tu < best_up[0]:
                    best_up = (tu, c)
            except Exception as e:
                pass
            try:
                td = bench_gpu(lambda: run_a16w4_cfg(rup, dn_w, dn_s, rd_i, None, n_gates, *c), warmup=3, iters=12)
                if td < best_dn[0]:
                    best_dn = (td, c)
            except Exception as e:
                pass

        print(json.dumps({
            "M": M,
            "cur_up_ms": round(t_cur_up, 4), "best_up_ms": round(best_up[0], 4), "best_up_cfg": best_up[1],
            "cur_dn_ms": round(t_cur_dn, 4), "best_dn_ms": round(best_dn[0], 4), "best_dn_cfg": best_dn[1],
            "cur_63L_ms": round((t_cur_up + t_cur_dn) * 63, 2),
            "best_63L_ms": round((best_up[0] + best_dn[0]) * 63, 2),
        }), flush=True)


def run_part_a_worker(rank, world_size, sizes_mb):
    import torch.distributed as dist
    from vllm.distributed.device_communicators.quick_all_reduce import QuickAllReduce
    from vllm.distributed.device_communicators.aiter_custom_all_reduce import AiterCustomAllreduce
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29671"
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    cpu_group = dist.new_group(backend="gloo")

    # Test PyNCCL + AITER_CUSTOM + QuickReduce regimes
    aiter_ar = AiterCustomAllreduce(cpu_group, device, register_graph_buffers=False)
    res_all = []
    for name, m_toks, mult in [("M5_80KB", 5, 1), ("M5_160KB", 5, 2), ("M320_5MB", 320, 1), ("M320_10MB", 320, 2), ("M8192_134MB", 8192, 1), ("M8192_268MB", 8192, 2)]:
        x = torch.randn((mult, m_toks, 8192), dtype=torch.bfloat16, device=device)
        # Reference exact sum via fp32 gloo/nccl
        ref = x.float().clone()
        dist.all_reduce(ref)
        ref = ref.bfloat16()

        def time_op(fn, iters=20):
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            dist.barrier()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                fn()
            e.record()
            torch.cuda.synchronize()
            return s.elapsed_time(e) / iters

        buf = x.clone()
        t_nccl = time_op(lambda: dist.all_reduce(buf))
        row = {"shape": name, "mb": round(x.numel() * 2 / (1024 * 1024), 2), "nccl_ms": round(t_nccl, 4)}

        if aiter_ar.should_custom_ar(x):
            t_ac = time_op(lambda: aiter_ar.custom_all_reduce(x))
            row["aiter_custom_ms"] = round(t_ac, 4)
        else:
            # Chunked AITER custom AR in <= 64 MiB chunks!
            chunk_n = (32 * 1024 * 1024) // 2  # 32 MiB chunks
            flat = x.view(-1)
            if flat.numel() % chunk_n == 0:
                chunks = list(flat.split(chunk_n))
                def run_chunked():
                    for c in chunks:
                        aiter_ar.custom_all_reduce(c)
                t_chunk = time_op(run_chunked)
                row["aiter_chunk32m_ms"] = round(t_chunk, 4)
        res_all.append(row)

    # Test QuickReduce regimes
    for reg, cast16 in [("FP", "1"), ("INT8", "1"), ("INT6", "1"), ("INT4", "1")]:
        os.environ["VLLM_ROCM_QUICK_REDUCE_QUANTIZATION"] = reg
        os.environ["VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16"] = cast16
        os.environ["VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB"] = "512"
        os.environ["VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB"] = "4"
        qr = QuickAllReduce(cpu_group, device)
        for row, (name, m_toks, mult) in zip(res_all, [("M5_80KB", 5, 1), ("M5_160KB", 5, 2), ("M320_5MB", 320, 1), ("M320_10MB", 320, 2), ("M8192_134MB", 8192, 1), ("M8192_268MB", 8192, 2)]):
            x = torch.randn((mult, m_toks, 8192), dtype=torch.bfloat16, device=device)
            if not qr.disabled and qr.should_quick_allreduce(x):
                out = torch.empty_like(x)
                # Accuracy check
                ref = x.float().clone()
                dist.all_reduce(ref)
                qr.quick_all_reduce(x, out=out)
                rel_err = ((out.float() - ref).norm() / ref.norm()).item()
                for _ in range(5):
                    qr.quick_all_reduce(x, out=out)
                torch.cuda.synchronize()
                dist.barrier()
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(20):
                    qr.quick_all_reduce(x, out=out)
                e.record()
                torch.cuda.synchronize()
                t_qr = s.elapsed_time(e) / 20
                row[f"qr_{reg}_ms"] = round(t_qr, 4)
                row[f"qr_{reg}_err"] = round(rel_err, 5)
        qr.close()

    if rank == 0:
        print("=== PART A: 4-GPU ALL-REDUCE SHOOTOUT ===")
        for r in res_all:
            print(json.dumps(r), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["a", "b"], required=True)
    args = ap.parse_args()
    if args.part == "b":
        run_part_b()
    else:
        import torch.multiprocessing as mp
        mp.spawn(run_part_a_worker, args=(4, []), nprocs=4, join=True)
