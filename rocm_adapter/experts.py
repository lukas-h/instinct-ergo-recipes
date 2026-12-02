"""Packed MXFP4 expert projections and reduction for AMD gfx942."""
import torch
import triton
import triton.language as tl
from aiter.ops.triton._triton_kernels.moe.moe_op_gemm_a16w4 import (
    _moe_gemm_a16w4 as _a16w4_kernel,
)
from aiter.ops.triton.moe.moe_op_gemm_a16w4 import should_upcast_indices
from aiter.ops.triton.utils.device_info import get_num_xcds


@triton.jit
def _decode(n):
    m = n & 7
    a = tl.where(m <= 4, m * 0.5, tl.where(m == 5, 3.0, tl.where(m == 6, 4.0, 6.0)))
    return tl.where((n & 8) != 0, -a, a)


@triton.jit
def _gemm(X, W, S, Sorted, Expert, Count, Y, routes, N: tl.constexpr, K: tl.constexpr,
          DIV: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    group = tl.program_id(0)
    if group * BM >= tl.load(Count):
        return
    expert = tl.load(Expert + group).to(tl.int64)
    if expert < 0:
        return
    slots = tl.load(Sorted + group * BM + tl.arange(0, BM))
    rows = (slots // DIV).to(tl.int64)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    outer = expert * N + n.to(tl.int64)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(K // BK):
        col = start * BK + k
        x = tl.load(X + rows[:, None] * K + col[None, :], mask=slots[:, None] < routes, other=0.0)
        packed = tl.load(W + outer[:, None] * (K // 2) + col[None, :] // 2)
        code = (packed >> ((col[None, :] & 1) * 4)) & 15
        exponent = tl.load(S + outer[:, None] * (K // 32) + col[None, :] // 32).to(tl.int32)
        scale = (exponent << 23).to(tl.float32, bitcast=True)
        weight = (_decode(code) * scale).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(weight), acc)
    tl.store(Y + slots[:, None].to(tl.int64) * N + n[None, :], acc, mask=slots[:, None] < routes)


@triton.jit
def _gemv_fast(X, W, S, Ids, Y, N: tl.constexpr, K: tl.constexpr, DIV: tl.constexpr,
               START: tl.constexpr, LOCAL: tl.constexpr, ROWS: tl.constexpr, BK: tl.constexpr):
    slot = tl.program_id(1)
    expert = tl.load(Ids + slot).to(tl.int64) - START
    if expert < 0 or expert >= LOCAL:
        return
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    outer = expert * N + row.to(tl.int64)
    tok = (slot // DIV).to(tl.int64)
    acc = tl.zeros((ROWS,), dtype=tl.float32)
    hb = tl.arange(0, BK // 2)
    for k0 in range(0, K, BK):
        byte = (k0 // 2) + hb
        b = tl.load(W + outer[:, None] * (K // 2) + byte[None, :])
        exp = tl.load(S + outer[:, None] * (K // 32) + (byte[None, :] >> 4)).to(tl.int32)
        a0 = tl.load(X + tok * K + 2 * byte).to(tl.float32)
        a1 = tl.load(X + tok * K + 2 * byte + 1).to(tl.float32)
        sc = (exp << 23).to(tl.float32, bitcast=True)
        v = (_decode(b & 15) * a0[None, :] + _decode(b >> 4) * a1[None, :]) * sc
        acc += tl.sum(v, axis=1)
    tl.store(Y + slot.to(tl.int64) * N + row, acc.to(Y.dtype.element_ty))


@triton.jit
def _reduce_routes(Y, Ids, Gates, Norm, Order, Out, H: tl.constexpr, TOP: tl.constexpr,
                   FIRST: tl.constexpr, LOCAL: tl.constexpr, EPS: tl.constexpr, REORDER: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, H)
    total = tl.full((H,), 0, tl.float32)
    for route in tl.static_range(TOP):
        slot = token * TOP + route
        expert = tl.load(Ids + slot) - FIRST
        if expert >= 0 and expert < LOCAL:
            pos = tl.load(Order + slot) if REORDER else slot
            row = tl.load(Y + pos.to(tl.int64) * H + lanes).to(tl.float32)
            scale = tl.load(Norm + expert.to(tl.int64) * H + lanes).to(tl.float32)
            normalized = (row * tl.rsqrt(tl.sum(row * row, axis=0) / H + EPS) * scale).to(tl.bfloat16).to(tl.float32)
            total += normalized * tl.load(Gates + slot)
    tl.store(Out + token * H + lanes, total.to(Out.dtype.element_ty))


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


def select_a16w4_configs(num_tokens):
    # Tuned on AMD Instinct MI325X (gfx942) for Ergo (H=8192, I=4096, 64 local experts).
    # Tuple: (block_m, block_n, block_k, num_warps, num_stages, matrix_instr_nonkdim, kpack, waves_per_eu, split_k)
    # Up and down share block_m so ep_sort_routing metadata is computed once per layer.
    if num_tokens <= 8:
        return (
            (16, 64, 256, 4, 2, 16, 2, 2, 4),
            (16, 64, 256, 4, 2, 16, 2, 2, 2),
        )
    if num_tokens <= 16:
        return (
            (16, 64, 256, 4, 2, 16, 2, 2, 2),
            (16, 64, 256, 4, 1, 16, 2, 4, 1),
        )
    if num_tokens <= 256:
        cfg = (16, 64, 256, 4, 2, 16, 2, 2, 1)
        return cfg, cfg
    if num_tokens <= 1024:
        cfg = (32, 64, 256, 4, 2, 16, 2, 2, 1)
        return cfg, cfg
    if num_tokens <= 8192:
        cfg = (64, 128, 128, 4, 2, 16, 2, 2, 1)
        return cfg, cfg
    cfg = (128, 128, 64, 4, 2, 16, 2, 0, 1)
    return cfg, cfg


def a16w4_local_gemm(x, w_t, s_t, routing_data, gather_indx, num_rows, cfg):
    bm, bn, bk, nw, ns, mdim, kp, wpe, split_k = cfg
    n = w_t.shape[2]
    k = x.shape[1]
    ex = routing_data.expt_data
    y_buf = torch.empty(
        (split_k, num_rows, n),
        dtype=torch.float32 if split_k > 1 else torch.bfloat16,
        device=x.device,
    )
    grid_m = routing_data.n_blocks(num_rows, bm)
    grid_n = triton.cdiv(n, bn)
    _a16w4_kernel[(grid_m * grid_n * split_k,)](
        y_buf, y_buf.stride(0), y_buf.stride(1), y_buf.stride(2),
        x, x.stride(0), x.stride(1),
        w_t, w_t.stride(0), w_t.stride(1), w_t.stride(2),
        s_t, s_t.stride(0), s_t.stride(1), s_t.stride(2),
        None, None, None, n, k,
        gather_indx, ex.hist, ex.token_offs_raw, ex.token_offs_pad[-1], ex.block_pid_map,
        None, grid_m, grid_n,
        False, 1.0, 1.0, 1, True, routing_data.n_expts_act, False,
        bm, bn, bk, 4, get_num_xcds(), None, k % bk == 0, k % bk, split_k,
        ".cg" if bm <= 32 else None,
        num_warps=nw, num_stages=ns,
        UPCAST_INDICES=should_upcast_indices(x, w_t, y_buf),
        waves_per_eu=wpe, matrix_instr_nonkdim=mdim, kpack=kp,
    )
    if split_k > 1:
        return y_buf.sum(0).to(x.dtype)
    return y_buf[0]


def project(x, w, s, ids, first, div, layout):
    local, n, pk = w.shape
    k = pk * 2
    routes = ids.numel()
    if layout is None:
        out = torch.empty((routes, n), dtype=torch.bfloat16, device=x.device)
        _gemv_fast[(n // 4, routes)](x, w, s, ids, out, n, k, div, first, local, 4, 512, num_warps=4)
        return out
    sorted_ids, experts, count, bm, bn, warps = layout
    out = torch.empty((routes, n), dtype=torch.bfloat16, device=x.device)
    _gemm[(experts.numel(), n // bn)](x, w, s, sorted_ids, experts, count, out, routes, n, k, div, bm, bn, 64,
                                      num_warps=warps, matrix_instr_nonkdim=16)
    return out


def combine(y, ids, gates, weight, first, eps, order=None, out_dtype=torch.bfloat16):
    count, top = ids.shape
    _, width = weight.shape
    out = torch.empty((count, width), device=y.device, dtype=out_dtype)
    _reduce_routes[(count,)](
        y, ids, gates, weight, ids if order is None else order, out,
        width, top, first, weight.shape[0], eps, order is not None, num_warps=8,
    )
    return out
