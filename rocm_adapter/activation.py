"""Fuse Ergo's block-scaled activation rounding and ReLU^2 on AMD gfx942."""
import torch
import triton
import triton.language as tl


@triton.jit
def _round_blocks(X, Y, N, RELU2: tl.constexpr, BLOCK: tl.constexpr):
    ix = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = ix < N
    x = tl.load(X + ix, mask=mask, other=0.0).to(tl.float32)
    if RELU2:
        x = tl.maximum(x, 0.0)
        x = (x * x).to(tl.bfloat16).to(tl.float32)
    groups = tl.reshape(x, (BLOCK // 32, 32))
    peak = tl.maximum(tl.max(tl.abs(groups), axis=1), 1.0e-30)
    e = tl.ceil(tl.log2(peak / 448.0))
    # FNUZ uses exponent bias 8, vs 7 in Amazon's E4M3FN.
    # Halving before conversion yields the same normal and subnormal grid.
    reduced = groups * tl.exp2(-e - 1.0)[:, None]
    rounded = reduced.to(tl.float8e4b8).to(tl.float32) * tl.exp2(e + 1.0)[:, None]
    tl.store(Y + ix, tl.reshape(rounded, (BLOCK,)), mask=mask)


@triton.jit
def _relu2_kernel(X, Y, N, BLOCK: tl.constexpr):
    ix = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = ix < N
    x = tl.load(X + ix, mask=mask, other=0.0).to(tl.float32)
    x = tl.maximum(x, 0.0)
    tl.store(Y + ix, (x * x).to(Y.dtype.element_ty), mask=mask)


def round_mx8(x, relu2=False):
    out = torch.empty_like(x)
    n = x.numel()
    if n == 0:
        return out
    _round_blocks[(triton.cdiv(n, 1024),)](x, out, n, relu2, 1024, num_warps=4)
    return out


def relu2(x):
    out = torch.empty_like(x)
    n = x.numel()
    if n == 0:
        return out
    _relu2_kernel[(triton.cdiv(n, 1024),)](x, out, n, 1024, num_warps=4)
    return out
