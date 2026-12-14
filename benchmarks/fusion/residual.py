"""Fuse LayerScale, residual addition and LayerNorm for the next projection."""

import torch
import triton
import triton.language as tl

from faster_loopmap.fused import _block as original_block


@triton.jit
def _norm(X, ADD, SCALE, Y, W, B, OUT, EPS: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 1024)
    off = i * 1024 + col
    x = tl.load(X + off).to(tl.float32)
    if ADD is not None:
        a = tl.load(ADD + off).to(tl.float32)
        w = tl.load(SCALE + col).to(tl.float32)
        x = tl.fma(a, w, x)
        tl.store(Y + off, x)
    if OUT is not None:
        centered = x - tl.sum(x, 0) * (1.0 / 1024)
        variance = tl.sum(centered * centered, 0) * (1.0 / 1024)
        z = centered * tl.rsqrt(variance + EPS)
        weight = tl.load(W + col).to(tl.float32)
        bias = tl.load(B + col).to(tl.float32)
        tl.store(OUT + off, z * weight + bias)


def fused(x, norm, update=None, scale=None):
    # Residual stream stays FP32. The next BF16 GEMM consumes normalized
    # features directly, avoiding a separate 1024-channel cast.
    if update is not None:
        update = update.contiguous()
    out = torch.empty_like(x, dtype=torch.bfloat16) if norm else None
    y = torch.empty_like(x) if update is not None else None
    _norm[(x.numel() // 1024,)](
        x,
        update,
        scale,
        y,
        norm.weight if norm else None,
        norm.bias if norm else None,
        out,
        norm.eps if norm else 0.0,
        num_warps=4,
    )
    return y, out


def block(module, x, rope=None):
    if not (
        x.is_cuda
        and x.is_contiguous()
        and x.shape[-1] == 1024
        and x.dtype == torch.float32
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    ):
        return original_block(module, x, rope=rope)
    with torch.cuda.device(x.device):
        _, z = fused(x, module.norm1)
        a = module.attn(z, rope=rope)
        x, z = fused(x, module.norm2, a, module.ls1.gamma)
        del a
        y, _ = fused(x, None, module.mlp(z), module.ls2.gamma)
        return y


def residual_only(module, x, rope=None):
    """Keep both native LayerNorm reductions and fuse only the scaled adds."""
    if not (
        x.is_cuda
        and x.is_contiguous()
        and x.shape[-1] == 1024
        and x.dtype == torch.float32
    ):
        return original_block(module, x, rope=rope)
    with torch.cuda.device(x.device):
        a = module.attn(module.norm1(x), rope=rope)
        x, _ = fused(x, None, a, module.ls1.gamma)
        del a
        y, _ = fused(x, None, module.mlp(module.norm2(x)), module.ls2.gamma)
        return y
