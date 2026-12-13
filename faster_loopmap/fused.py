"""LoopMap inference kernels for the 16 x 64-head CUDA aggregator.

Keep normalization and rotation in FP32. Write directly to BF16 for SDPA.
The reduction order can change low bits, so this is separately selectable
from the attention approximation. No parameters or input QKV are modified.
"""

from functools import partial

import torch
import triton
import triton.language as tl

from .attention import override


# Cache one kernel per RoPE mode across view counts and image sizes.
@triton.jit(do_not_specialize=["N", "PATCHES"])
def _norm_rope(
    QKV,
    OUT,
    QW,
    QB,
    KW,
    KB,
    SIN,
    COS,
    N,
    PATCHES,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    is_key = tl.program_id(1)
    h = tl.arange(0, 16)
    d = tl.arange(0, 32)
    offsets = h[:, None] * 64 + d[None, :]
    ptr = QKV + (row * 3 + is_key) * 1024 + offsets
    a = tl.load(ptr).to(tl.float32)
    b = tl.load(ptr + 32).to(tl.float32)
    mu = tl.sum(a + b, 1) * (1.0 / 64)
    a = a - mu[:, None]
    b = b - mu[:, None]
    var = tl.sum(a * a + b * b, 1) * (1.0 / 64)
    inv = tl.rsqrt(var + EPS)
    if is_key:
        w0, w1 = tl.load(KW + d), tl.load(KW + d + 32)
        b0, b1 = tl.load(KB + d), tl.load(KB + d + 32)
    else:
        w0, w1 = tl.load(QW + d), tl.load(QW + d + 32)
        b0, b1 = tl.load(QB + d), tl.load(QB + d + 32)
    x = (a * inv[:, None]) * w0[None, :] + b0[None, :]
    y = (b * inv[:, None]) * w1[None, :] + b1[None, :]
    if SIN is not None:
        # LoopMap tiles the same phase over the two half-heads.
        pos = row % N - (N - PATCHES)
        idx = pos * 64 + d
        sin = tl.load(SIN + idx, mask=pos >= 0, other=0.0).to(tl.float32)
        cos = tl.load(COS + idx, mask=pos >= 0, other=1.0).to(tl.float32)
        u = x * cos[None, :] - y * sin[None, :]
        y = y * cos[None, :] + x * sin[None, :]
        x = u
    dst = OUT + (row * 2 + is_key) * 1024 + offsets
    tl.store(dst, x)
    tl.store(dst + 32, y)


def project_qk(qkv, module, rope):
    b, n, width = qkv.shape
    if not (
        qkv.is_cuda
        and qkv.is_contiguous()
        and width == 3072
        and qkv.dtype == torch.bfloat16
        and module.num_heads == 16
        and module.q_norm.eps == module.k_norm.eps
    ):
        raise ValueError(
            "Fused path requires LoopMap BF16 CUDA QKV and 16x64 heads"
        )
    patches = 0
    sin = cos = None
    if rope is not None:
        sin, cos = rope
        patches = sin.size(0)
        if not (
            sin.shape == cos.shape == (patches, 64)
            and patches <= n
            and sin.is_contiguous()
            and cos.is_contiguous()
        ):
            raise ValueError("Expected LoopMap patch RoPE")
    qk = qkv.new_empty((b, n, 2, 16, 64))
    with torch.cuda.device(qkv.device):
        _norm_rope[(b * n, 2)](
            qkv,
            qk,
            module.q_norm.weight,
            module.q_norm.bias,
            module.k_norm.weight,
            module.k_norm.bias,
            sin,
            cos,
            n,
            patches,
            module.q_norm.eps,
            num_warps=2,
        )
    q, k = qk.transpose(1, 3).unbind(2)
    return q, k, qkv.view(b, n, 3, 16, 64)[:, :, 2].transpose(1, 2)


def _block(block, x, rope=None):
    # Combine LayerScale multiply and residual add in one pointwise kernel.
    x = torch.addcmul(x, block.attn(block.norm1(x), rope=rope), block.ls1.gamma)
    return torch.addcmul(x, block.mlp(block.norm2(x)), block.ls2.gamma)


def _inter(agg, original, x, batch, frames, n, dim, idx):
    if agg.inter_frame_attention_types[idx] == "global":
        return original(x, batch, frames, n, dim, idx)
    # Register-only blocks need no flattened copy of the patch tokens.
    x = x.view(batch, frames, n, dim)
    special = agg.patch_token_start
    tokens = x[:, :, :special].reshape(batch, frames * special, dim)
    out = agg.inter_frame_blocks[idx](tokens, None)
    return torch.cat(
        (out.view(batch, frames, special, dim), x[:, :, special:]), 2
    )


def optimize_blocks(stack, model):
    agg = model.aggregator
    for block in [*agg.frame_blocks, *agg.inter_frame_blocks]:
        override(stack, block, "forward", partial(_block, block))
    original = agg._run_inter_frame_attention_block
    override(
        stack,
        agg,
        "_run_inter_frame_attention_block",
        partial(_inter, agg, original),
    )
