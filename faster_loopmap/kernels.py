"""BF16 attention and FP32 residual kernels for the 16 × 64 LoopMap heads."""

import torch
import triton
import triton.language as tl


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
        raise ValueError("Fused path requires LoopMap BF16 CUDA QKV and 16x64 heads")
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


@triton.jit
def _scaled_add(X, UPDATE, SCALE, OUT):
    col = tl.arange(0, 1024)
    off = tl.program_id(0).to(tl.int64) * 1024 + col
    x = tl.load(X + off)
    update = tl.load(UPDATE + off).to(tl.float32)
    weight = tl.load(SCALE + col).to(tl.float32)
    tl.store(OUT + off, tl.fma(update, weight, x))


def scaled_add(x, update, scale):
    if not (x.is_contiguous() and x.dtype == torch.float32):
        return torch.addcmul(x, update, scale)
    out = torch.empty_like(x)
    _scaled_add[(x.numel() // 1024,)](x, update.contiguous(), scale, out, num_warps=4)
    return out


_DYNAMIC = ["N", "P", "S", "NS", "C"]


@triton.jit(do_not_specialize=_DYNAMIC, do_not_specialize_on_alignment=_DYNAMIC)
def _pack(Q, K, V, ORDER, QO, KO, VO, N, P, S, NS, C):
    # The fused Q/K projection and the original V have different row strides.
    i = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, 16)
    d = tl.arange(0, 64)
    old = tl.load(ORDER + h)
    src = old[:, None] * 64 + d[None, :]
    q = tl.load(Q + i * 2048 + src)
    k = tl.load(K + i * 2048 + src)
    v = tl.load(V + i * 3072 + src)
    frame = i // (P + S)
    pos = i % (P + S)
    row = tl.where(pos < S, frame * S + pos, NS + frame * P + pos - S)
    dst = h[:, None] * 64 + d[None, :]
    qrow = tl.where(h < C, i, row)
    tl.store(QO + qrow[:, None] * 1024 + dst, q)
    tl.store(KO + i * 1024 + dst, k)
    tl.store(VO + i * 1024 + dst, v)


@triton.jit(do_not_specialize=_DYNAMIC, do_not_specialize_on_alignment=_DYNAMIC)
def _finish(FULL, SPECIAL, A, B, WEIGHT, ORDER, OUT, N, P, S, NS, C):
    i = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, 16)
    d = tl.arange(0, 64)
    frame = i // (P + S)
    pos = i % (P + S)
    full = tl.load(FULL + (i * C + h[:, None]) * 64 + d[None, :], h[:, None] < C, 0.0)
    if pos < S:
        row = frame * S + pos
        loc = (row * (16 - C) + h[:, None] - C) * 64 + d[None, :]
        other = tl.load(SPECIAL + loc, h[:, None] >= C, 0.0)
    else:
        row = frame * P + pos - S
        loc = (row * (16 - C) + h[:, None] - C) * 64 + d[None, :]
        a = tl.load(A + loc, h[:, None] >= C, 0.0).to(tl.float32)
        b = tl.load(B + loc, h[:, None] >= C, 0.0).to(tl.float32)
        logoff = (h - C) * (N - NS) + row
        w = tl.load(WEIGHT + logoff, h >= C, 0.0).to(tl.bfloat16).to(tl.float32)
        # Match PyTorch's lerp, including the BF16 interpolation weight.
        y = tl.where(
            w[:, None] < 0.5,
            a + w[:, None] * (b - a),
            b - (1.0 - w[:, None]) * (b - a),
        )
        other = y.to(tl.bfloat16)
    dst = tl.load(ORDER + h)
    value = tl.where(h[:, None] < C, full, other)
    tl.store(OUT + i * 1024 + dst[:, None] * 64 + d[None, :], value)
