"""Pack heads and restore projection order around FlashAttention."""

import math
from functools import lru_cache

import torch
import triton
import triton.language as tl
from torch.nn.functional import scaled_dot_product_attention as sdpa

from faster_loopmap import head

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
    full = tl.load(
        FULL + (i * C + h[:, None]) * 64 + d[None, :], h[:, None] < C, 0.0
    )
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


def _tokens(x):
    # FlashAttention outputs are normally token-major. Accommodate other builds.
    return x.transpose(1, 2).contiguous()


def make():
    op = torch.ops.aten._scaled_dot_product_flash_attention

    @lru_cache(maxsize=24)
    def layout(layer, patches, frames, special, device):
        kv, order, _, count, ratio = head._layout(
            layer, 16, patches, frames, special, torch.device("cpu")
        )
        return order.to(device), kv.to(device), count, math.log(ratio)

    def attend(q, k, v, *, layer, frames, special, grid_hw):
        n = q.shape[2]
        p = math.prod(grid_hw)
        ns = frames * special
        if frames == 1:
            return sdpa(q, k, v)
        if not (
            q.is_cuda
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and q.shape
            == k.shape
            == v.shape
            == (1, 16, frames * (special + p), 64)
            and q.stride()[1:] == k.stride()[1:] == (64, 2048, 1)
            and v.stride()[1:] == (64, 3072, 1)
        ):
            raise ValueError("Expected fused BF16 Q/K and original LoopMap V")
        order, sample, c, log_scale = layout(
            layer, p, frames, special, q.device
        )
        qo, ko, vo = q.new_empty((3, 1, n, 16, 64)).unbind()
        with torch.cuda.device(q.device):
            _pack[(n,)](
                q,
                k,
                v,
                order,
                qo,
                ko,
                vo,
                n,
                p,
                special,
                ns,
                c,
                num_warps=4,
            )
            sk, sv = (x.index_select(1, sample) for x in (ko, vo))
            q, k, v, sk, sv = (x.transpose(1, 2) for x in (qo, ko, vo, sk, sv))
            full = _tokens(sdpa(q[:, :c], k[:, :c], v[:, :c])) if c else qo
            ys = _tokens(sdpa(q[:, c:, :ns], k[:, c:], v[:, c:]))
            qp = q[:, c:, ns:]
            a, sa = op(qp, sk[:, c:, :ns], sv[:, c:, :ns])[:2]
            b, sb = op(qp, sk[:, c:, ns:], sv[:, c:, ns:])[:2]
            other = _tokens(b)
            weight = (sb - sa + log_scale).sigmoid().contiguous()
            output = torch.empty_like(qo)
            _finish[(n,)](
                full,
                ys,
                _tokens(a),
                other,
                weight,
                order,
                output,
                n,
                p,
                special,
                ns,
                c,
                num_warps=4,
            )
        return output.transpose(1, 2)

    return attend
