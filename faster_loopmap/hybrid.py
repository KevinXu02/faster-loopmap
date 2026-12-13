"""Hybrid global attention using GPA-style pooling and shifted patch grids."""

import math
from functools import lru_cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mass_kernel(
    Q,
    K,
    V,
    LOG_MASS,
    LK,
    LV,
    OUT,
    N: tl.constexpr,
    M: tl.constexpr,
    LOCAL: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
):
    bh = tl.program_id(1).to(tl.int64)
    frame = tl.program_id(2).to(tl.int64)
    row = tl.program_id(0) * T + tl.arange(0, T)
    col = tl.arange(0, T)
    d = tl.arange(0, D)
    pos = (bh * tl.num_programs(2) + frame) * N
    addr = (pos + row[:, None]) * D + d[None, :]
    q = tl.load(Q + addr, row[:, None] < N, 0.0)
    acc = tl.full((T, D), 0.0, tl.float32)
    z = tl.full((T,), 0.0, tl.float32)
    maximum = tl.full((T,), -float("inf"), tl.float32)
    # Shared context starts with unmerged specials, so every tile row
    # has positive mass from the first step, even with empty clusters.
    shared: tl.constexpr = (M + T - 1) // T
    for j in range(shared + (LOCAL + T - 1) // T):
        if j < shared:
            ix = j * T + col
            offset = bh * M + ix
            ind = offset[:, None] * D + d[None, :]
            k = tl.load(K + ind, ix[:, None] < M, 0.0)
            v = tl.load(V + ind, ix[:, None] < M, 0.0)
            bias = tl.load(LOG_MASS + offset, ix < M, -float("inf"))
        else:
            ix = (j - shared) * T + col
            ind = (pos + N - LOCAL + ix[:, None]) * D + d[None, :]
            k = tl.load(LK + ind, ix[:, None] < LOCAL, 0.0)
            v = tl.load(LV + ind, ix[:, None] < LOCAL, 0.0)
            bias = tl.where(ix < LOCAL, 0.0, -float("inf"))
        score = (
            tl.dot(q, tl.trans(k)) * (1.44269504089 / (D**0.5)) + bias[None, :]
        )
        top = tl.maximum(maximum, tl.max(score, 1))
        adjust = tl.exp2(maximum - top)
        p = tl.exp2(score - top[:, None])
        acc = tl.dot(p.to(v.dtype), v, acc * adjust[:, None])
        z = z * adjust + tl.sum(p, 1)
        maximum = top
    tl.store(OUT + addr, acc / z[:, None], row[:, None] < N)


def _mass_attention(q, k, v, mass, frames, local):
    """Optional local is (original K, original V, patches per view)."""
    b, h, t, d = q.shape
    lk, lv, p = local
    n = t // frames
    if q.is_cuda and v.dtype == torch.bfloat16 and d == 64:
        out = torch.empty(q.shape, device=q.device, dtype=v.dtype)
        with torch.cuda.device(q.device):
            _mass_kernel[(triton.cdiv(n, 128), b * h, frames)](
                q.to(v.dtype).contiguous(),
                k.contiguous(),
                v.contiguous(),
                mass.float().log2().contiguous(),
                lk.contiguous(),
                lv.contiguous(),
                out,
                n,
                k.size(2),
                p,
                d,
                128,
                num_warps=4,
                num_stages=2,
            )
        return out
    parts = []
    for f, query in enumerate(q.split(n, dim=2)):
        keys, values, bias = k, v, mass.log()
        if p:
            sl = slice((f + 1) * n - p, (f + 1) * n)
            keys = torch.cat((k, lk[:, :, sl]), 2)
            values = torch.cat((v, lv[:, :, sl]), 2)
            bias = F.pad(bias, (0, p))
        parts.append(
            F.scaled_dot_product_attention(
                query, keys, values, attn_mask=bias.unsqueeze(2)
            )
        )
    return torch.cat(parts, 2)


def _clusters(k, v, ids, groups):
    counts = torch.zeros(*ids.shape[:-1], groups, device=k.device)
    counts.scatter_add_(-1, ids, torch.ones_like(ids, dtype=torch.float32))
    divisor = counts.clamp_min(1).unsqueeze(-1)

    def reduce(x):
        buf = torch.zeros(*x.shape[:-2], groups, x.size(-1), device=x.device)
        buf.scatter_add_(-2, ids.unsqueeze(-1).expand_as(x), x.float())
        return (buf / divisor).to(v.dtype).flatten(2, 3)

    return (
        reduce(k),
        reduce(v),
        counts.expand(*k.shape[:3], groups).flatten(2, 3),
    )


@lru_cache(maxsize=32)
def _shifted_grid(frames, special, height, width, tile, retain, device):
    """Keep a shifted retain x retain sub-grid per tile and all anchors."""
    # Construct each static layout once on CPU to avoid a GPU nonzero sync.
    f = torch.arange(frames)[:, None, None]
    row = torch.arange(height)[:, None]
    col = torch.arange(width)
    rows = (row - f // tile) % tile < retain
    cols = (col - f % tile) % tile < retain
    patches = ((f == 0) | (rows & cols)).flatten(1)
    keep = F.pad(patches, (special, 0), value=True)
    return keep.flatten().nonzero().flatten().to(device)


def _pool(q, k, v, frames, special, grid_hw):
    """Early GPA-style context with exact local patches and special tokens."""
    patches = math.prod(grid_hw)
    keys, values = (x.unflatten(2, (frames, -1)) for x in (k, v))
    pk, pv = (x[:, :, :, special:] for x in (keys, values))
    grid = torch.arange(patches, device=k.device).reshape(grid_hw)
    anchors = grid[::8, ::8].flatten()
    desc = F.normalize(pk, dim=-1)
    score = desc @ desc.index_select(-2, anchors).mT
    ids = score.argmax(-1)
    del desc, score
    mk, mv, counts = _clusters(pk, pv, ids, len(anchors))
    keys = torch.cat((keys[:, :, :, :special].flatten(2, 3), mk), 2)
    values = torch.cat((values[:, :, :, :special].flatten(2, 3), mv), 2)
    mass = F.pad(counts, (frames * special, 0), value=1.0)
    return _mass_attention(q, keys, values, mass, frames, (k, v, patches))


def attend(q, k, v, *, layer, frames, special, grid_hw):
    """Use local context early, protect matching, then thin patch keys."""
    if q.size(2) != frames * (special + math.prod(grid_hw)):
        raise ValueError("Expected complete frame token blocks")
    q, k = q.to(v.dtype), k.to(v.dtype)
    if frames == 1 or layer in (12, 13, 15, 16):
        return F.scaled_dot_product_attention(q, k, v)
    if layer < 9:
        return _pool(q, k, v, frames, special, grid_hw)
    tile = 4 if layer < 18 else 5
    ids = _shifted_grid(frames, special, *grid_hw, tile, 3, q.device)
    return F.scaled_dot_product_attention(
        q, k.index_select(2, ids), v.index_select(2, ids)
    )
