"""Alternate within-view and cross-view attention without changing the model."""

import math
from functools import lru_cache

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from .kernels import _finish, _pack, project_qk, scaled_add

# Per-head top-20% oracle patch mass > 65% on living_room (4 iterations).
# Computed solely from the living-room profile. Fixed across steps.
_PROTECT = {
    10: (1, 2, 3, 5),
    11: (0, 2, 6, 8, 9, 11, 12, 14),
    12: (1, 5, 6, 7, 8, 11, 12, 13, 14, 15),
    13: (0, 2, 4, 5, 10, 12, 13, 14, 15),
    15: (0, 2, 3, 6, 7, 8, 9, 11, 14, 15),
    16: (0, 2, 6, 8, 10, 11, 13, 14),
    17: (3, 7, 10),
    19: (8,),
    21: (6, 11),
}


def _layout(layer, patches, frames, special, device):
    # Use independent deterministic offsets in each stratum of each image.
    # Every layer has its own grid, repeated on subsequent iterations.
    keep = math.ceil(patches / 8)
    rng = torch.Generator(device="cpu").manual_seed(1597 + layer)
    jitter = torch.rand(frames, keep, generator=rng, device="cpu")
    selected = ((torch.arange(keep, device="cpu") + jitter) * patches / keep).long()
    selected.clamp_max_(patches - 1)
    ids = torch.arange(frames * (special + patches), device="cpu").view(frames, -1)
    kv = torch.cat(
        (
            ids[:, :special].flatten(),
            ids[:, special:].gather(1, selected).flatten(),
        )
    )
    full = _PROTECT.get(layer, ())
    partial = [i for i in range(16) if i not in full]
    order = torch.tensor([*full, *partial], dtype=torch.long, device="cpu")
    return (
        order.to(device),
        kv.to(device),
        len(full),
        math.log(patches / keep),
    )


def _tokens(x):
    # FlashAttention outputs are normally token-major. Accommodate other builds.
    return x.transpose(1, 2).contiguous()


def sparse_attention(frames, special, grid_hw):
    """Keep a separate deterministic patch sample for each layer of this call."""
    op = torch.ops.aten._scaled_dot_product_flash_attention
    layout = lru_cache(maxsize=24)(_layout)
    p = math.prod(grid_hw)
    ns = frames * special

    def attend(q, k, v, layer):
        n = q.shape[2]
        if not (
            q.is_cuda
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and q.shape == k.shape == v.shape == (1, 16, frames * (special + p), 64)
            and q.stride()[1:] == k.stride()[1:] == (64, 2048, 1)
            and v.stride()[1:] == (64, 3072, 1)
        ):
            raise ValueError("Expected fused BF16 Q/K and original LoopMap V")
        order, sample, c, log_scale = layout(layer, p, frames, special, q.device)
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
            # Weight sampled patches by the area they represent. The two
            # log normalizers recover one softmax over both sets of keys.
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


def _attention(module, x, rope, sparse, layer):
    q, k, v = project_qk(module.qkv(x), module, rope)
    y = sdpa(q, k, v) if sparse is None else sparse(q, k, v, layer)
    return module.proj(y.transpose(1, 2).reshape_as(x))


def _block(block, x, *, rope=None, sparse=None, layer=None, registers=False):
    z = block.norm1(x)
    if registers:
        update = block.attn(z)
    else:
        update = _attention(block.attn, z, rope, sparse, layer)
    del z
    x = scaled_add(x, update, block.ls1.gamma)
    del update
    return scaled_add(x, block.mlp(block.norm2(x)), block.ls2.gamma)


def aggregate(agg, tokens, rope, sparse, *, final):
    """Only the last iteration needs the intermediate depth features."""
    _, views, n, dim = tokens.shape
    start = agg.patch_token_start
    cached = [None] * agg.depth
    for i, (local, cross) in enumerate(
        zip(agg.frame_blocks, agg.inter_frame_blocks, strict=True)
    ):
        frame = _block(local, tokens.view(views, n, dim), rope=rope).view_as(tokens)
        del tokens
        if agg.inter_frame_attention_types[i] == "global":
            tokens = _block(
                cross, frame.view(1, views * n, dim), sparse=sparse, layer=i
            ).view_as(frame)
        else:
            special = frame[:, :, :start].reshape(1, views * start, dim)
            updated = _block(cross, special, registers=True)
            tokens = torch.cat(
                (updated.view(1, views, start, dim), frame[:, :, start:]), dim=2
            )
            del special, updated
        if i == agg.depth - 1 or (final and i in agg.cached_layer_indices):
            cached[i] = torch.cat((frame, tokens), dim=-1)
        del frame
    return cached
