"""Full attention on concentrated heads, stratified sampling on the others."""

import math
from functools import lru_cache

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

# Per-head top-20% oracle patch mass > 65% on living_room (4 passes).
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


def _layout(layer, heads, patches, frames, special, device):
    # Use independent deterministic offsets in each stratum of each image.
    # Every layer has its own grid, repeated on subsequent latent passes.
    keep = math.ceil(patches / 8)
    rng = torch.Generator().manual_seed(1597 + layer)
    jitter = torch.rand(frames, keep, generator=rng)
    selected = ((torch.arange(keep) + jitter) * patches / keep).long()
    selected.clamp_max_(patches - 1)
    ids = torch.arange(frames * (special + patches)).view(frames, -1)
    kv = torch.cat(
        (
            ids[:, :special].flatten(),
            ids[:, special:].gather(1, selected).flatten(),
        )
    )
    full = _PROTECT.get(layer, ())
    partial = [i for i in range(heads) if i not in full]
    order = torch.tensor([*full, *partial], dtype=torch.long)
    return (
        kv.to(device),
        order.to(device),
        order.argsort().to(device),
        len(full),
        patches / keep,
    )


def _combine(q, k, v, local_count, ratio):
    """Correct remote mass while keeping one normalization per query."""
    if q.is_cuda and v.dtype in (torch.bfloat16, torch.float16):
        op = torch.ops.aten._scaled_dot_product_flash_attention
        a, sa = op(q, k[:, :, :local_count], v[:, :, :local_count])[:2]
        b, sb = op(q, k[:, :, local_count:], v[:, :, local_count:])[:2]
        mix = (sb - sa + math.log(ratio)).sigmoid().unsqueeze(-1)
        return torch.lerp(a, b, mix.to(a.dtype))
    bias = q.new_zeros(k.size(2))
    bias[local_count:] = math.log(ratio)
    return sdpa(q, k, v, attn_mask=bias[None])


def make():
    """Cache indices for one reconstruction only."""
    layout = lru_cache(maxsize=24)(_layout)

    def attend(q, k, v, *, layer, frames, special, grid_hw):
        b, heads, n, d = q.shape
        patches = math.prod(grid_hw)
        if (
            k.shape != q.shape
            or v.shape != q.shape
            or min(frames, special, patches) < 1
            or n != frames * (patches + special)
            or heads != 16
        ):
            raise ValueError("Invalid resparse token layout or head count")
        q, k = q.to(v.dtype), k.to(v.dtype)
        if frames == 1:
            return sdpa(q, k, v)
        kv, order, inverse, count, ratio = layout(
            layer, heads, patches, frames, special, q.device
        )
        if count:
            full = sdpa(*(a.index_select(1, order[:count]) for a in (q, k, v)))
            q, k, v = (a.index_select(1, order[count:]) for a in (q, k, v))
        # Keep all special queries exact for sampled heads too. Their
        # keys always remain available to every query.
        tiled = q.unflatten(2, (frames, -1))
        qs = tiled[:, :, :, :special].flatten(2, 3)
        qp = tiled[:, :, :, special:].flatten(2, 3)
        ys = sdpa(qs, k, v)
        yp = _combine(
            qp,
            k.index_select(2, kv),
            v.index_select(2, kv),
            frames * special,
            ratio,
        )
        merged = torch.cat(
            (
                ys.unflatten(2, (frames, special)),
                yp.unflatten(2, (frames, patches)),
            ),
            3,
        ).flatten(2, 3)
        if count:
            return torch.cat((full, merged), 1).index_select(1, inverse)
        return merged

    return attend
