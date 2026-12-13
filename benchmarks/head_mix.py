"""Cross-view samplers for paired 64- and 100-view tests of the combined model.

Keep the standard first and last dense iterations, camera checks, stable
averaging, depth decoder, fused kernels and attention backend. Only replace
the attention used inside the sparse iterations in a dedicated worker.
"""

from functools import lru_cache
from unittest.mock import patch

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from faster_loopmap import head, hybrid
from faster_loopmap.head import make as by_head
from faster_loopmap.stack import reconstruct_oneshot


def shifted_layout(grid_hw, stride):
    """One sample per spatial tile, with offsets varying by view and layer."""
    h, w = grid_hw
    dh, dw = stride
    if dh != 2 or w % (dh * dw):
        raise ValueError("This ablation requires whole tiles")

    def layout(layer, heads, patches, frames, special, device):
        if patches != h * w:
            raise ValueError("Inconsistent patch grid")
        ids = torch.arange(frames * (patches + special)).view(frames, -1)
        offset = (torch.arange(frames) + layer) % (dh * dw)
        y = (
            torch.arange(0, h - h % dh, dh)[None, :, None]
            + (offset // dw)[:, None, None]
        )
        x = torch.arange(0, w, dw)[None, None, :] + (offset % dw)[:, None, None]
        indices = (y * w + x).flatten(1)
        # ScanNet++ has 21 patch rows. Use an equal-area horizontal
        # tile in the last row so both datasets retain exactly 1/N.
        if h % dh:
            tail = torch.arange(0, w, dh * dw) + (h - 1) * w
            indices = torch.cat((indices, tail[None] + offset[:, None]), 1)
        keys = torch.cat(
            (
                ids[:, :special].flatten(),
                ids[:, special:].gather(1, indices).flatten(),
            )
        )
        full = head._PROTECT.get(layer, ())
        order = torch.tensor(
            [*full, *(i for i in range(heads) if i not in full)]
        )
        return (
            keys.to(device),
            order.to(device),
            order.argsort().to(device),
            len(full),
            dh * dw,
        )

    return layout


def protected_hybrid():
    """Use the original Hybrid on every head outside the fixed list."""
    layout = lru_cache(maxsize=24)(head._layout)

    def attend(q, k, v, *, layer, frames, special, grid_hw):
        if (
            layer not in head._PROTECT
            or layer in (12, 13, 15, 16)
            or frames == 1
        ):
            return hybrid.attend(
                q,
                k,
                v,
                layer=layer,
                frames=frames,
                special=special,
                grid_hw=grid_hw,
            )
        _, order, inverse, count, _ = layout(
            layer, q.size(1), grid_hw[0] * grid_hw[1], frames, special, q.device
        )
        q, k = q.to(v.dtype), k.to(v.dtype)
        full = sdpa(*(x.index_select(1, order[:count]) for x in (q, k, v)))
        sampled = hybrid.attend(
            *(x.index_select(1, order[count:]) for x in (q, k, v)),
            layer=layer,
            frames=frames,
            special=special,
            grid_hw=grid_hw,
        )
        return torch.cat((full, sampled), 1).index_select(1, inverse)

    return attend


def early_pool():
    """Pool in Hybrid's early layers. Use the original by-head rule later."""
    if any(layer < 9 for layer in head._PROTECT):
        raise ValueError("The early layers must have no protected heads")
    later = by_head()

    def attend(q, k, v, **meta):
        fn = hybrid.attend if meta["layer"] < 9 else later
        return fn(q, k, v, **meta)

    return attend


def predict(mapper, images, method):
    if method in ("focus-grid8", "focus-grid4"):
        grid_hw = tuple(
            size // mapper.model.patch_size for size in images.shape[-2:]
        )
        stride = (2, 4) if method == "focus-grid8" else (2, 2)
        with patch.object(head, "_layout", shifted_layout(grid_hw, stride)):
            return reconstruct_oneshot(mapper, images)
    factory = {
        "hybrid-only": lambda: hybrid.attend,
        "focus-hybrid": protected_hybrid,
        "focus-pool": early_pool,
    }[method]
    with patch.object(head, "make", factory):
        return reconstruct_oneshot(mapper, images)
