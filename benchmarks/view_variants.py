"""Isolate view selection and within-view merging in five global blocks.

Shared and near use the same layer-zero descriptors as the dense probe.
Each patch query sees all tokens of its selected views. Camera and register
queries always attend to every original token, including in the merge run.
"""

from contextlib import ExitStack
from functools import partial

import torch
import torch.nn.functional as F
from torch.nn.functional import scaled_dot_product_attention as sdpa

from faster_loopmap.attention import override

from .view_transfer import BUDGET, MIDDLE, choose


def _select(k, frames, special, method):
    with torch.autocast(k.device.type, enabled=False):
        patches = k[0].unflatten(1, (frames, -1))[:, :, special:]
        desc = F.normalize(
            patches.mean(2, dtype=torch.float32).transpose(0, 1).flatten(1)
        )
        sim = desc @ desc.T
        if method == "shared":
            return choose(sim)[0, :1]
        return sim.fill_diagonal_(torch.inf).topk(BUDGET).indices


def _views(q, k, v, ids, frames):
    """Batch eight sets at a time to bound replicated neighbor K/V memory."""
    groups = len(ids)  # One shared set, or one set per query view.
    h, d = q.shape[1], q.shape[-1]
    query = q.transpose(1, 2).reshape(groups, -1, h, d).transpose(1, 2)

    def pack(x):
        return x.transpose(1, 2).reshape(frames, -1, h, d).contiguous()

    def gather(x, indices):
        return (
            x.index_select(0, indices.flatten())
            .reshape(len(indices), -1, h, d)
            .transpose(1, 2)
        )

    keys, values = pack(k), pack(v)
    chunks = []
    for i, choice in enumerate(ids.split(8)):
        part = query[i * 8 : i * 8 + len(choice)]
        y = sdpa(part, gather(keys, choice), gather(values, choice))
        chunks.append(y.transpose(1, 2))
    return torch.cat(chunks).reshape(frames, -1, h * d)


def _partition(grid, special, device):
    """Stride-two anchors plus a fixed patch every ten positions."""
    h, w = grid
    idx = torch.arange(special + h * w)
    anchors = idx[special:].view(h, w)[::2, ::2].flatten()
    fixed = idx < special
    fixed[special + 1 :: 10] = True
    fixed[anchors] = False
    source = ~fixed
    source[anchors] = False
    fixed, source = idx[fixed], idx[source]
    inverse = torch.cat((fixed, anchors, source)).argsort()
    return tuple(a.to(device) for a in (fixed, anchors, source, inverse))


def _merge(attn, x, frames, special, plan):
    """Match within each nonreference view, then expand the attention update."""
    fixed, anchors, source, inverse = plan
    tokens = x.reshape(frames, -1, x.shape[-1])
    other = tokens[1:]
    dst = other.index_select(1, anchors)
    src = other.index_select(1, source)
    scores = F.normalize(src, dim=-1) @ F.normalize(dst, dim=-1).mT
    match = scores.argmax(-1, keepdim=True).expand_as(src)
    pooled = dst.scatter_reduce(1, match, src, "mean", include_self=True)
    reduced = torch.cat((other.index_select(1, fixed), pooled), dim=1)
    compact = torch.cat((tokens[0], reduced.flatten(0, 1)))[None]
    # The reference image stays at full resolution. Unmerge before adding
    # the residual so every patch keeps its own state in subsequent layers.
    y = attn.compute_attention(attn.qkv(compact))[0]
    ref, rest = y[: tokens.size(1)], y[tokens.size(1) :].reshape_as(reduced)
    copies = rest[:, len(fixed) :].gather(1, match)
    full = torch.cat((rest, copies), dim=1).index_select(1, inverse)
    return torch.cat((ref[None, special:], full[:, special:]))


def _forward(attn, frames, special, state, x, attn_bias=None, rope=None):
    if (
        attn.training
        or attn_bias is not None
        or rope is not None
        or len(x) != 1
    ):
        raise ValueError("Expected one unmasked global attention sequence")
    q, k, v = (
        attn.qkv(x)
        .unflatten(-1, (3, attn.num_heads, -1))
        .transpose(1, 3)
        .unbind(2)
    )
    k = attn.k_norm(k).to(v.dtype)
    tiled = q.unflatten(2, (frames, -1))
    qs = tiled[:, :, :, :special].flatten(2, 3)
    exact = sdpa(attn.q_norm(qs).to(v.dtype), k, v)
    exact = exact.transpose(1, 2).reshape(frames, special, -1)
    if "plan" in state:
        patches = _merge(attn, x, frames, special, state["plan"])
    else:
        qp = tiled[:, :, :, special:].flatten(2, 3)
        qp = attn.q_norm(qp).to(v.dtype)
        patches = _views(qp, k, v, state["views"], frames)
    y = torch.cat((exact, patches), dim=1).reshape_as(x)
    return attn.proj_drop(attn.proj(y))


@torch.inference_mode()
def infer(mapper, images, method, max_steps=4):
    """Use native attention and the upstream fixed-pass decoder throughout."""
    if method not in {"shared", "near", "merge"}:
        raise ValueError(f"Unknown view variant {method!r}")
    model = mapper.model
    agg = model.aggregator
    frames, special = len(images), agg.patch_token_start
    if frames <= (1 if method == "merge" else BUDGET):
        return mapper.loop(images, max_steps=max_steps, adaptive_stopping=False)
    state = {}

    def update(module, inputs, output):
        k = output.to(inputs[0].dtype)
        state["views"] = _select(k, frames, special, method)

    with ExitStack() as stack:
        if method == "merge":
            grid = tuple(n // model.patch_size for n in images.shape[-2:])
            state["plan"] = _partition(grid, special, mapper.device)
        else:
            norm = agg.inter_frame_blocks[0].attn.k_norm
            stack.enter_context(norm.register_forward_hook(update))
        for i in MIDDLE:
            if agg.inter_frame_attention_types[i] != "global":
                raise ValueError(f"Expected global attention in layer {i}")
            attn = agg.inter_frame_blocks[i].attn
            fn = partial(_forward, attn, frames, special, state)
            override(stack, attn, "forward", fn)
        return mapper.loop(images, max_steps=max_steps, adaptive_stopping=False)
