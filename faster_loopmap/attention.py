"""Alternate within-view and cross-view attention without changing the model."""

import math
from functools import lru_cache

import torch
from loopmap.models.accelerated import fused_ops
from loopmap.models.accelerated.schedule import _run_global_block_accelerated
from torch.nn.functional import scaled_dot_product_attention as sdpa

from .kernels import _finish, _pack, project_qk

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


def _global(block, x, chunk, attend, layer):
    z = fused_ops.layer_norm_to_bf16(x, block.norm1)
    qkv = fused_ops.linear_bf16(z, block.attn.qkv)
    del z
    q, k, v = project_qk(qkv.unsqueeze(0), block.attn)
    attended = attend(q, k, v, layer).transpose(1, 2).reshape_as(x)
    del q, k, v, qkv
    for i in range(0, len(x), chunk):
        sl = slice(i, i + chunk)
        fused_ops.finish_block_inplace(block, x[sl], attended[sl])


def _coverage_layout(layer, views, count, special, config, device):
    """Draw one stratified grid over the concatenated patches, shared by heads."""
    patches = count - special
    total = views * patches
    keep = min(
        total, max(config.min_sampled_keys, round(config.budget * views * count))
    )
    generator = torch.Generator(device=device).manual_seed(1597 + layer)
    offsets = torch.arange(keep, device=device) + torch.rand(
        keep, device=device, generator=generator
    )
    ids = (offsets * (total / keep)).long().clamp_max_(total - 1)
    # Translate patch numbers to frame-major indices, skipping each prefix.
    ids += (ids // patches + 1) * special
    prefix = torch.arange(views * count, device=device).view(views, count)[:, :special]
    return torch.cat((prefix.flatten(), ids)), math.log(total / keep)


def _coverage_attention(q, k, v, prefix, log_scale):
    """Merge exact special keys and area-weighted patch keys for every query."""
    flash = torch.ops.aten._scaled_dot_product_flash_attention
    q, k, v = (t.unsqueeze(0) for t in (q, k, v))
    a, sa = flash(q, k[:, :, :prefix], v[:, :, :prefix])[:2]
    b, sb = flash(q, k[:, :, prefix:], v[:, :, prefix:])[:2]
    weight = (sb - sa + log_scale).sigmoid().unsqueeze(-1)
    out = torch.lerp(a, b, weight.to(a.dtype))
    return out[0].transpose(0, 1).contiguous().flatten(1)


def _coverage_block(block, x, chunk, prefix, indices, log_scale):
    """Use Balanced's fused projections, residuals and MLP without clustering."""
    n, channels = x.shape
    heads = block.attn.num_heads
    dim = channels // heads
    q = x.new_empty((heads, n, dim), dtype=torch.bfloat16)
    k, v = torch.empty_like(q), torch.empty_like(q)
    for start in range(0, n, chunk):
        z = fused_ops.layer_norm_to_bf16(x[start : start + chunk], block.norm1)
        proj = fused_ops.linear_bf16(z, block.attn.qkv)
        fused_ops.normalize_heads(
            proj, block.attn, (q, k, v), (0, n * dim, dim), first_row=start
        )
        del z, proj
    k = k.index_select(1, indices)
    v = v.index_select(1, indices)
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        attended = _coverage_attention(q[:, sl], k, v, prefix, log_scale)
        fused_ops.finish_block_inplace(block, x[sl], attended)
        del attended


def sampled_refinement(model, original, size, device, *, skip_clustering=False):
    """Build a per-sequence refinement schedule.

    Dense inputs sample heads on middle iterations. Long sparse inputs use
    coverage in broad-only layers on every iteration, including the endpoints.
    """
    agg = model.aggregator
    mem = model.memory_efficient_inference
    config = model.accelerated_inference
    session = model._accelerated_session
    _, views, count, dim = original.shape
    start = model.patch_token_start
    grid = tuple(s // model.patch_size for s in size)
    if skip_clustering:
        layout = lru_cache(maxsize=24)(_coverage_layout)
    else:
        attend = sparse_attention(views, start, grid)
    frame_chunk = mem.frames_per_chunk(count)
    rope = agg.patch_rope(grid, device)

    def refine(latent, retain):
        tokens = fused_ops.build_aggregator_input(
            model.token_fusion, original, latent, mem, device
        )
        session.step += 1
        outputs = [None] * agg.depth
        frames = tokens.view(views, count, dim)
        special = tokens[:, :, :start]
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for i, (local, cross) in enumerate(
                zip(agg.frame_blocks, agg.inter_frame_blocks, strict=True)
            ):
                for part in frames.split(frame_chunk):
                    fused_ops.run_dense_block_inplace(local, part, rope)
                saved = None
                if retain == "dense" and i in agg.cached_layer_indices:
                    saved = tokens.new_empty(
                        (1, views, count, 2 * dim), device=original.device
                    )
                elif retain == "camera" and i == agg.depth - 1:
                    saved = tokens.new_empty((1, views, start, 2 * dim))
                if saved is not None:
                    saved[..., :dim] = tokens[:, :, : saved.shape[2]]
                if agg.inter_frame_attention_types[i] == "global":
                    x = frames.view(-1, dim)
                    if not skip_clustering:
                        _global(cross, x, mem.chunk_tokens, attend, i)
                    elif i in _PROTECT:
                        _run_global_block_accelerated(
                            cross, x, mem.chunk_tokens, count, start, i, config, session
                        )
                    else:
                        _coverage_block(
                            cross,
                            x,
                            mem.chunk_tokens,
                            views * start,
                            *layout(i, views, count, start, config, device),
                        )
                else:
                    registers = special.contiguous().view(1, views * start, dim)
                    fused_ops.run_dense_block_inplace(cross, registers, None)
                    special.copy_(registers.view_as(special))
                    del registers
                if saved is not None:
                    saved[..., dim:] = tokens[:, :, : saved.shape[2]]
                    outputs[i] = saved
        return outputs, tokens.to(original.device)

    return refine
