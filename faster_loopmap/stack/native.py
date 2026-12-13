"""Use standard PyTorch operations for the sparse middle of the stack."""

from contextlib import ExitStack, contextmanager
from functools import partial

from .. import head
from ..attention import override


def compute(module, attend, meta, qkv, attn_bias=None, rope=None):
    if attn_bias is not None or module.training:
        raise ValueError("Expected unmasked inference")
    b, n, width = qkv.shape
    q, k, v = qkv.view(b, n, 3, module.num_heads, -1).transpose(1, 3).unbind(2)
    if module.use_qk_norm:
        q, k = module.q_norm(q), module.k_norm(k)
    if rope is not None:
        q, k = module.apply_rope(q, k, rope)
    y = attend(q, k, v, **meta)
    return y.transpose(1, 2).reshape(b, n, width // 3)


@contextmanager
def native(mapper, images, policy):
    if policy == "dense":
        yield
        return
    if policy != "head":
        raise ValueError("Native stack supports dense and head attention")
    model = mapper.model
    agg = model.aggregator
    grid = tuple(size // model.patch_size for size in images.shape[-2:])
    meta = dict(frames=len(images), special=agg.patch_token_start, grid_hw=grid)
    attend = head.make()
    with ExitStack() as stack:
        for i, block in enumerate(agg.inter_frame_blocks):
            if agg.inter_frame_attention_types[i] == "global":
                a = block.attn
                fn = partial(compute, a, attend, dict(meta, layer=i))
                override(stack, a, "compute_attention", fn)
        yield
