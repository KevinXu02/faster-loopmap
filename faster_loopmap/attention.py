"""Apply temporary overrides only to the supplied mapper."""

from contextlib import ExitStack, contextmanager
from functools import partial

from torch.nn.functional import scaled_dot_product_attention as sdpa


def override(stack, obj, name, function):
    """Restore an instance method or remove a new shadow on scope exit."""
    if name in vars(obj):
        stack.callback(setattr, obj, name, vars(obj)[name])
    else:
        stack.callback(delattr, obj, name)
    setattr(obj, name, function)


def _compute(module, attend, meta, qkv, attn_bias=None, rope=None):
    from .fused import project_qk

    if attn_bias is not None or module.training:
        raise ValueError("Accelerated attention requires unmasked eval mode")
    b, n, width = qkv.shape
    q, k, v = project_qk(qkv, module, rope)
    y = sdpa(q, k, v) if attend is None else attend(q, k, v, **meta)
    return y.transpose(1, 2).reshape(b, n, width // 3)


@contextmanager
def accelerate(mapper, images, policy):
    from . import fused, head, hybrid

    if policy not in {"dense", "head", "hybrid"}:
        raise ValueError(f"Unknown policy {policy!r}")
    attend = {"dense": None, "hybrid": hybrid.attend}.get(policy)
    if policy == "head":
        attend = head.make()
    model = mapper.model
    agg = model.aggregator
    grid = tuple(size // model.patch_size for size in images.shape[-2:])
    meta = dict(frames=len(images), special=agg.patch_token_start, grid_hw=grid)
    with ExitStack() as stack:
        fused.optimize_blocks(stack, model)
        for block in agg.frame_blocks:
            a = block.attn
            override(
                stack, a, "compute_attention", partial(_compute, a, None, {})
            )
        for i, block in enumerate(agg.inter_frame_blocks):
            if agg.inter_frame_attention_types[i] == "global":
                a = block.attn
                fn = partial(_compute, a, attend, dict(meta, layer=i))
                override(stack, a, "compute_attention", fn)
        yield
