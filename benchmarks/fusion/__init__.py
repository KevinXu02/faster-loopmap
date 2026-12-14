"""Experimental attention backends for one exclusive LoopMap process."""

import math
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

METHODS = ("current", "add", "packed", "packed-add", "deep", "flex")


def flex_op(q, k, v, bias):
    from torch.nn.attention.flex_attention import flex_attention

    def modify(score, b, h, q_idx, kv_idx):
        return score + bias[kv_idx]

    return flex_attention(
        q, k, v, score_mod=modify, kernel_options={"BACKEND": "TRITON"}
    )


def _flex():
    import torch

    compiled = torch.compile(flex_op, dynamic=True, fullgraph=True)
    biases = {}

    def combine(q, k, v, local_count, ratio):
        key = k.shape[2], local_count, ratio, q.device
        if key not in biases:
            bias = torch.zeros(k.shape[2], device=q.device)
            bias[local_count:] = math.log(ratio)
            biases[key] = bias
        return compiled(q, k, v, biases[key])

    return combine


@contextmanager
def backend(name):
    """Patch process-wide aggregator functions and restore them on exit."""
    from faster_loopmap import head

    if name not in METHODS:
        raise ValueError(name)
    with ExitStack() as scope:
        if name == "flex":
            scope.enter_context(patch.object(head, "_combine", _flex()))
        if name in ("add", "deep", "packed-add"):
            from faster_loopmap import fused

            from .residual import block, residual_only

            impl = block if name == "deep" else residual_only
            scope.enter_context(patch.object(fused, "_block", impl))
        if name in ("packed", "packed-add", "deep"):
            from . import packed

            scope.enter_context(patch.object(head, "make", packed.make))
        yield


def reconstruct(mapper, images, *, method, max_steps=32):
    from faster_loopmap.stack import reconstruct_oneshot

    with backend(method):
        return reconstruct_oneshot(mapper, images, max_steps=max_steps)
