"""Verify the isolated middle-layer variants against small CPU references."""

import pytest
import torch
import torch.nn.functional as F
from loopmap import LoopMapper
from loopmap.models.layers.attention import SelfAttention

from benchmarks import view_variants as variants
from benchmarks.view_transfer import choose


@pytest.mark.parametrize("method", ["shared", "near"])
def test_selected_views_match_dense_mask(method):
    torch.manual_seed(44)
    # A partial final batch of query views checks order across chunk boundaries.
    frames, tokens, special = 27, 5, 2
    length = frames * tokens
    x = torch.randn(1, length, 16)
    attn = SelfAttention(16, num_heads=2, use_qk_norm=True).eval()
    q, k, v = attn.qkv(x).view(1, length, 3, 2, 8).transpose(1, 3).unbind(2)
    q, k = attn.q_norm(q), attn.k_norm(k)
    ids = variants._select(k, frames, special, method)
    patches = k.transpose(1, 2).reshape(frames, tokens, -1)[:, special:]
    desc = F.normalize(patches.mean(1))
    expected = choose(desc @ desc.T)[0 if method == "shared" else 2]
    assert torch.equal(ids.expand_as(expected), expected)
    if method == "near":
        assert (ids == torch.arange(frames)[:, None]).any(1).all()

    allow = torch.zeros(frames, frames, dtype=torch.bool)
    allow.scatter_(1, expected, True)
    mask = allow.repeat_interleave(tokens, 0).repeat_interleave(tokens, 1)
    mask[torch.arange(length) % tokens < special] = True
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    reference = attn.proj(y.transpose(1, 2).reshape_as(x))
    out = variants._forward(attn, frames, special, {"views": ids}, x)
    torch.testing.assert_close(out, reference)


def test_merge_within_view_and_restore_positions():
    torch.manual_seed(19)
    attn = SelfAttention(16, num_heads=2, use_qk_norm=True).eval()
    # Three 2x4 images with two specials each. Keep patch 1, anchor 0 and 2.
    x = torch.randn(3, 10, 16)
    src = [5, 6, 7, 8, 9]
    for i, anchor in ((1, 2), (2, 4)):
        x[i, src] = x[i, anchor] * 2
    small = x[1:, [0, 1, 3, 2, 4]].clone()
    # Every other patch picked one anchor, with the anchor itself in the mean.
    small[0, 3] *= 11 / 6
    small[1, 4] *= 11 / 6
    compact = torch.cat((x[0], small.flatten(0, 1)))
    y = attn(compact[None])[0]
    full = x.reshape(1, -1, 16)
    reference = attn(full).reshape_as(x)
    reference[0, 2:] = y[2:10]
    reference[1, 2:] = y[10:15][[3, 2, 4] + [3] * 5]
    reference[2, 2:] = y[15:20][[3, 2, 4] + [4] * 5]
    state = {"plan": variants._partition((2, 4), 2, "cpu")}
    out = variants._forward(attn, 3, 2, state, full)
    torch.testing.assert_close(out.reshape_as(x), reference)


@pytest.mark.parametrize("method", ["shared", "near", "merge"])
def test_fixed_loop_and_hook_cleanup(tiny_model, monkeypatch, method):
    mapper = LoopMapper(tiny_model, device="cpu")
    assert variants.MIDDLE == (11, 12, 13, 15, 16)
    monkeypatch.setattr(variants, "MIDDLE", (2, 3))
    calls = []
    select = variants._select

    def record(*args):
        calls.append(args[-1])
        return select(*args)

    monkeypatch.setattr(variants, "_select", record)
    images = torch.rand(26, 3, 32, 48)
    result = variants.infer(mapper, images, method)
    assert result.executed_steps == 4 and not result.stopped
    assert torch.isfinite(result.primary.depth).all()
    assert result.primary.camera_to_world.shape[0] == len(images)
    assert calls == ([] if method == "merge" else [method] * 4)
    blocks = tiny_model.aggregator.inter_frame_blocks
    assert not blocks[0].attn.k_norm._forward_hooks
    assert all("forward" not in vars(block.attn) for block in blocks)
