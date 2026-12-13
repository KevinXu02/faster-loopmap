"""Check the plotted weights against direct full softmax on small inputs."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from benchmarks import attention_capture as capture


def test_source_indices_and_normalization(tmp_path):
    source = tmp_path / "source.npz"
    values = np.arange(20 * 4 * 4 * 3, dtype=np.uint8).reshape(20, 4, 4, 3)
    np.savez(source, rgb=values)
    ids = [19, 2, *range(3, 17)]
    rgb, images = capture.inputs(source, ids)
    np.testing.assert_array_equal(rgb, values[ids])
    assert images.is_contiguous() and images.dtype == torch.float32
    torch.testing.assert_close(
        images, torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255
    )
    for bad in (ids[:-1], [2, *ids[1:]], [-1, *ids[1:]], [20, *ids[1:]]):
        with pytest.raises(ValueError, match="distinct"):
            capture.inputs(source, bad)


def test_identity_of_head_mean_and_exact_bins(tmp_path):
    rng = torch.Generator().manual_seed(12)
    frames, patches, specials = 4, 64, 17
    per_view = patches + specials
    q, k = torch.randn(2, 16, frames * per_view, 8, generator=rng)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got = capture.attention_maps(q, k, frames, specials, chunk=19)
    # Independent, full-matrix reference. The pool cuts across chunk edges.
    exact = torch.softmax((q @ k.mT) / 8**0.5, -1)
    expected = torch.stack([exact.mean(0), exact[8], exact[5]])
    groups = []
    for start in range(0, len(q[0]), per_view):
        groups.extend([slice(start, start + 1), slice(start + 1, start + 17)])
        groups.extend(
            slice(j, j + 16) for j in range(start + 17, start + per_view, 16)
        )
    pooled = torch.stack(
        [
            torch.stack([expected[:, i, j].amax((1, 2)) for j in groups], 1)
            for i in groups
        ],
        1,
    )
    torch.testing.assert_close(got["matrix"], pooled)
    queries = expected[:, specials:per_view]
    tiled = queries.reshape(3, patches, frames, per_view)
    torch.testing.assert_close(got["pair"], tiled[:, :, 1, specials:])
    torch.testing.assert_close(got["by_view"], tiled.sum(-1))
    torch.testing.assert_close(
        got["special"], tiled[..., :specials].sum((2, 3))
    )
    assert torch.all(got["pair"].sum(-1) < got["by_view"][:, :, 1])
    assert all(x.dtype == torch.float32 for x in got.values())
    capture.save(tmp_path / "1-maps.npz", got)
    with np.load(tmp_path / "1-maps.npz") as archive:
        assert set(archive) == {
            "pair",
            "special",
            "matrix",
            "by_view",
            "top_mass",
        }
        for name in archive.files:
            np.testing.assert_array_equal(archive[name], got[name].numpy())


def test_rank_after_head_mean_and_across_frame_boundaries():
    # Six 128-key blocks of patches, so the top 20% uses two blocks.
    # Block two crosses a frame boundary after the special tokens are removed.
    rng = torch.Generator().manual_seed(32)
    frames, patches = 4, 192
    per_view = patches + 17
    q, k = torch.randn(2, 16, frames * per_view, 4, generator=rng)
    result = capture.attention_maps(q, k, frames, chunk=67)
    logits = q[:, 17:per_view] @ k.mT / 2
    heads = logits.softmax(-1)
    mask = torch.arange(per_view * frames) % per_view >= 17

    def concentration(probs):
        groups = probs[..., mask].reshape(-1, patches, 6, 128).sum(-1)
        two = groups.sort(dim=-1).values[..., -2:].sum(-1)
        return two / groups.sum(-1)

    expected = concentration(torch.stack((heads.mean(0), heads[8], heads[5])))
    torch.testing.assert_close(result["top_mass"], expected)
    assert not torch.allclose(expected[0], concentration(heads).mean(0))


def test_norm_hooks_capture_real_global_attention_without_changing_outputs():
    from loopmap.models.layers.attention import SelfAttention

    layer = SelfAttention(dim=64, num_heads=16, use_qk_norm=True).eval()
    agg = SimpleNamespace(
        inter_frame_blocks=[None] * 15 + [SimpleNamespace(attn=layer)],
        inter_frame_attention_types=["global"] * 16,
        patch_token_start=17,
    )
    x = torch.randn(8, 1, 40, 64)
    actual = []

    def loop(images, *, max_steps, adaptive_stopping):
        assert max_steps == 8 and not adaptive_stopping
        actual.extend(layer(batch, rope=None) for batch in x)
        return SimpleNamespace(executed_steps=8)

    mapper = SimpleNamespace(
        model=SimpleNamespace(aggregator=agg, patch_size=16), loop=loop
    )
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        observed = capture.observe(mapper, None)
        assert tuple(observed) == (1, 2, 4, 8)
        for step, (q, k) in observed.items():
            batch = x[step - 1]
            torch.testing.assert_close(actual[step - 1], layer(batch))
            _, _, value = layer.qkv(batch).view(1, 40, 3, 16, 4).unbind(2)
            out = F.scaled_dot_product_attention(
                q[None], k[None], value.transpose(1, 2)
            )
            out = layer.proj(out.transpose(1, 2).reshape(1, 40, 64))
            torch.testing.assert_close(out, actual[step - 1])
    assert not layer.q_norm._forward_hooks and not layer.k_norm._forward_hooks
