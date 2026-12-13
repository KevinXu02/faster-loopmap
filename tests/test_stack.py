from contextlib import contextmanager

import pytest
import torch
from loopmap import LoopMapper

import faster_loopmap.stack as stack


@pytest.mark.parametrize(
    ("residual", "limit", "passes", "reason"),
    [
        (0.1, 10, 3, "latent"),
        (0.7, 10, 6, "camera"),
        ([1.0] * 7 + [0.7, 0.7], 32, 10, "camera"),
        ([1.0] * 29 + [0.7, 0.7], 32, 32, "camera"),
        (1.0, 10, 10, "cap"),
        (0.7, 5, 5, "cap"),
        (1.0, 3, 3, "cap"),
    ],
)
def test_stack_schedule(
    tiny_model, monkeypatch, residual, limit, passes, reason
):
    """Run the real tiny loop, replacing GPU kernels and signal inputs only."""
    mapper = LoopMapper(tiny_model, device="cpu")
    images = torch.rand(3, 3, 32, 48)
    pose = torch.zeros(1, 3, 9)
    pose[..., 6:] = 1
    pose[0, :, 0] = torch.tensor([0.0, -1.0, -2.0])
    monkeypatch.setattr(
        tiny_model.camera_head, "forward", lambda *a, **kw: pose
    )
    expected = mapper.loop(
        images, max_steps=passes, adaptive_stopping=False
    ).primary

    signals = iter(
        residual if isinstance(residual, list) else [residual] * limit
    )
    monkeypatch.setattr(
        stack, "latent_stopping_signal", lambda *_: torch.tensor(next(signals))
    )
    actions = []
    policies = []
    original = tiny_model.refine_latent_once

    @contextmanager
    def patched(mapper, images, policy):
        policies.append(policy)
        try:
            yield
        finally:
            policies.pop()

    def refine(*args):
        actions.append(policies[-1])
        return original(*args)

    monkeypatch.setattr(stack, "accelerate", patched)
    monkeypatch.setattr(tiny_model, "refine_latent_once", refine)
    cameras = []
    depths = []
    with (
        tiny_model.camera_head.register_forward_hook(
            lambda *_: cameras.append(len(actions))
        ),
        tiny_model.dense_head.register_forward_hook(
            lambda *_: depths.append(len(actions))
        ),
    ):
        result = stack.reconstruct_stack(mapper, images, max_steps=limit)
    assert actions == ["dense"] + ["head"] * (passes - 2) + ["dense"]
    assert cameras == list(range(3, passes + 1))
    assert depths == [passes]
    assert result.executed_steps == result.stop_step == passes
    assert result.stopped == (reason != "cap")
    assert result.exit_reason == reason
    assert len(result.signals) == passes - 1
    assert result.averaged_cameras == passes - 2
    torch.testing.assert_close(
        result.primary.depth, expected.depth, rtol=0, atol=0
    )
    torch.testing.assert_close(result.primary.points, expected.points)
    torch.testing.assert_close(
        result.primary.camera_to_world, expected.camera_to_world
    )


def test_stack_dense_jump_uses_final_camera(monkeypatch):
    maps = torch.zeros(3, 3, 9)
    maps[..., 6:] = 1
    maps[..., 0] = torch.tensor([0.0, -1.0, -2.0])
    maps[-1, -1, 0] = -5

    def fail(*args):
        pytest.fail("A single prediction must bypass camera averaging")

    monkeypatch.setattr(stack, "average_cameras", fail)
    depth = torch.ones(1, 3, 32, 48)
    encodings = list(maps.split(1))
    result, length = stack._decode(encodings, depth, 5)
    assert length == 1
    assert result.camera_to_world[-1, 0, 3].item() == 5
    assert torch.isfinite(result.points).all()


def test_stack_requires_three_passes(tiny_model):
    mapper = LoopMapper(tiny_model, device="cpu")
    with pytest.raises(ValueError, match="three passes"):
        stack.reconstruct_stack(mapper, torch.rand(3, 3, 32, 48), max_steps=2)


@pytest.mark.parametrize("fail", [True, False])
def test_oneshot_restores_attention_backend(monkeypatch, fail):
    original = torch.backends.cuda.cudnn_sdp_enabled()

    def run(mapper, images, *, max_steps, fused):
        assert not torch.backends.cuda.cudnn_sdp_enabled()
        assert torch.backends.cuda.flash_sdp_enabled()
        assert not fused and max_steps == 9
        if fail:
            raise RuntimeError("upstream failure")
        return "ok"

    monkeypatch.setattr(stack, "reconstruct_stack", run)
    if fail:
        with pytest.raises(RuntimeError, match="upstream failure"):
            stack.reconstruct_oneshot(None, None, fused=False, max_steps=9)
    else:
        assert (
            stack.reconstruct_oneshot(None, None, fused=False, max_steps=9)
            == "ok"
        )
    assert torch.backends.cuda.cudnn_sdp_enabled() == original


def test_native_qkv_matches_standard_attention():
    from loopmap.models.layers.attention import SelfAttention

    from faster_loopmap.stack.native import compute

    a = SelfAttention(128, num_heads=16, use_qk_norm=True).eval()
    qkv = torch.randn(1, 40, 384)
    rope = torch.randn(32, 8)
    kwargs = dict(rope=(rope.sin(), rope.cos()))
    expected = a.compute_attention(qkv, **kwargs)
    result = compute(
        a, torch.nn.functional.scaled_dot_product_attention, {}, qkv, **kwargs
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_public_default_uses_combined_by_head_method(monkeypatch):
    from faster_loopmap import reconstruct

    def call(mapper, images, *, max_steps, fused=True):
        assert fused
        return max_steps

    monkeypatch.setattr(stack, "reconstruct_oneshot", call)
    assert reconstruct(None, None) == 32
    assert reconstruct(None, None, method="oneshot", max_steps=8) == 8
