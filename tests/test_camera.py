import numpy as np
import pytest
import torch
from loopmap import LoopMapper

from benchmarks.analyze import stop_step
from benchmarks.pose import PoseScore
from faster_loopmap.ensemble import average_cameras, reconstruct_ensemble
from faster_loopmap.ensemble.window import suffix_length


def make_encoded():
    x = torch.zeros(6, 3, 9)
    x[..., 6:] = 1
    x[..., 0] = torch.tensor([0.0, -1.0, -2.0])
    return x


def test_alignment_and_window():
    x = make_encoded()
    x[0, :, :3] *= 3
    x[0, :, 0] += 5
    x[0, :, 3:7] = torch.tensor([0.0, 0.0, 1.0, 0.0])
    x[1, :, 6] *= -1
    size = (32, 48)
    c2w, k = average_cameras(x, size)
    torch.testing.assert_close(c2w[:, 0, 3], torch.arange(3.0))
    torch.testing.assert_close(c2w[0], torch.eye(4))
    torch.testing.assert_close(torch.linalg.det(c2w[:, :3, :3]), torch.ones(3))
    assert torch.isfinite(k).all()
    assert suffix_length(x, size, "stable") == 6
    x[3, :, 8] *= 1.5
    assert suffix_length(x, size, "stable") == 2
    assert suffix_length(x, size, "last3") == 3
    assert suffix_length(x, size, "all") == 6
    x[-1, -1, 0] = -20
    assert suffix_length(x, size, "stable") == 1


def test_zero_baseline():
    x = make_encoded()
    c2w, _ = average_cameras(x[:, :1], (64, 64))
    torch.testing.assert_close(c2w[0], torch.eye(4))


@pytest.mark.parametrize(
    ("k", "window"), [(3, "all"), (5, "stable"), (8, "all"), (8, "last3")]
)
def test_one_depth_decode(tiny_model, k, window):
    mapper = LoopMapper(tiny_model, device="cpu")
    images = torch.rand(3, 3, 32, 48)
    baseline = mapper.loop(images, max_steps=k, adaptive_stopping=False).primary
    heads, depths = [], []
    with (
        tiny_model.camera_head.register_forward_hook(
            lambda *_: heads.append(1)
        ),
        tiny_model.dense_head.register_forward_hook(
            lambda *_: depths.append(1)
        ),
    ):
        result = reconstruct_ensemble(mapper, images, steps=k, window=window)
    assert len(heads) == k - 2
    assert len(depths) == 1
    assert result.executed_steps == k
    output = result.primary
    torch.testing.assert_close(output.depth, baseline.depth, rtol=0, atol=0)
    torch.testing.assert_close(output.camera_to_world[0], torch.eye(4))
    assert torch.isfinite(output.points).all()
    if k == 3:
        torch.testing.assert_close(
            output.camera_to_world,
            baseline.camera_to_world,
            atol=2e-6,
            rtol=1e-5,
        )


def test_pose_metric_and_stopping():
    truth = np.repeat(np.eye(4)[None], 3, axis=0)
    truth[:, 0, 3] = np.arange(3)
    score = PoseScore(truth, np.ones((3, 3)))
    pred = truth.copy()
    pred[:, :3, 3] *= 8
    pred[:, :3, 3] += 10
    assert score(pred)["auc5"] == pytest.approx(100)
    pred[:, 0, 3] *= -1
    assert score(pred)["auc5"] == pytest.approx(0)
    assert stop_step(np.ones(31)) == 32
    assert stop_step(np.array([0.2, 0.1] + [1.0] * 29)) == 3


def test_adaptive_matches_original_stop_and_depth(tiny_model):
    mapper = LoopMapper(tiny_model, device="cpu")
    images = torch.rand(3, 3, 32, 48)
    expected = mapper.loop(images, max_steps=8)
    result = reconstruct_ensemble(
        mapper, images, steps=8, adaptive=True, window="stable"
    )
    assert result.executed_steps == expected.executed_steps
    assert result.stopped == expected.stopped
    assert result.signals == pytest.approx(expected.signals)
    torch.testing.assert_close(
        result.primary.depth, expected.primary.depth, rtol=0, atol=0
    )


def test_early_stop_has_one_head(tiny_model, monkeypatch):
    import faster_loopmap.ensemble as ensemble

    monkeypatch.setattr(
        ensemble, "latent_stopping_signal", lambda *_: torch.tensor(0.0)
    )
    mapper = LoopMapper(tiny_model, device="cpu")
    images = torch.rand(2, 3, 32, 48)
    calls = []
    with tiny_model.camera_head.register_forward_hook(
        lambda *_: calls.append(1)
    ):
        result = reconstruct_ensemble(
            mapper, images, adaptive=True, window="stable"
        )
    assert result.executed_steps == 2
    assert result.stopped
    assert len(calls) == 1
    assert result.primary.depth.shape == (2, 32, 48)


def test_gate_requires_both_stability_and_low_residual():
    from faster_loopmap.ensemble import may_exit

    cams = list(make_encoded()[:3].split(1))
    hw = (32, 48)
    for k in range(5, 32):
        assert may_exit(cams, hw, [0.7] * (k - 1))
    assert not may_exit(cams, hw, [0.7] * 3)
    assert not may_exit(cams, hw, [0.7] * 31)
    assert not may_exit(cams, hw, [1.0] * 4)
    assert not may_exit(cams, hw, [0.6, 0.6, 0.3, 0.7])
    cams[0][:, :, 8] *= 1.5
    assert not may_exit(cams, hw, [0.7] * 4)


@pytest.mark.parametrize(
    ("residual", "k", "reason"),
    [
        (0.7, 5, "camera"),
        ([1.0] * 7 + [0.7], 9, "camera"),
        (1.0, 10, "cap"),
        (0.1, 2, "latent"),
    ],
)
@pytest.mark.parametrize("window", ["stable", "last"])
def test_gate_causality_and_decode(
    tiny_model, monkeypatch, residual, k, reason, window
):
    import faster_loopmap.ensemble as ensemble

    signals = iter(residual if isinstance(residual, list) else [residual] * 9)
    monkeypatch.setattr(
        ensemble,
        "latent_stopping_signal",
        lambda *_: torch.tensor(next(signals)),
    )
    monkeypatch.setattr(
        tiny_model.camera_head, "forward", lambda *a, **kw: make_encoded()[:1]
    )
    mapper = LoopMapper(tiny_model, device="cpu")
    images = torch.rand(3, 3, 32, 48)
    baseline = mapper.loop(images, max_steps=k, adaptive_stopping=False).primary
    if window == "last":
        monkeypatch.setattr(
            ensemble,
            "average_cameras",
            lambda *_: pytest.fail("Should not align or average"),
        )
    poses, depths = [], []
    with (
        tiny_model.camera_head.register_forward_hook(
            lambda *_: poses.append(1)
        ),
        tiny_model.dense_head.register_forward_hook(
            lambda *_: depths.append(1)
        ),
    ):
        result = reconstruct_ensemble(
            mapper,
            images,
            adaptive=True,
            early_exit=True,
            window=window,
            steps=10,
        )
    assert result.exit_reason == reason
    assert result.executed_steps == k
    assert len(poses) == max(k - 2, 1)
    assert len(depths) == 1
    torch.testing.assert_close(
        result.primary.depth, baseline.depth, rtol=0, atol=0
    )

    if window == "last":
        assert result.averaged_cameras == 1
        for attr in ("points", "camera_to_world", "intrinsics"):
            torch.testing.assert_close(
                getattr(result.primary, attr),
                getattr(baseline, attr),
                rtol=0,
                atol=0,
            )
