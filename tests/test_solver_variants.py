"""Check the dense solvers' proposals, residuals and decoded endpoints."""

import pytest
import torch
from loopmap import LoopMapper
from loopmap.models.adaptive_stopping import latent_stopping_signal

from benchmarks import solver_variants as solvers


@pytest.mark.parametrize("method", solvers.SOLVERS)
def test_solver_loop(tiny_model, monkeypatch, method):
    """Use F(x)-x for stopping and decode one evaluated endpoint."""
    mapper = LoopMapper(tiny_model, device="cpu")
    images = torch.rand(3, 3, 32, 48)
    baseline = mapper.loop(images, max_steps=8)
    refine = tiny_model.refine_latent_once
    decode = tiny_model.decode_refinement
    changes, endpoints = [], []

    def track_pass(batch, replay, x):
        outputs, start, fx = refine(batch, replay, x)
        if x is not None:
            changes.append(latent_stopping_signal(x, fx, start).item())
        return outputs, start, fx

    def track_decode(*args):
        endpoints.append(len(changes) + 1)
        return decode(*args)

    monkeypatch.setattr(tiny_model, "refine_latent_once", track_pass)
    monkeypatch.setattr(tiny_model, "decode_refinement", track_decode)
    result = solvers.infer(mapper, images, method)
    assert endpoints == [result.executed_steps] == [result.stop_step]
    assert result.signals == changes
    assert changes[:2] == baseline.signals[:2]
    assert all(v >= 0.2 for v in changes[:-1])
    assert result.stopped == (changes[-1] < 0.2)
    assert result.stopped or result.executed_steps == 8
    again = solvers.infer(mapper, images, method)
    assert result.signals == again.signals
    torch.testing.assert_close(result.primary.points, again.primary.points)
    # Before a solver can change any input, it must match upstream exactly.
    short = solvers.infer(mapper, images, method, max_steps=3)
    expected = mapper.loop(images, max_steps=3)
    assert short.signals == expected.signals
    for key in ("depth", "camera_to_world", "intrinsics", "points"):
        torch.testing.assert_close(
            getattr(short.primary, key),
            getattr(expected.primary, key),
            atol=0,
            rtol=0,
        )


@pytest.mark.parametrize("method", solvers.SOLVERS)
def test_relaxation_and_fallback(method):
    update = solvers.SOLVERS[method]()
    x = torch.zeros(3, 1, 2, 4)
    first = update(x, x + 1)
    torch.testing.assert_close(first, x + 1)
    # Constant and growing residuals fall back, the contraction accelerates.
    fx = first + torch.tensor([1.0, 2.0, 0.5])[:, None, None, None]
    out = update(first, fx)
    torch.testing.assert_close(out[:2], fx[:2])
    # Aitken clips the factor to 1.5. Anderson fits with ridge = 0.001.
    target = {"aitken": 1.75, "anderson": 1.5 + 0.125 / 0.251, "broyden": 2}
    torch.testing.assert_close(out[2], torch.full_like(out[2], target[method]))


def test_anderson_ridge_fit():
    errors = torch.randn(
        3, 2, 4, 5, 6, generator=torch.Generator().manual_seed(8)
    )
    weights, _, _ = solvers._weights(errors[0], list(errors[1:]))
    for i in range(2):
        r, last, older = errors[:, i].double().flatten(1)
        d = torch.stack((last - r, older - r), dim=1)
        ridge = 1e-3 * torch.maximum(r @ r, last @ last)
        expected = torch.linalg.solve(d.T @ d + ridge * torch.eye(2), -d.T @ r)
        actual = torch.stack([w[i].squeeze() for w in weights])
        torch.testing.assert_close(actual, expected.float())


def test_inverse_broyden_restarts():
    """Compare two rank-one corrections per cycle with a dense inverse."""
    update = solvers.SOLVERS["broyden"]()
    a = torch.tensor([[0.4, 0.1, 0.0], [-0.05, 0.6, 0.1], [0.0, 0.0, 0.2]])
    x = torch.zeros(3)
    prev_x = prev_r = None
    for j in range(5):
        fx = a @ x + torch.tensor([1.0, -0.5, 0.8])
        r = fx - x
        if j == 0 or j % 2 == 1:
            inv = -torch.eye(3)
        if j:
            s, y = x - prev_x, r - prev_r
            inv += torch.outer(s - inv @ y, inv.T @ s) / (s @ inv @ y)
        predicted = update(x, fx)
        torch.testing.assert_close(predicted, x - inv @ r)
        prev_x, prev_r, x = x, r, predicted


def test_invalid_arguments(tiny_model):
    mapper = LoopMapper(tiny_model, device="cpu")
    images = torch.rand(3, 3, 32, 48)
    with pytest.raises(ValueError, match="Unknown fixed-point"):
        solvers.infer(mapper, images, "unknown")
    with pytest.raises(ValueError, match="max_steps"):
        solvers.infer(mapper, images, "anderson", max_steps=0)
