"""Dense fixed-point controls for the LoopMap benchmark.

Each solver proposes an input for the next evaluation of F. Stopping measures
the raw residual F(x) - x, using LoopMap's default latent-token RMSE and
cutoff. Only the last real evaluation is decoded. All history is per scene.
"""

import math
from collections import deque

import torch
from loopmap.inference import (
    LoopResult,
    Reconstruction,
    decode_cameras_and_points,
)
from loopmap.models.adaptive_stopping import (
    AdaptiveStoppingConfig,
    latent_stopping_signal,
)


def _norm(x, order=2):
    # One coefficient per scene. Treat a single vector as one sample.
    axes = tuple(range(1, x.ndim)) or (0,)
    return torch.linalg.vector_norm(x, ord=order, dim=axes, keepdim=True)


def _aitken():
    """Aitken relaxation with a weight clamped to [0.5, 1.5]."""
    previous = prev_norm = prev_weight = None

    def update(x, fx):
        nonlocal previous, prev_norm, prev_weight
        with torch.autocast(x.device.type, enabled=False):
            r = fx.float() - x.float()
            norm = _norm(r)
            one = torch.ones_like(norm)
            weight = one
            if previous is not None:
                delta = _norm(r - previous)
                # -<r_prev, r-r_prev>/||r-r_prev||² via polarization.
                # Reuse ||r_prev||, keeping only a single state-sized history.
                d2 = delta.square()
                raw = (
                    0.5
                    * prev_weight
                    * (
                        1
                        + (prev_norm.square() - norm.square())
                        / d2.clamp_min(1e-30)
                    )
                )
                safe = (
                    (delta > 1e-3 * prev_norm)
                    & (d2 > 1e-30)
                    & torch.isfinite(raw)
                    & (raw > 0)
                )
                weight = torch.where(safe, raw.clamp(0.5, 1.5), one)

            stable = torch.isfinite(norm)
            if prev_norm is not None:
                stable &= torch.isfinite(prev_norm) & (norm <= 1.25 * prev_norm)
            weight = torch.where(stable, weight, one)
            proposal = torch.addcmul(fx.float(), r, weight - 1).to(x.dtype)

            # Casting a bounded FP32 step to half precision may overflow.
            # If F itself failed, retain the finite input for the next trial.
            ok = torch.isfinite(_norm(proposal, float("inf")))
            finite_fx = torch.isfinite(_norm(fx, float("inf")))
            previous = r
            prev_norm = norm
            prev_weight = torch.where(ok, weight, one)
            return torch.where(ok, proposal, torch.where(finite_fx, fx, x))

    return update


def _dot(x, y):
    axes = tuple(range(1, x.ndim)) or (0,)
    return (x * y).sum(dim=axes, keepdim=True)


def _broyden():
    """Restart the inverse Jacobian at -I every two secant updates.

    For residual r = F(x) - x the inverse Broyden update is
    B += (s - B y) (s.T B) / (s.T B y), with step s and residual change y.
    Bound the correction to twice the current residual norm.
    """
    previous = step = factors = prev_norm = None

    def update(x, fx):
        nonlocal previous, step, factors, prev_norm
        with torch.autocast(x.device.type, enabled=False):
            # A single coefficient per scene for each rank-one correction.
            a, f = x.float(), fx.float()
            r = f - a
            norm = _norm(r)
            finite = torch.isfinite(_norm(f))
            result = torch.where(finite, f, a)
            if previous is not None:
                y = r - previous
                dy = _norm(y)
                u = step + y
                v = -step
                if factors is not None:
                    left, right = factors
                    u.addcmul_(left, -_dot(right, y))
                    v.addcmul_(right, _dot(left, step))
                den = _dot(v, y)
                accept = (
                    finite
                    & torch.isfinite(norm)
                    & torch.isfinite(prev_norm)
                    & (norm <= 1.25 * prev_norm)
                    & (dy > 1e-3 * prev_norm)
                    & torch.isfinite(den)
                    & (den.abs() > 1e-3 * _norm(v) * dy)
                    & (den.abs() > 1e-30)
                )
                v.div_(torch.where(accept, den, 1.0))

                # x - B_new r = F(x) minus the low-rank terms. Bound the
                # correction relative to this sample's current residual.
                correction = u * _dot(v, r)
                if factors is not None:
                    correction.addcmul_(left, _dot(right, r))
                length = _norm(correction)
                scale = (2.0 * norm / length.clamp_min(1e-30)).clamp_max(1)
                candidate = torch.addcmul(f, correction, -scale).to(x.dtype)
                accept &= torch.isfinite(length) & torch.isfinite(
                    _norm(candidate.float())
                )
                result = torch.where(accept, candidate.float(), result)
                # One pair is needed only between two successive updates.
                if factors is None:
                    factors = (
                        torch.where(accept, u, 0),
                        torch.where(accept, v, 0),
                    )
                else:
                    factors = None

            previous = r
            prev_norm = norm
            step = result - a
            return result.to(x.dtype)

    return update


def _mean_product(a, b):
    return (a * b).mean(dim=(1, 2, 3), keepdim=True)


def _weights(residual, past):
    """Solve a ridge-regularized residual LS problem per batch element.

    Parameterize the current weight as 1 - sum(a_i). The columns of D are
    past residuals minus the current residual r. Solve for a minimizing
    mean((r + D a)^2) + ridge * ||a||^2. The ridge penalizes departure from
    ordinary iteration, so identical residuals give exactly the latest output.
    """
    energy = _mean_product(residual, residual)
    latest = _mean_product(past[0], past[0])
    ridge = 1e-3 * torch.maximum(energy, latest).clamp_min(1e-20)
    u = past[0] - residual
    a = _mean_product(u, u) + ridge
    j = -_mean_product(u, residual)
    if len(past) == 1:
        coeff = [j / a]
        gain = j * coeff[0]
    else:
        # Closed-form 2x2 solve avoids a host-side linear solver error check.
        v = past[1] - residual
        b = _mean_product(v, v) + ridge
        c = _mean_product(u, v)
        k = -_mean_product(v, residual)
        det = a * b - c.square()
        coeff = [(b * j - c * k) / det, (a * k - c * j) / det]
        gain = j * coeff[0] + k * coeff[1]
    # Skip divergence, stagnation, or a non-finite/degenerate fit. No extra
    # model evaluation is used to validate this local linear prediction.
    accept = (
        (energy > 1e-20)
        & (energy <= 1.21 * latest)
        & (gain > 0.01 * energy)
        & torch.isfinite(gain)
    )
    return coeff, energy, accept


def _anderson():
    """Fit up to three residuals and mix the corresponding full outputs."""
    history = deque(maxlen=2)

    def update(x, fx):
        # Keep all frames in the fit. Sample a regular grid over tokens and
        # channels, using the same coordinates throughout the trajectory.
        stride = math.ceil(math.sqrt((x.numel() // x.size(0)) / 262144))
        sample = fx[:, :, ::stride, ::stride]
        residual = sample - x[:, :, ::stride, ::stride]
        result = fx
        if history:
            coeff, energy, accept = _weights(residual, [r for _, r in history])
            correction = torch.zeros_like(residual)
            for w, (old, _) in zip(coeff, history, strict=True):
                correction.addcmul_(w, old[:, :, ::stride, ::stride] - sample)
            size = _mean_product(correction, correction)
            l1 = sum(w.abs() for w in coeff)
            scale = torch.minimum(
                2.0 / l1.clamp_min(1e-20),
                2.0 * torch.sqrt(energy / size.clamp_min(1e-20)),
            ).clamp_max(1)
            # No full-size stack, past x tensors, or dense residual history.
            weights = [scale * w for w in coeff]
            mixed = fx * (1 - sum(weights))
            for w, (old, _) in zip(weights, history, strict=True):
                mixed.addcmul_(w, old)
            # Also catch nonfinite values outside the sampled grid.
            peak = torch.linalg.vector_norm(
                mixed, ord=float("inf"), dim=(1, 2, 3), keepdim=True
            )
            result = torch.where(accept & torch.isfinite(peak), mixed, fx)

        # fx is usually a strided view of the final [frame || global] cache.
        # Retaining that view would pin both streams. Keep only the global one.
        history.appendleft(
            (fx.clone(memory_format=torch.contiguous_format), residual)
        )
        return result

    return update


SOLVERS = {"aitken": _aitken, "anderson": _anderson, "broyden": _broyden}


@torch.inference_mode()
def infer(mapper, images, method, max_steps=8):
    """Run adaptive single-device inference with native dense attention."""
    if method not in SOLVERS:
        raise ValueError(f"Unknown fixed-point solver {method!r}")
    config = AdaptiveStoppingConfig(max_steps=max_steps)
    model = mapper.model
    if (
        model.training
        or model.memory_efficient_inference is not None
        or model.sequence_parallel_inference is not None
        or images.ndim != 4
        or images.shape[1] != 3
        or min(images.shape) == 0
        or not images.is_floating_point()
    ):
        raise ValueError("Use single-device eval with RGB shaped (N,3,H,W)")
    update = SOLVERS[method]()
    batch = images.to(mapper.device, non_blocking=True).unsqueeze(0)
    x = None
    signals = []
    stopped = False
    with torch.autocast(batch.device.type, enabled=False):
        replay = model.initialize_latent_state(batch)
        for step in range(1, config.max_steps + 1):
            outputs, start, fx = model.refine_latent_once(batch, replay, x)
            if x is not None:
                value = latent_stopping_signal(x, fx, start).item()
                if not math.isfinite(value):
                    raise ValueError(
                        f"Nonfinite latent residual on pass {step}"
                    )
                signals.append(value)
                stopped = value < config.cutoff
            if step == config.max_steps or stopped:
                pose, depth = model.decode_refinement(batch, outputs, start)
                break
            del outputs
            x = fx if x is None else update(x, fx)
            del fx
        c2w, intrinsics, points = decode_cameras_and_points(pose, depth)
    result = Reconstruction(
        c2w[0], intrinsics[0], depth[0].float(), points[0], step
    )
    return LoopResult({step: result}, step, stopped, step, signals)
