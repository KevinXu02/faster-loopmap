"""Camera convergence and adaptive inference."""

import math
from contextlib import nullcontext
from dataclasses import dataclass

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
from loopmap.utils.camera import encoding_to_camera


@dataclass
class MonitoredLoop(LoopResult):
    camera_changes: list | None = None


def camera_state(pose, size):
    """Cameras in view 0 axes, centered and normalized for unknown scale."""
    extr, K = encoding_to_camera(pose.float(), size)
    R = extr[0, :, :3, :3]
    orientation = R[:1] @ R.mT
    centers = -(orientation @ extr[0, :, :, 3:]).squeeze(-1)
    centers = centers - centers.mean(0)
    radius = centers.square().sum(-1).mean().sqrt()
    return (
        orientation,
        centers / radius.clamp_min(1e-8),
        K[0, :, (0, 1), (0, 1)],
    )


def camera_change(previous, current):
    """RMS degrees, fractional trajectory change and log focal change."""
    rotation, position, focal = current
    r, p, f = previous
    half_sine = (rotation - r).norm(dim=(-1, -2)) / math.sqrt(8)
    angles = torch.rad2deg(2 * torch.asin(half_sine.clamp_max(1)))
    displacement = (position - p).square().sum(dim=-1)
    log_ratio = (focal / f).log()
    return torch.stack(
        (angles.square().mean(), displacement.mean(), log_ratio.square().mean())
    ).sqrt()


HEAD = "resparse.head+fused@pose"
HYBRID = "hybrid+fused/dense+fused@pose.fast"
METHODS = ("oneshot", "dense", HEAD, HYBRID)


@torch.inference_mode()
def reconstruct(mapper, images, *, method="oneshot", max_steps=None):
    """Reconstruct one RGB sequence, including any dense finish in the cap.

    The default uses the combined by-head method with full attention on
    the first and final iterations. It requires at least three iterations.
    Use a single-GPU LoopMapper in eval mode in an exclusive process.
    """
    if method not in METHODS:
        raise ValueError(f"Choose one of {METHODS}")
    if max_steps is not None and (
        not isinstance(max_steps, int) or max_steps < 1
    ):
        raise ValueError("max_steps must be a positive integer")
    if method == "dense":
        return mapper.loop(images, max_steps=max_steps)
    if method == "oneshot":
        from .stack import reconstruct_oneshot

        return reconstruct_oneshot(
            mapper, images, max_steps=32 if max_steps is None else max_steps
        )
    config = AdaptiveStoppingConfig()
    limit = config.max_steps if max_steps is None else max_steps
    model = mapper.model
    if (
        model.training
        or model.memory_efficient_inference is not None
        or model.sequence_parallel_inference is not None
        or images.ndim != 4
        or images.size(0) < 1
        or images.size(1) != 3
    ):
        raise ValueError("Use plain eval mode with images shaped (N,3,H,W)")
    if method == HYBRID and limit < 2:
        raise ValueError(
            "Hybrid needs at least two passes for its dense finish"
        )
    from .attention import accelerate

    # Reuse the same head index cache across iterations. Hybrid switches
    # operators for its last pass and scopes the overrides per iteration.
    context = (
        accelerate(mapper, images, "head") if method == HEAD else nullcontext()
    )
    with context:
        return _run(mapper, images, limit, config.cutoff, method == HYBRID)


def _run(mapper, images, limit, cutoff, hybrid):
    from .attention import accelerate

    model = mapper.model
    threshold = 2.0 if hybrid else 1.0
    changes = []
    previous = None

    batch = images.to(mapper.device, non_blocking=True).unsqueeze(0)
    replay = model.initialize_latent_state(batch)
    x = None
    signals = []
    stopped = False
    for step in range(1, limit + 1):
        final = hybrid and (stopped or step == limit)
        context = nullcontext()
        if hybrid:
            context = accelerate(mapper, images, "dense" if final else "hybrid")
        with context:
            outputs, start, fx = model.refine_latent_once(batch, replay, x)
        if x is not None:
            # Match the latent residual used for upstream stopping.
            value = latent_stopping_signal(x, fx, start).item()
            if not math.isfinite(value):
                raise ValueError(f"Invalid latent residual on pass {step}")
            signals.append(value)
            if not final:
                stopped = value < cutoff
        if final:
            # Decode the dense correction without another stop decision.
            break
        # Only predictions enter the stop decision.
        pose = model.camera_head(outputs, patch_token_start=start)
        current = camera_state(pose, batch.shape[-2:])
        if previous is not None:
            delta = camera_change(previous, current).tolist()
            if not all(map(math.isfinite, delta)):
                raise ValueError("Nonfinite camera changes")
            changes.append(delta)
            stopped = stopped or all(
                d < t * threshold
                for d, t in zip(delta, (0.15, 0.005, 0.005), strict=True)
            )
        previous = current
        if step == limit or (stopped and not hybrid):
            break
        outputs = None
        x = fx
        del fx
    pose, depth = model.decode_refinement(batch, outputs, start)
    c2w, K, points = decode_cameras_and_points(pose, depth)
    result = Reconstruction(c2w[0], K[0], depth[0].float(), points[0], step)
    return MonitoredLoop(
        {step: result}, step, stopped, step, signals, camera_changes=changes
    )
