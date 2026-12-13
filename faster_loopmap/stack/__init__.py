"""Single-device adaptive LoopMap with dense bookends and sparse refinement."""

import math

import torch
from loopmap.inference import Reconstruction, decode_cameras_and_points
from loopmap.models.adaptive_stopping import (
    AdaptiveStoppingConfig,
    latent_stopping_signal,
)
from loopmap.utils.camera import pixel_rays

from ..attention import accelerate
from ..ensemble import EnsembleResult, average_cameras, may_exit
from ..ensemble.window import suffix_length
from .native import native


def _residual(previous, current, start):
    value = latent_stopping_signal(previous, current, start).item()
    if not math.isfinite(value):
        raise ValueError("Nonfinite latent residual")
    return value


def _decode(cameras, depth, step):
    size = tuple(depth.shape[-2:])
    encoded = torch.cat(cameras, dim=0)
    length = suffix_length(encoded, size, "stable")
    if length == 1:
        c2w, intrinsics, points = decode_cameras_and_points(cameras[-1], depth)
        return Reconstruction(
            c2w[0], intrinsics[0], depth[0].float(), points[0], step
        ), length

    depth = depth[0].float()
    minimum, maximum = torch.aminmax(depth)
    if not bool(torch.isfinite(maximum) & (minimum > 0)):
        raise ValueError("Invalid final depth")
    c2w, intrinsics = average_cameras(encoded[-length:], size)
    rays = pixel_rays(intrinsics, *size) * depth.unsqueeze(-1)
    points = torch.einsum("vij,vhwj->vhwi", c2w[:, :3, :3], rays)
    points += c2w[:, None, None, :3, 3]
    return Reconstruction(c2w, intrinsics, depth, points, step), length


@torch.inference_mode()
def reconstruct_stack(mapper, images, *, max_steps=32, fused=True):
    """Optionally fuse kernels and sample patch keys on interior passes.

    Establish correspondences at full resolution on pass one. The original
    latent threshold or the camera gate on iterations 5–31 can end the sparse
    phase. Always spend one pass *inside* the budget on full attention,
    decode depth there and keep only the stable suffix of camera predictions.

    The exit reason describes the decision on the penultimate pass. The last
    residual is diagnostic only. Requires exclusive use of one eval mapper.
    """
    context = accelerate if fused else native
    model = mapper.model
    if not isinstance(max_steps, int) or max_steps < 3:
        raise ValueError("The combined path requires at least three passes")
    if (
        model.training
        or model.memory_efficient_inference is not None
        or model.sequence_parallel_inference is not None
        or images.ndim != 4
        or images.shape[0] < 1
        or images.shape[1] != 3
    ):
        raise ValueError("Use single-device eval with images shaped (N,3,H,W)")

    batch = images.to(mapper.device, non_blocking=True).unsqueeze(0)
    cutoff = AdaptiveStoppingConfig().cutoff
    reason = "cap"
    cameras = []
    signals = []

    with torch.autocast(device_type=batch.device.type, enabled=False):
        with context(mapper, images, "dense"):
            replay = model.initialize_latent_state(batch)
            outputs, _, state = model.refine_latent_once(batch, replay, None)
            del outputs

        # One sparse context keeps per-head sample indices cached throughout.
        with context(mapper, images, "head"):
            for step in range(2, max_steps):
                outputs, start, updated = model.refine_latent_once(
                    batch, replay, state
                )
                signals.append(_residual(state, updated, start))
                state = updated
                del updated
                if step >= 3:
                    cameras.append(
                        model.camera_head(outputs, patch_token_start=start)
                    )
                del outputs
                if signals[-1] < cutoff:
                    reason = "latent"
                    break
                if may_exit(cameras, batch.shape[-2:], signals):
                    reason = "camera"
                    break

        step += 1
        with context(mapper, images, "dense"):
            outputs, start, updated = model.refine_latent_once(
                batch, replay, state
            )
            signals.append(_residual(state, updated, start))
            del updated, state
            last, depth = model.decode_refinement(batch, outputs, start)
            cameras.append(last)
            del outputs
        result, length = _decode(cameras, depth, step)
    return EnsembleResult(
        {step: result},
        step,
        reason != "cap",
        step,
        signals,
        exit_reason=reason,
        averaged_cameras=length,
    )


def reconstruct_oneshot(mapper, images, *, max_steps=32, fused=True):
    """Run the stack without preparing cuDNN attention plans per head layout.

    On H200 the BF16 attention operations use FlashAttention. Keep efficient
    and math fallbacks for other operations such as the FP32 camera head.
    Use an exclusive inference process, as the scoped backend flags can be
    shared by other threads. Different kernels can change the stopping time.
    """
    from torch.nn.attention import SDPBackend, sdpa_kernel

    backends = [
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.MATH,
    ]
    with sdpa_kernel(backends):
        return reconstruct_stack(
            mapper, images, max_steps=max_steps, fused=fused
        )
