"""Average camera predictions and decode depth only on the last pass."""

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
from loopmap.utils.camera import (
    closed_form_inverse_se3,
    encoding_to_camera,
    pixel_rays,
)

from .window import WINDOWS, suffix_length


@dataclass
class EnsembleResult(LoopResult):
    exit_reason: str = "cap"
    averaged_cameras: int = 1


OUTPUTS = (*WINDOWS, "last")
CAMERA_FIRST, CAMERA_LAST = 5, 31


def may_exit(cameras, size_hw, signals):
    """Use only the last three poses and the two available latent changes."""
    # Residuals start at iteration 2. Three poses are available from 5.
    iteration = len(signals) + 1
    if not CAMERA_FIRST <= iteration <= CAMERA_LAST or len(cameras) < 3:
        return False
    if not 0 <= signals[-1] <= min(0.8, 1.1 * signals[-2]):
        return False
    return suffix_length(torch.cat(cameras[-3:]), size_hw, "stable") == 3


def average_cameras(encoded, size_hw):
    """Align K x N predictions by view 0 axes and the RMS center radius.

    Return camera-to-world transforms and intrinsics in the final pass's
    length unit. The depth tensor can therefore be used without rescaling.
    """
    if encoded.ndim != 3 or min(encoded.shape[:2]) < 1:
        raise ValueError("Expected one or more sets of camera predictions")
    poses, intrinsics = encoding_to_camera(encoded.float(), size_hw)
    steps, views = encoded.shape[:2]
    c2w = closed_form_inverse_se3(poses.flatten(0, 1)).view(steps, views, 4, 4)
    # This follows the first-camera convention of the upstream point decoder.
    c2w = (torch.linalg.inv(c2w[:, :1]) @ c2w).double()
    axes = c2w[:, :1, :3, :3].mT
    rotations = axes @ c2w[:, :, :3, :3]
    centers = c2w[:, :, :3, 3]
    centers = (centers - centers.mean(1, keepdim=True)) @ axes[:, 0].mT
    radius = centers.square().sum(-1).mean(-1).sqrt()
    # Pure rotations and single views have no reliable scale. If any
    # radius vanishes, use the final translations instead of expanding noise.
    unit = centers / radius.clamp_min(1e-8)[:, None, None]
    mean = torch.where(
        (radius > 1e-8).all(), unit.mean(0) * radius[-1], centers[-1]
    )
    u, _, vh = torch.linalg.svd(rotations.mean(0))
    u[:, :, 2] *= torch.linalg.det(u @ vh).sign()[:, None]
    r = u @ vh
    result = torch.eye(4, device=r.device, dtype=r.dtype).repeat(views, 1, 1)
    result[:, :3, :3] = r[0].T @ r
    result[:, :3, 3] = (mean - mean[0]) @ r[0]
    return result.float(), intrinsics.double().mean(0).float()


@torch.inference_mode()
def reconstruct_ensemble(
    mapper,
    images,
    *,
    steps=8,
    fused=False,
    window="all",
    adaptive=False,
    early_exit=False,
):
    """Average camera predictions from pass 3 through the final pass.

    With adaptive=True the latent rule can stop before the requested cap.
    If the rule fires before pass 3 only the final camera is used.

    With early_exit=True, two stable camera transitions and a bounded
    latent residual allow an extra exit on iterations 5 through 31. If the
    check fails the original rule stays active until the cap.

    With window="last", keep the original final prediction. Only compute
    intermediate camera predictions for possible early exits.

    With fused=True only dense Triton optimizations are enabled. Neither
    attention sampling nor latent averaging is applied.
    """
    if early_exit and not adaptive:
        raise ValueError("Early exit requires adaptive stopping")
    if window not in OUTPUTS:
        raise ValueError(f"Choose one of {OUTPUTS}")
    if not isinstance(steps, int) or steps < 3:
        raise ValueError("Camera averaging starts at pass 3")
    model = mapper.model
    if (
        model.training
        or model.memory_efficient_inference is not None
        or model.sequence_parallel_inference is not None
        or images.ndim != 4
        or images.shape[0] < 1
        or images.shape[1] != 3
    ):
        raise ValueError("Use single-device eval with images shaped (N,3,H,W)")
    context = nullcontext()
    if fused:
        from ..attention import accelerate

        context = accelerate(mapper, images, "dense")
    batch = images.to(mapper.device, non_blocking=True).unsqueeze(0)
    latent = None
    cameras = []
    stopped = False
    signals = []
    reason = "cap"
    cutoff = AdaptiveStoppingConfig().cutoff
    with context, torch.autocast(device_type=batch.device.type, enabled=False):
        replay = model.initialize_latent_state(batch)
        for k in range(1, steps + 1):
            outputs, start, next_state = model.refine_latent_once(
                batch, replay, latent
            )
            if adaptive and latent is not None:
                value = latent_stopping_signal(latent, next_state, start).item()
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite latent residual on pass {k}")
                signals.append(value)
                stopped = value < cutoff
                if stopped:
                    reason = "latent"
            latent = next_state
            if stopped or k == steps:
                last, depth = model.decode_refinement(batch, outputs, start)
                cameras.append(last)
                del outputs
                break
            if k >= 3 and (
                window != "last" or (early_exit and k <= CAMERA_LAST)
            ):
                cameras.append(
                    model.camera_head(outputs, patch_token_start=start)
                )
                if early_exit and may_exit(cameras, batch.shape[-2:], signals):
                    # This pass's camera has already been decoded. Only run
                    # the upstream depth head on this terminating pass.
                    depth = model.dense_head(
                        outputs, images=batch, patch_token_start=start
                    ).squeeze(-1)
                    stopped = True
                    reason = "camera"
                    del outputs
                    break
            del outputs
        if window == "last":
            poses, intrinsics, world = decode_cameras_and_points(
                cameras[-1], depth
            )
            c2w, K, points = poses[0], intrinsics[0], world[0]
            depth = depth[0].float()
            length = 1
        else:
            depth = depth[0].float()
            if not (torch.isfinite(depth) & (depth > 0)).all():
                raise ValueError("Invalid final depth")
            size = tuple(depth.shape[-2:])
            encoded = torch.cat(cameras, dim=0)
            length = suffix_length(encoded, size, window)
            c2w, K = average_cameras(encoded[-length:], size)
            camera_points = pixel_rays(K, *size) * depth.unsqueeze(-1)
            points = torch.einsum(
                "vij,vhwj->vhwi", c2w[:, :3, :3], camera_points
            )
            points += c2w[:, None, None, :3, 3]
    result = Reconstruction(c2w, K, depth, points, k)
    return EnsembleResult(
        {k: result},
        k,
        stopped,
        k,
        signals,
        exit_reason=reason,
        averaged_cameras=length,
    )
