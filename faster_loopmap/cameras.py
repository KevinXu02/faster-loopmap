"""Stable camera averaging in the coordinate system of the final depth."""

import math
from itertools import pairwise

import torch
from loopmap.inference import Reconstruction, decode_cameras_and_points
from loopmap.utils.camera import closed_form_inverse_se3, encoding_to_camera, pixel_rays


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


def suffix_length(encoded, size_hw):
    if len(encoded) <= 1:
        return len(encoded)
    states = [camera_state(x.unsqueeze(0), size_hw) for x in encoded]
    changes = torch.stack(
        [camera_change(prev, curr) for prev, curr in pairwise(states)]
    )
    stable = (changes < changes.new_tensor([0.15, 0.005, 0.005])).all(dim=1)
    return 1 + int(stable.flip(0).int().cumprod(0).sum().item())


CAMERA_FIRST, CAMERA_LAST = 5, 31


def may_exit(cameras, size_hw, signals):
    """Use only the last three poses and the two available latent changes."""
    # Residuals start at iteration 2. Three poses are available from 5.
    iteration = len(signals) + 1
    if not CAMERA_FIRST <= iteration <= CAMERA_LAST or len(cameras) < 3:
        return False
    if not 0 <= signals[-1] <= min(0.8, 1.1 * signals[-2]):
        return False
    return suffix_length(torch.cat(cameras[-3:]), size_hw) == 3


def average_cameras(encoded, size_hw):
    """Align K x N predictions by view 0 axes and the RMS center radius.

    Return camera-to-world transforms and intrinsics in the final iteration's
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
    mean = torch.where((radius > 1e-8).all(), unit.mean(0) * radius[-1], centers[-1])
    u, _, vh = torch.linalg.svd(rotations.mean(0))
    u[:, :, 2] *= torch.linalg.det(u @ vh).sign()[:, None]
    r = u @ vh
    result = torch.eye(4, device=r.device, dtype=r.dtype).repeat(views, 1, 1)
    result[:, :3, :3] = r[0].T @ r
    result[:, :3, 3] = (mean - mean[0]) @ r[0]
    return result.float(), intrinsics.double().mean(0).float()


def decode(cameras, depth, step):
    size = tuple(depth.shape[-2:])
    encoded = torch.cat(cameras, dim=0)
    length = suffix_length(encoded, size)
    if length == 1:
        c2w, intrinsics, points = decode_cameras_and_points(cameras[-1], depth)
        return Reconstruction(c2w[0], intrinsics[0], depth[0].float(), points[0], step)

    depth = depth[0].float()
    minimum, maximum = torch.aminmax(depth)
    if not bool(torch.isfinite(maximum) & (minimum > 0)):
        raise ValueError("Invalid final depth")
    c2w, intrinsics = average_cameras(encoded[-length:], size)
    rays = pixel_rays(intrinsics, *size) * depth.unsqueeze(-1)
    points = torch.einsum("vij,vhwj->vhwi", c2w[:, :3, :3], rays)
    points += c2w[:, None, None, :3, 3]
    return Reconstruction(c2w, intrinsics, depth, points, step)
