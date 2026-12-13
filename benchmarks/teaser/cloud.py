"""Novel views of the two predicted point clouds in one reference frame."""

import math

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from loopmap.utils.camera import pixel_rays


def align(poses, reference):
    """Apply one Umeyama transform per sequence to all its cameras."""
    cams = poses.astype(np.float64)
    centers = cams[:, :3, 3]
    target = reference[:, :3, 3]
    x = centers - centers.mean(0)
    y = target - target.mean(0)
    u, s, vt = np.linalg.svd(x.T @ y)
    sign = np.array([1, 1, np.linalg.det(u @ vt)])
    scale = (s @ sign) / np.sum(x**2)
    rt = (u * sign) @ vt
    cams[:, :3, 3] = scale * x @ rt + target.mean(0)
    cams[:, :3, :3] = rt.T @ cams[:, :3, :3]
    return cams, scale


@triton.jit
def _splat(
    cloud,
    rgb,
    cam,
    depth,
    result,
    n,
    focal,
    near,
    W: tl.constexpr,
    H: tl.constexpr,
    PASS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # First estimate front depth. Then blend only the front surface,
    # with a bilinear splat and a preference for nearby source views.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    x = tl.load(cloud + 4 * i, ok, 0.0) - tl.load(cam + 9)
    y = tl.load(cloud + 4 * i + 1, ok, 0.0) - tl.load(cam + 10)
    z = tl.load(cloud + 4 * i + 2, ok, 0.0) - tl.load(cam + 11)
    u = x * tl.load(cam) + y * tl.load(cam + 1) + z * tl.load(cam + 2)
    v = x * tl.load(cam + 3) + y * tl.load(cam + 4) + z * tl.load(cam + 5)
    d = x * tl.load(cam + 6) + y * tl.load(cam + 7) + z * tl.load(cam + 8)
    px = u * (focal / d) + (W - 1) * 0.5
    py = v * (focal / d) + (H - 1) * 0.5
    ok = ok & (d > near) & (px >= 0) & (px < W - 1) & (py >= 0) & (py < H - 1)
    ix = tl.floor(px).to(tl.int32)
    iy = tl.floor(py).to(tl.int32)
    fx = px - ix
    fy = py - iy
    if PASS == 2:
        r = tl.load(rgb + 3 * i, ok, 0).to(tl.float32)
        g = tl.load(rgb + 3 * i + 1, ok, 0).to(tl.float32)
        b = tl.load(rgb + 3 * i + 2, ok, 0).to(tl.float32)
        quality = tl.load(cloud + 4 * i + 3, ok, 0.0)
    for j in tl.static_range(4):
        dx = j % 2
        dy = j // 2
        index = (iy + dy) * W + (ix + dx)
        coeff = (fx if dx else 1.0 - fx) * (fy if dy else 1.0 - fy)
        valid = ok & (coeff > 0.005)
        if PASS == 1:
            tl.atomic_min(depth + index, d, valid, sem="relaxed")
        else:
            front = tl.load(depth + index, valid, 1.0)
            valid = valid & (d < 1.035 * front)
            w = coeff * quality * tl.exp(-32.0 * tl.abs(d / front - 1.0))
            tl.atomic_add(result + index, r * w, valid, sem="relaxed")
            tl.atomic_add(result + index + W * H, g * w, valid, sem="relaxed")
            tl.atomic_add(
                result + index + 2 * W * H, b * w, valid, sem="relaxed"
            )
            tl.atomic_add(result + index + 3 * W * H, w, valid, sem="relaxed")
            tl.atomic_add(
                result + index + 4 * W * H, d * w, valid, sem="relaxed"
            )


def tensor(data):
    return torch.as_tensor(data, device="cuda", dtype=torch.float32)


class Cloud:
    def __init__(self, path, reference, center, radius):
        with np.load(path) as data:
            cams, scale = align(data["poses"], reference["c2w"])
            poses = tensor(cams)
            k = tensor(data["K"])
            depth = tensor(data["depth"]) * float(scale)
        h, w = depth.shape[-2:]
        xyz = pixel_rays(k, h, w) * depth.unsqueeze(-1)
        xyz = torch.einsum("vij,vhwj->vhwi", poses[:, :3, :3], xyz)
        xyz += poses[:, None, None, :3, 3]
        near = F.max_pool2d(-depth, 3, stride=1, padding=1)
        far = F.max_pool2d(depth, 3, stride=1, padding=1)
        # Do not connect disjoint surfaces at foreground boundaries.
        valid = ((far + near) < 0.10 * depth) & (depth > 0)
        dist = np.linalg.norm(reference["c2w"][:, :3, 3] - center, axis=-1)
        weight = tensor(1 / (1 + (dist / (0.35 * radius)) ** 2))
        quality = weight[:, None, None, None].expand(*depth.shape, 1)
        self.points = torch.cat([xyz, quality], -1)[valid].contiguous()
        self.rgb = torch.from_numpy(reference["rgb"]).cuda()[valid].contiguous()
        self.near = radius * 0.035

    def render(self, rotation, center, fov, width, height):
        extrinsics = tensor(np.r_[rotation.T.ravel(), center])
        focal = float(0.5 * width / math.tan(math.radians(fov / 2)))
        shape = (height, width)
        z = torch.full(shape, torch.inf, device="cuda")
        out = torch.zeros((5, *shape), device="cuda")
        n = len(self.points)
        for p in (1, 2):
            _splat[(triton.cdiv(n, 256),)](
                self.points,
                self.rgb,
                extrinsics,
                z,
                out,
                n,
                focal,
                self.near,
                W=width,
                H=height,
                PASS=p,
                BLOCK=256,
            )
        # Spatially filter the bilinear splats for subpixel edge coverage.
        raw = out / out[3:4].clamp_min(1e-8)
        local = F.avg_pool2d(out, 3, stride=1, padding=1)
        local = local / local[3:4].clamp_min(1e-8)
        filtered = torch.lerp(local, raw, 0.8 * raw[3:4])
        return filtered[:3], filtered[4]
