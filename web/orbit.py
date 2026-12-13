"""Build the Berlin study cutaway from saved Faster LoopMap output.

Run from the repository root after producing the teaser captures.

    python -m web.orbit runs/teaser/study

Reference camera centers define the common frame. Geometry comes from
Faster LoopMap. Spatial cropping and downsampling are for display only.
"""

import argparse
import base64
import json
from pathlib import Path

import numpy as np


def unit(v):
    return v / np.linalg.norm(v)


def place_cameras(poses, target):
    """One similarity alignment followed by a fixed room orientation."""
    centers = poses[:, :3, 3]
    x = centers - centers.mean(0)
    y = target - target.mean(0)
    u, s, vt = np.linalg.svd(x.T @ y)
    sign = np.array([1, 1, np.linalg.det(u @ vt)])
    scale = (s @ sign) / np.sum(x**2)
    up = -unit(np.array([0.145, 0.987, -0.063]))
    right = unit(np.array([1.0, 0.0, 0.0]) - up * up[0])
    forward = np.cross(up, right)
    frame = np.stack([right, forward, up], axis=1)
    angle = 0.076
    c, s = np.cos(angle), np.sin(angle)
    rotation = (u * sign) @ vt @ frame @ [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    poses[:, :3, 3] = scale * x @ rotation
    poses[:, :3, :3] = rotation.T @ poses[:, :3, :3]
    return poses, scale


def sample(directory):
    with np.load(directory / "faster.npz") as data:
        poses = data["poses"].astype(np.float64)
        k = data["K"]
        depth = data["depth"]
    with np.load(directory / "reference.npz") as data:
        poses, scale = place_cameras(poses, data["c2w"][:, :3, 3])
        rgb = data["rgb"]
    assert depth.shape == rgb.shape[:3] == (96, 288, 512)
    _, h, w = depth.shape
    v, u = np.mgrid[1 : h - 1 : 2, 1 : w - 1 : 2]
    rays = np.stack([u, v, np.ones_like(u)], axis=-1)
    points, colors = [], []
    # Remove the ceiling, near walls and distant rooms.
    lower = np.array([-2.30, -1.17, -1.16])
    upper = np.array([1.06, 2.34, 1.35])
    for i, pose in enumerate(poses):
        z = depth[i, v, u]
        near = np.stack(
            [
                depth[i, v + dy, u + dx]
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))
            ]
        )
        valid = np.max(abs(z - near), axis=0) < 0.055 * z
        xyz = rays @ np.linalg.inv(k[i]).T * (z * scale)[..., None]
        xyz = xyz @ pose[:3, :3].T + pose[:3, 3]
        valid &= ((xyz > lower) & (xyz < upper)).all(-1)
        valid &= xyz[..., 0] + xyz[..., 1] > -2.58
        points.append(xyz[valid])
        colors.append(rgb[i, v[valid], u[valid]])

    xyz = np.concatenate(points)
    rgb = np.concatenate(colors)
    rng = np.random.default_rng(5521)
    # Use one original sample per occupied voxel, dropping isolated returns.
    cell = ((xyz - lower) / 0.011).astype(np.int32)
    packed = cell @ np.array([1, 512, 512**2], dtype=np.int32)
    _, ids, counts = np.unique(packed, return_index=True, return_counts=True)
    ids = ids[counts >= 2]
    ids = rng.choice(ids, size=min(len(ids), 182000), replace=False)
    print(f"{len(ids):,} display points")
    origin = (lower + upper) / 2
    cameras = []
    for i in (4, 8, 11, 16, 24):
        # Each small frustum shows the predicted orientation and field of view.
        corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]])
        rays = corners @ np.linalg.inv(k[i]).T @ poses[i, :3, :3].T
        center = poses[i, :3, 3] - origin
        cameras.append(
            np.vstack([center, center + 0.165 * rays]).round(5).tolist()
        )

    # Pack each XYZ coordinate into 10 bits and its color channel into 6.
    # The reader unpacks three little-endian uint16 values per point.
    coords = np.rint((xyz[ids] - origin) * 240 + 512).astype("<u2")
    assert coords.max() < 1024
    values = (coords << 6) | (rgb[ids] >> 2)
    return {
        "scene": "SMERF Berlin study",
        "views": len(poses),
        "quantization": 240,
        "cameras": cameras,
        "points": base64.b64encode(values.tobytes()).decode("ascii"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("orbit-data.js")
    )
    args = parser.parse_args()
    payload = json.dumps(sample(args.directory), separators=(",", ":"))
    args.output.write_text("window.loopMapStudy=" + payload + ";\n")


if __name__ == "__main__":
    main()
