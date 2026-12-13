"""KITTI odometry 00, rectified left color images and sparse LiDAR z-depth.

The root contains poses/00.txt and sequences/00/{calib.txt,image_2,velodyne}.
Frame IDs are absolute zero-based odometry indices. All geometry is expressed
in the first selected color camera's coordinate system, with units in meters.
"""

from operator import index
from pathlib import Path

import numpy as np
from loopmap.inference import load_image_sequence


def sample_ids(root, count=128):
    """Select evenly spaced available frames including both endpoints."""
    paths = Path(root) / "sequences/00/image_2"
    ids = sorted(int(p.stem) for p in paths.glob("??????.png"))
    if not 2 <= count <= len(ids):
        raise ValueError(f"Expected 2 to {len(ids)} views, received {count}")
    positions = np.rint(np.linspace(0, len(ids) - 1, count)).astype(int)
    return [ids[i] for i in positions]


def _calibration(path):
    values = {}
    for line in path.read_text().splitlines():
        key, _, nums = line.partition(":")
        if key in {"P2", "Tr"}:
            values[key] = np.asarray(nums.split(), dtype=float).reshape(3, 4)
    projection = values["P2"]
    intrinsics = projection[:, :3]
    # P2 = K2 [I | t20]. The odometry poses and Tr refer to rectified
    # camera 0. Keep the full color-camera offset, including its z term.
    color_from_gray = np.eye(4)
    color_from_gray[:3, 3] = np.linalg.solve(intrinsics, projection[:, 3])
    color_from_velo = None
    if "Tr" in values:
        color_from_velo = color_from_gray[:3] @ np.vstack(
            (values["Tr"], [0, 0, 0, 1])
        )
    return intrinsics, color_from_gray, color_from_velo


def _sparse_depth(path, projection, size_hw):
    """Project one scan directly to the resized grid and keep nearest z."""
    xyz = np.fromfile(path, dtype="<f4").reshape(-1, 4)[:, :3]
    xyz = xyz[(xyz[:, 0] >= 0) & np.isfinite(xyz).all(axis=1)]
    uvz = xyz @ projection[:, :3].T + projection[:, 3]
    uvz = uvz[uvz[:, 2] > 0]
    z = uvz[:, 2]
    uv = uvz[:, :2] / z[:, None]
    h, w = size_hw
    valid = ((uv >= -0.5) & (uv < [w - 0.5, h - 0.5])).all(axis=1)
    if not valid.any():
        raise ValueError(f"No visible Velodyne returns for {path}")
    u, v = np.floor(uv[valid] + 0.5).astype(int).T
    depth = np.full((h, w), np.inf, dtype=np.float32)
    np.minimum.at(depth, (v, u), z[valid])
    depth[~np.isfinite(depth)] = np.nan
    return depth


def load_scene(root, ids, long_side=512):
    """Read a matched KITTI 00 sample in the same format as load_smerf.

    A camera-only dataset returns depth=None. When Velodyne files are
    present, every selected frame must have a corresponding scan.
    """
    root = Path(root)
    folder = root / "sequences/00"
    ids = [index(i) for i in ids]
    poses = np.loadtxt(root / "poses/00.txt", ndmin=2)
    if (
        not ids
        or len(ids) != len(set(ids))
        or min(ids) < 0
        or max(ids) >= len(poses)
    ):
        raise ValueError("Expected unique frame IDs covered by the GT poses")
    k, color_from_gray, color_from_velo = _calibration(folder / "calib.txt")
    gray = np.tile(np.eye(4), (len(ids), 1, 1))
    gray[:, :3] = poses[ids].reshape(-1, 3, 4)
    color = gray @ np.linalg.inv(color_from_gray)
    c2w = np.linalg.inv(color[0]) @ color

    paths = [folder / "image_2" / f"{i:06d}.png" for i in ids]
    scans = [folder / "velodyne" / f"{i:06d}.bin" for i in ids]
    present = [scan.is_file() for scan in scans]
    if any(present) and not all(present):
        raise FileNotFoundError(scans[present.index(False)])
    if all(present) and color_from_velo is None:
        raise ValueError("LiDAR scans require Tr in calib.txt")
    sequence = load_image_sequence(paths, long_side=long_side)
    transforms = sequence.transforms
    if any(
        tr.exif_orientation != 1 or tr.source_hw != transforms[0].source_hw
        for tr in transforms
    ):
        raise ValueError("KITTI expects a fixed rectified camera grid")
    intrinsics = np.stack([tr.source_to_inference @ k for tr in transforms])
    depth = None
    if all(present):
        size_hw = transforms[0].inference_hw
        depth = np.empty((len(ids), *size_hw), dtype=np.float32)
        for i, path in enumerate(scans):
            depth[i] = _sparse_depth(
                path, intrinsics[i] @ color_from_velo, size_hw
            )
    return dict(
        images=sequence.images, paths=paths, c2w=c2w, K=intrinsics, depth=depth
    )
