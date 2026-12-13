"""Prepare the 256 Oxford Spires Christ Church 02 images in LoopMap order.

Keep the camera JPEGs intact. Apply VidMap's undistorted-mono preprocessing
to separate copies before using LoopMap's normal image loader.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import yaml
from loopmap.inference import load_image_sequence
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .trace import checksum

REV = "4fc4788a7f99037535ffaac411a3e96eca3a95c9"
ASSET = "qualitative/assets/reconstruction/lc-spires-christchurch-256.js"
OXFORD_REV = "03f4382308333aa70c3253f12acd3fbf0c7c4a15"
VIDMAP_REV = "f8e97c19be3cfcbc9887f648d0fbfaf7df1144b6"
SEQUENCE = "2024-03-18-christ-church-02"


def viewer_poses(repo, path):
    data = (
        path.read_bytes()
        if path
        else subprocess.check_output(
            ["git", "-C", repo, "show", f"{REV}:{ASSET}"]
        )
    )
    scene = json.loads(data.split(b"] = ", 1)[1].strip().rstrip(b";"))
    layer = scene["layers"][0]
    if layer["label"] != "Ground-truth cameras":
        raise ValueError("Expected the public Spires camera reference")
    return (
        np.asarray(layer["c2w"]).reshape(256, 4, 4),
        hashlib.sha256(data).hexdigest(),
    )


def match(root, target):
    """Match the full camera pose, then use the exact GT nanosecond string."""
    rows = (root / "gt-tum.txt").read_text().splitlines()
    gt = np.loadtxt(rows)
    world_from_base = np.tile(np.eye(4), (len(gt), 1, 1))
    world_from_base[:, :3, :3] = Rotation.from_quat(gt[:, 4:]).as_matrix()
    world_from_base[:, :3, 3] = gt[:, 1:4]
    # Oxford reports base_link poses. The camera rig is calibrated to LiDAR.
    base_from_lidar = np.diag([-1.0, -1.0, 1.0, 1.0])
    base_from_lidar[2, 3] = 0.124
    rig = yaml.safe_load((root / "cam-lidar.yaml").read_text())
    lidar_from_cam = np.linalg.inv(rig["cam0"]["T_cam_lidar"])
    poses = world_from_base @ (base_from_lidar @ lidar_from_cam)
    tree = cKDTree(poses[:, :3].reshape(len(poses), 12))
    _, idx = tree.query(target[:, :3].reshape(256, 12), k=2)
    best, second = poses[idx[:, 0]], poses[idx[:, 1]]
    if (
        not np.all(np.diff(idx[:, 0]) > 0)
        or not np.array_equal(np.round(best, 6), target)
        or np.any((np.round(second, 6) == target).all(axis=(1, 2)))
    ):
        raise ValueError("Expected 256 unique matches at viewer precision")
    return best, [rows[i].split()[0] for i in idx[:, 0]]


def rectify(root, output, frames):
    """Use cam0 fisheye calibration and a centered pinhole principal point."""
    calibration = yaml.safe_load((root / "cam0.yaml").read_text())
    k = np.array(calibration["camera_matrix"]["data"]).reshape(3, 3)
    distortion = np.array(calibration["distortion_coefficients"]["data"])
    size = calibration["image_width"], calibration["image_height"]
    new_k = k.copy()
    new_k[:2, 2] = np.asarray(size) / 2
    maps = cv2.fisheye.initUndistortRectifyMap(
        k, distortion, np.eye(3), new_k, size, cv2.CV_16SC2
    )
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, frame in enumerate(frames):
        data = (root / frame["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != frame["sha256"]:
            raise ValueError(f"Changed original image {i}")
        pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if pixels is None or pixels.shape[:2] != size[::-1]:
            raise ValueError(f"Unexpected image dimensions at {i}")
        corrected = cv2.remap(pixels, *maps, interpolation=cv2.INTER_LINEAR)
        path = output / f"{i:04d}.jpg"
        if not cv2.imwrite(str(path), corrected):
            raise OSError(path)
        paths.append(path)
    return paths, new_k


def prepare(args):
    root = args.data
    dest = args.output
    if (dest / "input.json").exists():
        raise FileExistsError(dest / "input.json")
    target, digest = viewer_poses(args.repo, args.viewer)
    poses, times = match(root, target)
    frames = json.loads((root / "frames.json").read_text())
    if not np.array_equal(poses, np.load(root / "c2w.npy")):
        raise ValueError("Shared poses differ from the source calibration")
    for i, (row, stamp) in enumerate(zip(frames, times, strict=True)):
        if (
            row["index"] != i
            or row["timestamp"] != stamp
            or row["source"] != f"cam0/{stamp}.jpg"
        ):
            raise ValueError(f"Unmatched image at {i}")
    cv2.setNumThreads(2)
    paths, k = rectify(root, dest / "rectified", frames)
    seq = load_image_sequence(paths)
    if seq.images.shape != (256, 3, 384, 512):
        raise ValueError("Unexpected Spires inference grid")
    rgb = seq.images.numpy().transpose(0, 2, 3, 1)
    rgb = np.ascontiguousarray((rgb * 255).round(), dtype=np.uint8)
    ids = np.array([int(t.replace(".", "")) for t in times], dtype=np.int64)
    np.savez(
        dest / "reference.npz",
        c2w=poses,
        ids=ids,
        K=np.stack([tr.source_to_inference @ k for tr in seq.transforms]),
        rgb=rgb,
    )
    meta = dict(
        scene="spires",
        sequence=SEQUENCE,
        views=len(poses),
        resolution_hw=list(rgb.shape[1:3]),
        viewer_sha256=digest,
        input_sha256=checksum([seq.images.numpy()]),
        oxford_revision=OXFORD_REV,
        vidmap_revision=VIDMAP_REV,
        preprocessing="VidMap undistorted-mono, then LoopMap long_side=512",
        timestamps=times,
        images=[row["source"] for row in frames],
        original_sha256=[row["sha256"] for row in frames],
        max_center_error=float(
            np.linalg.norm(poses[:, :3, 3] - target[:, :3, 3], axis=1).max()
        ),
        max_rotation_error=float(
            abs(poses[:, :3, :3] - target[:, :3, :3]).max()
        ),
    )
    (dest / "input.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta["views"], meta["input_sha256"], meta["max_center_error"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("../loopmap"))
    parser.add_argument("--viewer", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args())
