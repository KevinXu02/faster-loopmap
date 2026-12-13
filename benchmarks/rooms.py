"""Paired, warmed inference on SMERF COLMAP and processed Hypersim inputs."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from loopmap import LoopMapper
from loopmap.inference import load_image_sequence
from scipy.sparse.csgraph import shortest_path

from faster_loopmap import METHODS, reconstruct
from faster_loopmap.ensemble import reconstruct_ensemble

from . import hypersim
from .metrics import score


def sparse_depth(model, frame, K, size):
    observations = frame.get_observation_points2D()
    if not observations:
        return np.full(size, np.nan, dtype=np.float32)
    xyz = np.array([model.point3D(p.point3D_id).xyz for p in observations])
    pose = frame.cam_from_world().matrix()
    camera = xyz @ pose[:, :3].T + pose[:, 3]
    valid = (camera[:, 2] > 0) & np.isfinite(camera).all(axis=1)
    xyz = camera[valid] @ K.T
    z = xyz[:, 2]
    u, v = np.floor(xyz[:, :2] / z[:, None] + 0.5).astype(int).T
    h, w = size
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    depth = np.full(size, np.inf, dtype=np.float32)
    np.minimum.at(depth, (v[inside], u[inside]), z[inside])
    depth[~np.isfinite(depth)] = np.nan
    return depth


def load_smerf(root, room, count):
    import pycolmap

    splits = json.loads(Path(__file__).with_name("rooms.json").read_text())
    selection = splits[f"{room}-{count}"]
    capture = root / selection["capture"]
    model = pycolmap.Reconstruction(capture / "sparse/0")
    frames = [model.image(i) for i in selection["ids"]]
    paths = [capture / "images" / f.name for f in frames]
    seq = load_image_sequence(paths, long_side=512)
    poses, intrinsics, depths = [], [], []
    for frame, tr in zip(frames, seq.transforms, strict=True):
        camera = frame.camera
        if (
            camera.model_name != "PINHOLE"
            or tr.exif_orientation != 1
            or (camera.height, camera.width) != tr.source_hw
        ):
            raise ValueError(f"Unexpected calibration for {frame.name}")
        cam = np.eye(4)
        cam[:3] = frame.cam_from_world().inverse().matrix()
        intr = camera.calibration_matrix().copy()
        intr[:2, 2] -= 0.5
        intr = tr.source_to_inference @ intr
        poses.append(cam)
        intrinsics.append(intr)
        depths.append(sparse_depth(model, frame, intr, tr.inference_hw))
    data = dict(
        images=seq.images,
        paths=paths,
        c2w=np.stack(poses),
        K=np.stack(intrinsics),
        depth=np.stack(depths),
    )
    if "edges" in selection:
        adj = np.zeros((count, count))
        i, j = np.array(selection["edges"]).T
        adj[i, j] = adj[j, i] = 1
        data["graph_distance"] = shortest_path(
            adj, unweighted=True, directed=False
        )
    return data


def infer(mapper, images, method, k):
    if method in METHODS:
        return reconstruct(mapper, images, method=method, max_steps=k)
    if method == "default":
        return mapper.loop(images)
    if method == "fixed":
        return mapper.loop(images, max_steps=k, adaptive_stopping=False)
    return reconstruct_ensemble(
        mapper, images, steps=k, fused=method == "fused"
    )


def benchmark(mapper, scene, room, cap):
    images = scene["images"]
    names = [Path(p).name for p in scene["paths"]]
    digest = hashlib.sha256(json.dumps(names).encode()).hexdigest()
    if cap:
        modes = [(m, cap) for m in METHODS]
    else:
        modes = [
            ("fixed", 8),
            ("camera", 8),
            ("default", 32),
            ("fixed", 5),
            ("camera", 5),
            ("fused", 8),
        ]
        if len(images) == 96:
            modes += [(m, k) for k in (6, 7) for m in ("fixed", "camera")]
    for method, k in modes:
        times, peaks, passes = [], [], []
        for i in range(4):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            loop = infer(mapper, images, method, k)
            torch.cuda.synchronize()
            if i:
                times.append(time.perf_counter() - start)
                peaks.append(torch.cuda.max_memory_allocated() / 2**30)
                passes.append(loop.executed_steps)
            if i < 3:
                del loop
        out = loop.primary
        if method == "fixed":
            last = out.depth.clone()
        metrics = score(
            scene,
            out.camera_to_world.cpu().numpy(),
            out.intrinsics.cpu().numpy(),
            out.depth.cpu().numpy(),
        )
        record = dict(
            room=room,
            views=len(images),
            images_sha256=digest,
            method=method,
            steps=k,
            times=times,
            median=statistics.median(times),
            passes=passes,
            gib=max(peaks),
            metrics=metrics,
        )
        if method == "camera":
            record["max_depth_diff"] = (out.depth - last).abs().max().item()
        yield record
        del loop, out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--room", required=True)
    parser.add_argument("--views", type=int, required=True)
    parser.add_argument("--cap", type=int, help="Run the sparse sweep instead")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    mapper = LoopMapper.from_checkpoint(args.checkpoint)
    loader = hypersim.load_scene if args.room in hypersim.TEST else load_smerf
    scene = loader(args.root, args.room, args.views)
    with args.output.open("x") as stream:
        for row in benchmark(mapper, scene, args.room, args.cap):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
