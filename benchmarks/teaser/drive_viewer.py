"""Replay KITTI geometry for the 3D viewer on the original drive.py clock."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from loopmap import LoopMapper
from loopmap.inference import decode_cameras_and_points
from torch.nn.functional import max_pool2d

from faster_loopmap.stack import reconstruct_oneshot

from .trace import arrays, checksum

VIEWS, HEIGHT, WIDTH = 1024, 160, 512


def pixel_indices():
    """One jittered pixel per 20 × 16 tile in every image, in VHW order."""
    rng = np.random.default_rng(424)
    v, y, x = np.indices((VIEWS, HEIGHT // 20, WIDTH // 16))
    y = y * 20 + rng.integers(20, size=y.shape)
    x = x * 16 + rng.integers(16, size=x.shape)
    return ((v * HEIGHT + y) * WIDTH + x).ravel()


def recorded(trace):
    clock = json.loads((trace / "timed.json").read_text())
    replay = json.loads((trace / "replay.json").read_text())
    for key in (
        "cap",
        "passes",
        "gpu",
        "rgb_sha256",
        "sha256",
        "averaged",
        "signals",
    ):
        if replay[key] != clock[key]:
            raise ValueError(f"Original drive recordings disagree on {key}")
    seconds = clock["seconds"]
    if (
        len(seconds) != clock["passes"]
        or not np.isfinite(seconds).all()
        or not (np.diff([0.0, *seconds]) > 0).all()
    ):
        raise ValueError("Invalid original iteration times")
    return clock


def sample(depth, indices):
    """Retain the original samples and cloud.py's depth-edge mask."""
    depth = depth.float()
    center = depth.flatten().index_select(0, indices)
    high = max_pool2d(depth, 3, 1, 1).flatten().index_select(0, indices)
    low = -max_pool2d(-depth, 3, 1, 1).flatten().index_select(0, indices)
    valid = (high - low < 0.1 * center) & (center > 0)
    return center.cpu().numpy(), valid.cpu().numpy()


def save(trace, dest, step, indices, cameras, intrinsics, depth):
    filename = f"{step:02d}.npz"
    poses = cameras.cpu().numpy()
    with np.load(trace / filename) as original:
        if not np.array_equal(poses, original["c2w"]):
            raise ValueError(f"Camera replay mismatch at iteration {step}")
    k = intrinsics.cpu().numpy()
    if (
        k.shape != (VIEWS, 3, 3)
        or not np.isfinite(k).all()
        or not (k[:, (0, 1), (0, 1)] > 0).all()
        or depth.shape != (VIEWS, HEIGHT, WIDTH)
    ):
        raise ValueError(f"Invalid camera or depth shape at iteration {step}")
    values, valid = sample(depth, indices)
    if not (np.isfinite(values) & (values > 0)).all():
        raise ValueError(f"Invalid depth at iteration {step}")
    path = dest / filename
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, c2w=poses, K=k, depth=values, valid=valid)
    path.with_suffix(".tmp").replace(path)
    print("verified", filename, "valid", int(valid.sum()), flush=True)


@torch.inference_mode()
def run(args):
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    trace = args.trace / args.method
    dest = args.output / args.method
    meta = dest / "trace.json"
    if trace.resolve() == dest.resolve() or meta.exists():
        raise FileExistsError(dest)
    clock = recorded(trace)
    if args.cap != clock["cap"] or torch.cuda.get_device_name() != clock["gpu"]:
        raise ValueError("Use the same iteration cap and GPU as the film")
    images = np.load(args.trace / "images.npy")
    if (
        images.shape != (VIEWS, 3, HEIGHT, WIDTH)
        or checksum([images]) != clock["rgb_sha256"]
    ):
        raise ValueError("Input mismatch with recorded KITTI 00")
    x = torch.from_numpy(images)
    mapper = LoopMapper.from_checkpoint(args.checkpoint)
    pixels = pixel_indices()
    indices = torch.from_numpy(pixels).to(mapper.device)
    dest.mkdir(parents=True, exist_ok=True)
    np.save(dest / "indices.npy", pixels)
    refine = mapper.model.refine_latent_once
    step = 0

    def capture(batch, *a, **kw):
        nonlocal step
        outputs, start, state = refine(batch, *a, **kw)
        step += 1
        pose, depth = mapper.model.decode_refinement(batch, outputs, start)
        cameras, k, _ = decode_cameras_and_points(pose, depth)
        if step < clock["passes"]:
            save(trace, dest, step, indices, cameras[0], k[0], depth[0])
        return outputs, start, state

    with patch.object(mapper.model, "refine_latent_once", capture):
        if args.method == "faster":
            result = reconstruct_oneshot(mapper, x, max_steps=args.cap)
        else:
            result = mapper.loop(x, max_steps=args.cap)
    final = result.primary
    if (
        step != result.executed_steps
        or step != clock["passes"]
        or list(result.signals) != clock["signals"]
        or getattr(result, "averaged_cameras", 1) != clock["averaged"]
        or checksum(arrays(final)) != clock["sha256"]
    ):
        raise ValueError("Final reconstruction differs from recorded output")
    # As in drive.py, use the actual returned camera and depth for the last
    # iteration, including any alignment or averaging applied after the loop.
    save(
        trace,
        dest,
        step,
        indices,
        final.camera_to_world,
        final.intrinsics,
        final.depth,
    )
    info = dict(
        **clock,
        method=args.method,
        timing_source="drive.py timed.json",
        matched_camera_arrays=step,
        indices_sha256=checksum([pixels]),
        samples=len(pixels),
    )
    meta.with_suffix(".tmp").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    meta.with_suffix(".tmp").replace(meta)
    print(args.method, "verified", info["sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cap", type=int, default=32)
    parser.add_argument(
        "--method", choices=("loopmap", "faster"), required=True
    )
    run(parser.parse_args())
