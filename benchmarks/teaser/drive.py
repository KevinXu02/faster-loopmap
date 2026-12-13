"""Time KITTI 00 first calls and independently replay every decoded pass."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from loopmap import LoopMapper
from loopmap.inference import decode_cameras_and_points

from faster_loopmap.stack import reconstruct_oneshot

from .kitti import load_scene
from .trace import arrays, checksum, timed


def prepare(args):
    ids = np.rint(np.linspace(0, 4540, 1024)).astype(int)
    scene = load_scene(args.data, ids, long_side=512)
    if scene["depth"] is None or scene["images"].shape != (1024, 3, 160, 512):
        raise ValueError("Expected 1,024 color views and projected lidar")
    np.save(args.output / "images.npy", scene["images"].numpy())
    np.savez(
        args.output / "gt.npz",
        ids=ids,
        c2w=scene["c2w"],
        K=scene["K"],
        depth=scene["depth"],
    )
    print(
        "RGB",
        scene["images"].shape,
        "LiDAR",
        np.isfinite(scene["depth"]).sum(),
        flush=True,
    )


def save_sample(path, k, poses, depth, valid):
    out = path / f"{k:02d}.npz"
    sample = depth.reshape(-1).index_select(0, valid)
    with out.with_suffix(".tmp").open("wb") as stream:
        np.savez(
            stream, c2w=poses.cpu().numpy(), depth=sample.float().cpu().numpy()
        )
    out.with_suffix(".tmp").replace(out)


@torch.inference_mode()
def run(args):
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    x = torch.from_numpy(np.load(args.output / "images.npy"))
    digest = hashlib.sha256(x.numpy().tobytes()).hexdigest()
    mapper = LoopMapper.from_checkpoint(args.checkpoint)
    fast = args.method == "faster"
    root = args.output / args.method
    root.mkdir(parents=True, exist_ok=True)
    mode = "replay" if args.replay else "timed"
    dest = root / (mode + ".json")
    if dest.exists():
        raise FileExistsError(dest)

    def infer():
        if fast:
            return reconstruct_oneshot(mapper, x, max_steps=args.cap)
        return mapper.loop(x, max_steps=args.cap)

    print(mode, args.method, tuple(x.shape), digest, flush=True)
    record = dict(
        gpu=torch.cuda.get_device_name(), rgb_sha256=digest, cap=args.cap
    )
    if args.replay:
        with np.load(args.output / "gt.npz") as z:
            valid = torch.from_numpy(
                np.flatnonzero(np.isfinite(z["depth"]))
            ).to(mapper.device)
        refine = mapper.model.refine_latent_once
        step = 0

        def capture(batch, *a, **kw):
            nonlocal step
            outputs, start, state = refine(batch, *a, **kw)
            step += 1
            pose, depth = mapper.model.decode_refinement(batch, outputs, start)
            cameras, _, points = decode_cameras_and_points(pose, depth)
            save_sample(root, step, cameras[0], depth[0], valid)
            print("decoded", step, flush=True)
            return outputs, start, state

        with patch.object(mapper.model, "refine_latent_once", capture):
            run = infer()
        if step != run.executed_steps:
            raise ValueError("Missing pass")
        save_sample(
            root, step, run.primary.camera_to_world, run.primary.depth, valid
        )
    else:
        run, seconds, events = timed(mapper.model, infer, fast)
        record.update(seconds=seconds, events=events)
    record.update(
        passes=run.executed_steps,
        signals=run.signals,
        sha256=checksum(arrays(run.primary)),
        averaged=getattr(run, "averaged_cameras", 1),
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    print(json.dumps(record), flush=True)
    dest.with_suffix(".tmp").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--method", choices=("loopmap", "faster"))
    p.add_argument("--cap", type=int, default=32)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.data:
        prepare(args)
    else:
        run(args)
