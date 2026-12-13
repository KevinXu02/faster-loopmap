"""Time both paths on the same device. Keep full results for 3D playback."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from loopmap import LoopMapper

from faster_loopmap.stack import reconstruct_stack

from ..hypersim import TEST, load_scene
from ..metrics import score
from ..rooms import load_smerf


def measure(mapper, scene, name, dest, *, oneshot=False):
    if oneshot:
        from faster_loopmap.stack import reconstruct_oneshot

        faster = reconstruct_oneshot
    else:
        faster = reconstruct_stack
    images = scene["images"]
    views = len(images)
    modes = ("loopmap", "faster")
    results = {m: dict(seconds=[], passes=[]) for m in modes}
    dest.mkdir(parents=True, exist_ok=True)
    print(name, images.shape, torch.cuda.get_device_name())
    for rep in range(5):
        for method in modes if rep % 2 == 0 else modes[::-1]:
            torch.cuda.synchronize()
            start = time.perf_counter()
            if method == "loopmap":
                run = mapper.loop(images, max_steps=32)
            else:
                run = faster(mapper, images, max_steps=32)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            print(rep, method, round(elapsed, 3), run.executed_steps)
            rec = results[method]
            if rep:
                rec["seconds"].append(elapsed)
                rec["passes"].append(run.executed_steps)
            if rep == 4:
                if len(set(rec["passes"])) != 1:
                    raise ValueError("Stop changed over repeats")
                out = run.primary
                poses = out.camera_to_world.cpu().numpy()
                k = out.intrinsics.cpu().numpy()
                z = out.depth.cpu().numpy()
                metrics = score(scene, poses, k, z)
                rec.update(
                    median_s=statistics.median(rec["seconds"]),
                    metrics=metrics,
                    averaged_cameras=getattr(run, "averaged_cameras", 1),
                    exit_reason=getattr(run, "exit_reason", None),
                )
                np.savez(dest / f"{method}.npz", poses=poses, K=k, depth=z)
                del out
            del run
    record = dict(
        scene=name,
        variant=faster.__name__,
        views=views,
        resolution_hw=list(images.shape[2:]),
        images_sha256=hashlib.sha256(images.numpy().tobytes()).hexdigest(),
        accelerator=torch.cuda.get_device_name(),
        cap=32,
        reference="Hypersim dense" if name in TEST else "SMERF sparse COLMAP",
        methods=results,
        speedup=results["loopmap"]["median_s"] / results["faster"]["median_s"],
    )
    rgb = (images.numpy().transpose(0, 2, 3, 1) * 255).round().astype(np.uint8)
    np.savez(
        dest / "reference.npz",
        rgb=rgb,
        c2w=scene["c2w"],
        K=scene["K"],
    )
    payload = json.dumps(record, indent=2, allow_nan=False)
    (dest / "metrics.json").write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--views", type=int, required=True)
    parser.add_argument("--oneshot", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    mapper = LoopMapper.from_checkpoint(args.checkpoint)
    loader = load_scene if args.scene in TEST else load_smerf
    scene = loader(args.root, args.scene, args.views)
    measure(
        mapper,
        scene,
        args.scene,
        args.output / args.scene,
        oneshot=args.oneshot,
    )
