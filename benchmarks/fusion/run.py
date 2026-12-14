"""Measure one fresh inference per implementation on identical images."""

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

from . import METHODS, reconstruct


def measure(args, scene):
    import numpy as np
    import torch
    import triton
    from loopmap import LoopMapper

    from ..metrics import score

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    idx = np.rint(np.linspace(0, 99, args.views)).astype(int)
    with np.load(args.input / f"{scene}.npz") as data:
        if len(set(data["ids"][idx].tolist())) != args.views:
            raise ValueError("Repeated input")
        rgb = data["images"][idx]
        if rgb.dtype == np.uint8:
            rgb = rgb.astype(np.float32) / 255.0
        reference = {key: data[key][idx] for key in ("c2w", "K", "depth")}
    images = torch.from_numpy(rgb)
    mapper = LoopMapper.from_checkpoint(args.checkpoint)
    events = []

    def record(**kwargs):
        events.append([kwargs["src"].name, kwargs["cache_hit"]])

    triton.knobs.compilation.listener = record
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = reconstruct(
        mapper, images, method=args.worker, max_steps=args.steps
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    out = result.primary
    poses, intrinsics, depth = (
        x.cpu().numpy()
        for x in (out.camera_to_world, out.intrinsics, out.depth)
    )
    quality = score(reference, poses, intrinsics, depth)
    measurement = dict(
        scene=scene,
        views=args.views,
        method=args.worker,
        max_steps=args.steps,
        first_s=elapsed,
        iterations=result.executed_steps,
        exit=result.exit_reason,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        peak_gb=torch.cuda.max_memory_allocated() / 1e9,
        events=events,
        input_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
        output_sha256=hashlib.sha256(
            poses.tobytes() + intrinsics.tobytes() + depth.tobytes()
        ).hexdigest(),
        auc3=quality["auc3_pct"],
        depth_pct=quality["depth_abs_rel"] * 100,
    )
    print(json.dumps(measurement, allow_nan=False), flush=True)


def main():
    from ..scale import cohort

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--index", type=int, required=True, choices=range(len(cohort()))
    )
    p.add_argument("--views", type=int, default=64, choices=range(16, 101))
    p.add_argument("--steps", type=int, default=32, choices=range(3, 33))
    p.add_argument(
        "--methods", nargs="+", choices=METHODS, default=["current", "packed"]
    )
    p.add_argument("--worker", choices=METHODS)
    args = p.parse_args()
    scene = cohort()[args.index]
    if args.worker:
        return measure(args, scene)
    path = args.output / f"k{args.steps}-v{args.views}" / scene
    path.mkdir(exist_ok=True, parents=True)
    methods = list(args.methods)
    random.Random(848 + args.index + args.views).shuffle(methods)
    failed = []
    for i, method in enumerate(methods):
        dest = path / f"{method}.json"
        if dest.exists():
            continue
        cmd = [
            sys.executable,
            "-m",
            "benchmarks.fusion.run",
            *sys.argv[1:],
            "--worker",
            method,
        ]
        for trial in range(2):
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
            if proc.returncode:
                failed.append(method)
                break
            row = json.loads(proc.stdout.splitlines()[-1])
            row["order"] = i
            print(json.dumps(row), flush=True)
            if not row["events"] or not all(v for _, v in row["events"]):
                if trial:
                    failed.append(method)
                    break
                (path / f"{method}-cache-miss.json").write_text(
                    json.dumps(row) + "\n"
                )
                continue
            dest.write_text(json.dumps(row) + "\n")
            break
    if failed:
        raise RuntimeError(f"Failed methods {failed}")


if __name__ == "__main__":
    main()
