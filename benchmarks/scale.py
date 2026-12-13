"""Paired first reconstruction times as the number of input images grows."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .sweep import scenes

VIEWS = (16, 24, 32, 50, 64, 80, 100)


def cohort():
    return [
        s.replace("/", "-")
        for s in scenes()
        if s.split("/")[0] in ("scannetppv2", "tav2_wb")
    ]


def jobs():
    # Mix the dataset and method order at each view count. Every scene is
    # evaluated at every size, with one pair per (scene, size) on one GPU.
    keys = cohort()
    rng = np.random.default_rng(547)
    rng.shuffle(keys)
    for i, v in enumerate(reversed(VIEWS)):
        for j, name in enumerate(keys):
            yield name, v, (i + j) % 2 == 0


def predict(args, directory, method):
    cmd = [
        sys.executable,
        "-m",
        "benchmarks.startup",
        "worker",
        "--checkpoint",
        str(args.checkpoint),
        "--images",
        str(directory / "rgb.npy"),
        "--reference",
        str(directory / "ref.npz"),
        "--method",
        method,
        "--oneshot",
    ]
    env = dict(os.environ, FLM_T0=str(time.perf_counter()))
    out = subprocess.check_output(cmd, text=True, env=env)
    r = json.loads(out.splitlines()[-1])
    if method == "fused" and (
        len(r["events"]) != 2 or not all(e[1] for e in r["events"])
    ):
        return None
    return r


def run(args):
    tasks = list(jobs())[args.index :: args.shards]
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as path:
        tmp = Path(path)
        for scene, v, first in tasks:
            dest = args.output / f"{scene}-{v}.json"
            if dest.exists():
                continue
            ix = np.rint(np.linspace(0, 99, v)).astype(int)
            with np.load(
                args.input / (scene + ".npz"), allow_pickle=False
            ) as z:
                ids = z["ids"][ix].tolist()
                if len(set(ids)) != v:
                    raise ValueError("Repeated frames")
                rgb = z["images"][ix]
                if rgb.dtype == np.uint8:
                    rgb = rgb.astype(np.float32) / 255.0
                np.save(tmp / "rgb.npy", rgb)
                np.savez(
                    tmp / "ref.npz",
                    **{k: z[k][ix] for k in ("depth", "c2w", "K")},
                )
            paired = {}
            order = ["adaptive", "fused"] if first else ["fused", "adaptive"]
            for method in order:
                row = predict(args, tmp, method)
                if row is None:
                    # Seed the persistent cache only when absent. Start a
                    # separate fresh process again to time a real cache hit.
                    print("Seeding Triton cache", flush=True)
                    row = predict(args, tmp, method)
                    if row is None:
                        raise ValueError("No Triton cache reuse")
                if row["views"] != v or row["resolution"] != list(
                    rgb.shape[-2:]
                ):
                    raise ValueError("Unexpected input shape")
                paired[method] = row
                print(
                    scene, v, method, row["first_s"], row["passes"], flush=True
                )
            data = dict(
                scene=scene,
                views=v,
                order=order,
                image_ids_sha256=hashlib.sha256(
                    json.dumps(ids).encode()
                ).hexdigest(),
                rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                methods=paired,
            )
            dest.with_suffix(".tmp").write_text(
                json.dumps(data, allow_nan=False) + "\n"
            )
            dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "output", "checkpoint"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    if not 0 <= args.index < args.shards:
        p.error("Invalid shard")
    run(args)
