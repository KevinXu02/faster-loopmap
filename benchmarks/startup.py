"""Measure one call per fresh Python process and record Triton cache hits."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory


def worker(args):
    import numpy as np
    import torch
    from loopmap import LoopMapper

    if args.method != "adaptive":
        from faster_loopmap.stack import reconstruct_oneshot, reconstruct_stack

        infer = reconstruct_oneshot if args.oneshot else reconstruct_stack
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t = time.perf_counter()
    images = torch.from_numpy(np.load(args.images))
    start = time.perf_counter()
    mapper = LoopMapper.from_checkpoint(args.checkpoint)
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    events = []
    if args.method == "adaptive":
        result = mapper.loop(images, max_steps=32)
    else:
        if args.method == "fused":
            import triton

            def record(**kwargs):
                events.append([kwargs["src"].name, kwargs["cache_hit"]])

            triton.knobs.compilation.listener = record
        result = infer(
            mapper, images, max_steps=32, fused=args.method == "fused"
        )
    torch.cuda.synchronize()
    end = time.perf_counter()
    out = result.primary
    digest = hashlib.sha256()
    for x in (out.camera_to_world, out.intrinsics, out.depth):
        digest.update(x.cpu().numpy().tobytes())
    row = dict(
        method=args.method,
        views=len(images),
        resolution=list(images.shape[2:]),
        import_s=t - float(os.environ["FLM_T0"]),
        load_s=loaded - start,
        first_s=end - loaded,
        total_s=end - start + t - float(os.environ["FLM_T0"]),
        gpu=torch.cuda.get_device_name(),
        passes=result.executed_steps,
        events=events,
        sha256=digest.hexdigest(),
    )
    if getattr(args, "reference", None):
        from .metrics import score

        with np.load(args.reference) as data:
            scene = {k: data[k] for k in ("c2w", "K", "depth")}
        row["quality"] = score(
            scene,
            out.camera_to_world.cpu().numpy(),
            out.intrinsics.cpu().numpy(),
            out.depth.cpu().numpy(),
        )
    print(json.dumps(row), flush=True)


def launch(args):
    import numpy as np

    root = args.input / args.scene
    ref = np.load(root / "reference.npz")["rgb"]
    ix = np.linspace(0, len(ref) - 1, args.views).round().astype(int)
    if len(set(ix)) != args.views:
        raise ValueError("Insufficient views")
    data = (
        np.ascontiguousarray(ref[ix].transpose(0, 3, 1, 2), dtype=np.float32)
        / 255.0
    )
    args.output.mkdir(parents=True, exist_ok=True)
    dest = args.output / f"{args.scene}-{args.views}.json"
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "images.npy"
        np.save(path, data)
        env = dict(
            os.environ,
            TRITON_CACHE_DIR=str(Path(tmp) / "kernels"),
            CUDA_CACHE_PATH=str(Path(tmp) / "cuda"),
        )

        def run(name, p=path):
            cmd = [
                sys.executable,
                "-m",
                "benchmarks.startup",
                "worker",
                "--method",
                name,
                "--checkpoint",
                str(args.checkpoint),
                "--images",
                str(p),
            ]
            if args.oneshot:
                cmd.append("--oneshot")
            env["FLM_T0"] = str(time.perf_counter())
            out = subprocess.check_output(cmd, env=env, text=True)
            row = json.loads(out.splitlines()[-1])
            print(json.dumps(row), flush=True)
            return row

        cold = run("fused")
        # The next caller has a different view count and image resolution.
        probe = Path(tmp) / "probe.npy"
        count = 32 if args.views == 16 else 16
        np.save(
            probe,
            np.ascontiguousarray(
                ref[:count, 16:-16, 16:-16].transpose(0, 3, 1, 2),
                dtype=np.float32,
            )
            / 255.0,
        )
        resized = run("fused", probe)
        methods = ["adaptive", "native", "fused"]
        records = {m: [] for m in methods}
        for r in range(3):
            for m in methods[r:] + methods[:r]:
                records[m].append(run(m))
        payload = dict(
            scene=args.scene,
            oneshot=args.oneshot,
            views=args.views,
            source_views=len(ref),
            input_sha256=hashlib.sha256(data.tobytes()).hexdigest(),
            cold=cold,
            resized=resized,
            records=records,
        )
        dest.write_text(json.dumps(payload, indent=2) + "\n")


def report(args):
    cases = []
    for p in sorted(args.directory.glob("*.json")):
        d = json.loads(p.read_text())
        runs = d["records"]
        if not d["cold"]["events"] or any(e[1] for e in d["cold"]["events"]):
            raise ValueError(f"Cold cache expected {p}")
        for r in [d["resized"], *runs["fused"]]:
            if not r["events"] or not all(e[1] for e in r["events"]):
                raise ValueError(f"New compilation {p}")
        for method, rows in runs.items():
            if len(rows) != 3 or len({r["sha256"] for r in rows}) != 1:
                raise ValueError(f"Unstable predictions {p}")
            if method == "fused" and rows[0]["sha256"] != d["cold"]["sha256"]:
                raise ValueError(f"Cache-dependent predictions {p}")
        d["medians"] = {
            m: {
                k: median(r[k] for r in rows)
                for k in ("import_s", "load_s", "first_s", "total_s", "passes")
            }
            for m, rows in runs.items()
        }
        cases.append(d)
        print(
            d["scene"],
            d["views"],
            "empty",
            round(d["cold"]["first_s"], 3),
            {
                m: [round(v[k], 3) for k in ("first_s", "total_s", "passes")]
                for m, v in d["medians"].items()
            },
        )
    if not cases:
        raise ValueError("Missing measurements")
    args.output.write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for func, names in (
        (worker, ("checkpoint", "images")),
        (launch, ("checkpoint", "input", "output")),
        (report, ("directory", "output")),
    ):
        p = sub.add_parser(func.__name__)
        for key in names:
            p.add_argument("--" + key, type=Path, required=True)
        if func in (worker, launch):
            p.add_argument("--oneshot", action="store_true")
        if func == worker:
            p.add_argument("--reference", type=Path)
            p.add_argument(
                "--method",
                choices=("adaptive", "fused", "native"),
                required=True,
            )
        if func == launch:
            p.add_argument("--scene", required=True)
            p.add_argument("--views", type=int, required=True)
        p.set_defaults(func=func)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
