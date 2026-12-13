"""Paired LoopMap and combined-policy timings on the long SMERF selections."""

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

CASES = {
    "berlin_chain": (128, 32),
    "nyc_chain": (128, 32),
    "living_room": (369, 4),
    "study": (214, 4),
    "nyc_kitchen_dining": (222, 4),
}
METHODS = ("dense", "stack")


def benchmark(mapper, scene, room, cap):
    """Warm both policies, alternate the run order, score the final repeat."""
    import torch

    from faster_loopmap.stack import reconstruct_stack

    from .metrics import score

    images = scene["images"]
    names = [p.name for p in scene["paths"]]
    digest = hashlib.sha256(json.dumps(names).encode()).hexdigest()
    runs = {m: [] for m in METHODS}
    metrics = {}
    for repeat in range(4):
        order = METHODS if repeat % 2 == 0 else METHODS[::-1]
        for method in order:
            infer = mapper.loop if method == "dense" else reconstruct_stack
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            if method == "dense":
                result = infer(images, max_steps=cap)
            else:
                result = infer(mapper, images, max_steps=cap)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            if repeat:
                reason = "latent" if result.stopped else "cap"
                runs[method].append(
                    dict(
                        seconds=seconds,
                        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                        passes=result.executed_steps,
                        exit_reason=getattr(result, "exit_reason", reason),
                        averaged_cameras=getattr(result, "averaged_cameras", 1),
                    )
                )
            print(
                room, method, repeat, seconds, result.executed_steps, flush=True
            )
            if repeat == 3:
                out = result.primary
                if not torch.isfinite(out.points).all():
                    raise ValueError("Nonfinite world points")
                metrics[method] = score(
                    scene,
                    out.camera_to_world.cpu().numpy(),
                    out.intrinsics.cpu().numpy(),
                    out.depth.cpu().numpy(),
                )
                del out
            del result
    methods = {}
    for method, rows in runs.items():
        median = statistics.median(row["seconds"] for row in rows)
        methods[method] = dict(
            median_s=median,
            runs=rows,
            metrics=metrics[method],
        )
    return dict(
        views=len(images),
        cap=cap,
        images_sha256=digest,
        methods=methods,
        speedup=methods["dense"]["median_s"] / methods["stack"]["median_s"],
    )


def run(args):
    import torch
    from loopmap import LoopMapper

    from .rooms import load_smerf

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    with args.checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    meta = dict(
        torch=torch.__version__,
        device=torch.cuda.get_device_name(),
        checkpoint_sha256=digest,
        tf32=True,
        warmups=1,
        repeats=3,
    )
    mapper = LoopMapper.from_checkpoint(args.checkpoint)
    args.directory.mkdir(parents=True, exist_ok=True)
    for room in args.rooms or CASES:
        count, cap = CASES[room]
        scene = load_smerf(args.root, room, count)
        row = benchmark(mapper, scene, room, cap)
        record = dict(metadata=meta, room=room, result=row)
        with (args.directory / f"{room}.json").open("x") as stream:
            print(json.dumps(record, allow_nan=False), file=stream)
        del scene


def report(args):
    metadata = None
    cases = {}
    for room, config in CASES.items():
        record = json.loads((args.directory / f"{room}.json").read_text())
        row = record["result"]
        if metadata is None:
            metadata = record["metadata"]
        if (
            metadata != record["metadata"]
            or record["room"] != room
            or (row["views"], row["cap"]) != config
        ):
            raise ValueError(f"Invalid settings for {room}")
        for method in METHODS:
            data = row["methods"][method]
            runs = data["runs"]
            if (
                len(runs) != 3
                or any(
                    not 0 < r["seconds"] < math.inf
                    or not 1 <= r["passes"] <= config[1]
                    for r in runs
                )
                or statistics.median(r["seconds"] for r in runs)
                != data["median_s"]
            ):
                raise ValueError(f"Invalid timings for {room} {method}")
        pair = row["methods"]
        if (
            row["speedup"]
            != pair["dense"]["median_s"] / pair["stack"]["median_s"]
        ):
            raise ValueError(f"Invalid speedup for {room}")
        cases[room] = row
    report = dict(metadata=metadata, cases=cases)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    launch = sub.add_parser("run")
    for key in ("root", "checkpoint", "directory"):
        launch.add_argument("--" + key, type=Path, required=True)
    launch.add_argument("--rooms", nargs="+", choices=tuple(CASES))
    launch.set_defaults(func=run)
    merge = sub.add_parser("report")
    merge.add_argument("directory", type=Path)
    merge.add_argument("output", type=Path)
    merge.set_defaults(func=report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
