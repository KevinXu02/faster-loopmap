"""Run both adaptive methods on matching MapAnything shards."""

import argparse
import subprocess
import sys
from pathlib import Path

from .sweep import VIEWS, run_name, scenes

SHARDS = {100: 48, 50: 16, 32: 12, 24: 8, 16: 6, 8: 4, 4: 4, 2: 2}
METHODS = ("adaptive", "oneshot")


def jobs():
    keys = scenes()
    for views in reversed(VIEWS):
        for index in range(SHARDS[views]):
            yield views, index, keys[index :: SHARDS[views]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=int)
    p.add_argument("--count", action="store_true")
    for name in ("data-root", "output", "checkpoint"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--method", choices=METHODS, help="Run one side only")
    args = p.parse_args()
    plan = list(jobs())
    if args.count:
        print(len(plan))
        return
    if args.index is None or not 0 <= args.index < len(plan):
        p.error(f"Expected an index from 0 to {len(plan) - 1}")
    if not all((args.data_root, args.output, args.checkpoint)):
        p.error("Need --data-root, --output and --checkpoint")
    views, index, selected = plan[args.index]
    order = METHODS if index % 2 == 0 else METHODS[::-1]
    for method in order:
        if args.method and method != args.method:
            continue
        path = args.output / run_name(views, method, index)
        cmd = [
            sys.executable,
            "-m",
            "benchmarks.full_sweep",
            "--worker",
            "--method",
            method,
            "--output",
            str(path),
            "--data-root",
            str(args.data_root),
            "--checkpoint",
            str(args.checkpoint),
            "--steps",
            "32",
            "--sets-per-scene",
            "10",
            "--workers",
            str(args.workers),
            "--views",
            str(views),
            "--scenes",
            *selected,
        ]
        print("Running", path, flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        from . import cached, ensemble_eval, evaluate, stack_eval

        del sys.argv[1]
        cached.enable()
        evaluate.LoopMapAdapter.hash_rgb = True
        if sys.argv[sys.argv.index("--method") + 1] == "adaptive":
            ensemble_eval.main()
        else:
            stack_eval.main()
    else:
        main()
