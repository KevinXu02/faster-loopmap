"""Plan the full dense N-view benchmark or execute one independent shard."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

VIEWS = (2, 4, 8, 16, 24, 32, 50, 100)
SHARDS = {100: 8, 50: 4, 32: 3, 24: 2, 16: 2}
LABELS = ("dense", "head", "hybrid")


def scenes():
    manifest = Path(__file__).with_name("mapanything_files.json")
    return sorted(
        str(Path(f["path"]).with_suffix(""))
        for f in json.loads(manifest.read_text())["files"]
    )


def jobs():
    # Interleave methods at each size. Keep the original dataset and sampler
    # intact in the evaluator, selecting the same sets in each shard.
    keys = scenes()
    for n in reversed(VIEWS):
        splits = SHARDS.get(n, 1)
        for i in range(splits):
            for method in LABELS:
                yield n, method, i, keys[i::splits]


def run_name(n, method, index):
    return f"{n:03d}/{method}/{index:02d}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", action="store_true")
    parser.add_argument("--index", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    plan = list(jobs())
    if args.count:
        print(len(plan))
        return
    if args.index is None or not 0 <= args.index < len(plan):
        parser.error(f"Specify --index between 0 and {len(plan) - 1}")
    if not all((args.output, args.checkpoint, args.data_root)):
        parser.error("Need --output, --data-root and --checkpoint")
    from faster_loopmap import METHODS

    n, method, i, subset = plan[args.index]
    dest = args.output / run_name(n, method, i)
    cmd = [
        sys.executable,
        "-m",
        "benchmarks.cached",
        "--method",
        METHODS[LABELS.index(method)],
        "--output",
        str(dest),
        "--checkpoint",
        str(args.checkpoint),
        "--data-root",
        str(args.data_root),
        "--views",
        str(n),
        "--steps",
        str(args.steps),
        "--workers",
        str(args.workers),
        "--scenes",
        *subset,
    ]
    print(f"Running {dest}", flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
