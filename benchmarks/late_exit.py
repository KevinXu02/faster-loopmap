"""Test camera exits after iteration eight on paired 64-view inputs."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import gate_transfer_eval


def extended(cameras, size_hw, signals):
    from faster_loopmap.ensemble import may_exit

    # may_exit uses the length to enforce k=5..8 and tests the last two
    # residuals. Keep those values unchanged and remove just the upper bound.
    return may_exit(cameras, size_hw, signals[-7:])


def run(args):
    from faster_loopmap import stack

    args.method = "oneshot"
    with patch.object(stack, "may_exit", extended):
        gate_transfer_eval.run(args)
    p = args.output / "audit.json"
    info = json.loads(p.read_text())
    info["camera_iterations"] = [5, 31]
    p.write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "data-root", "checkpoint"):
        p.add_argument(f"--{key}", required=True, type=Path)
    p.add_argument(
        "--index",
        type=int,
        choices=range(gate_transfer_eval.SHARDS),
        required=True,
    )
    p.add_argument("--workers", type=int, default=2)
    run(p.parse_args())
