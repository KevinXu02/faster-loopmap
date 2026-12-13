"""Compare the default camera window with the original 5–8 control."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import gate_transfer_eval


def short_window(cameras, size_hw, signals):
    from faster_loopmap.ensemble import may_exit

    return len(signals) + 1 <= 8 and may_exit(cameras, size_hw, signals)


def run(args):
    from faster_loopmap import stack

    args.method = "oneshot"
    if args.short_window:
        with patch.object(stack, "may_exit", short_window):
            gate_transfer_eval.run(args)
        return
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
    p.add_argument("--short-window", action="store_true")
    run(p.parse_args())
