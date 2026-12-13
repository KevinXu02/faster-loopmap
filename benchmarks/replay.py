"""Replay the causal rule on unique SMERF calibration trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from faster_loopmap.ensemble import may_exit


@torch.inference_mode()
def replay(root, analysis):
    rows = analysis["per_set"]
    for row in rows:
        path = root / row["city"] / f"{row['sample']:03}.npz"
        scores = row["scores"]
        selected = scores["stable-adaptive"]
        with np.load(path, allow_pickle=False) as trace:
            cameras = torch.from_numpy(trace["encoded"])
            signals = trace["signals"].reshape(-1).tolist()
            size = tuple(trace["hw"].tolist())
            for k in range(5, min(32, selected["steps"])):
                if may_exit(
                    list(cameras[2:k].split(1)), size, signals[: k - 1]
                ):
                    selected = scores[f"stable-{k}"]
                    break
        scores["adaptive-gate"] = selected
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "analysis", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    rows = replay(args.root, json.loads(args.analysis.read_text()))
    args.output.write_text(json.dumps(rows, allow_nan=False) + "\n")
    print(f"Replayed {len(rows)} unique ordered inputs")
