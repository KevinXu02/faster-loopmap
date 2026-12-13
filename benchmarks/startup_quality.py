"""Score exactly the predictions timed in the fresh-process study."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from loopmap import LoopMapper

from faster_loopmap.stack import reconstruct_oneshot

from .hypersim import TEST, load_scene
from .metrics import score
from .rooms import load_smerf


def evaluate(args):
    row = json.loads(args.trial.read_text())
    name = row["scene"]
    v = row["views"]
    k = row["source_views"]
    scene = (load_scene if name in TEST else load_smerf)(args.root, name, k)
    ix = np.linspace(0, k - 1, v).round().astype(int)
    images = scene["images"][ix]
    ref = {key: scene[key][ix] for key in ("c2w", "depth", "K")}
    if (
        hashlib.sha256(images.numpy().tobytes()).hexdigest()
        != row["input_sha256"]
    ):
        raise ValueError("Source RGB differs")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    mapper = LoopMapper.from_checkpoint(args.checkpoint)
    scores = {}
    for m, records in row["records"].items():
        if m == "adaptive":
            result = mapper.loop(images, max_steps=32)
        else:
            result = reconstruct_oneshot(
                mapper, images, max_steps=32, fused=m == "fused"
            )
        out = result.primary
        arrays = [
            t.cpu().numpy()
            for t in (out.camera_to_world, out.intrinsics, out.depth)
        ]
        sha = hashlib.sha256()
        for data in arrays:
            sha.update(data.tobytes())
        if not all(
            t["sha256"] == sha.hexdigest()
            and t["passes"] == result.executed_steps
            for t in records
        ):
            raise ValueError(f"Different predictions for {m}")
        scores[m] = dict(sha256=sha.hexdigest(), **score(ref, *arrays))
        print(
            name,
            v,
            m,
            scores[m]["auc3_pct"],
            scores[m]["depth_abs_rel"],
            flush=True,
        )
        del result, out
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / args.trial.name).write_text(
        json.dumps(scores, indent=2, allow_nan=False) + "\n"
    )


def collect(source, output):
    rows = {
        p.stem: json.loads(p.read_text()) for p in sorted(source.glob("*.json"))
    }
    if len(rows) != 6 or any(
        set(d) != {"adaptive", "native", "fused"} for d in rows.values()
    ):
        raise ValueError("Incomplete accuracy data")
    output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", type=Path)
    for name in ("root", "trial", "checkpoint", "output"):
        p.add_argument("--" + name, type=Path, required=name == "output")
    args = p.parse_args()
    if args.collect:
        collect(args.collect, args.output)
    elif args.root and args.trial and args.checkpoint:
        evaluate(args)
    else:
        p.error("Provide --collect or --root, --trial and --checkpoint")
