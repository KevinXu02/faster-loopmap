"""Select 100 distinct views once per eligible WAI scene for scaling curves."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .evaluate import configure, make_loader, split_lists

KEYS = ("scannetppv2", "tav2_wb")


def prepare(args):
    scenes = split_lists()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg = configure(args.data_root, output / f"meta-{args.index}", 100, 0)
    groups = [(key, scene) for key in KEYS for scene in scenes[key]]
    subset = groups[args.index :: args.shards]
    for key in KEYS:
        names = [s for k, s in subset if k == key]
        if not names:
            continue
        data = make_loader(cfg, key, scenes[key], names, 1, 0)
        for views in data:
            name = views[0]["label"][0]
            ids = [v["instance"][0] for v in views]
            if name not in names or len(set(ids)) != 100:
                raise ValueError((key, name, len(set(ids))))
            rgb = torch.cat([v["img"] for v in views]).numpy()
            if (
                views[0]["data_norm_type"][0] != "identity"
                or not np.isfinite(rgb).all()
            ):
                raise ValueError("Invalid RGB")
            packed = (rgb * 255).round().astype(np.uint8)
            if not np.array_equal(packed.astype(np.float32) / 255, rgb):
                packed = rgb
            ref = dict(
                c2w=torch.cat([v["camera_pose"] for v in views]).numpy(),
                K=torch.cat([v["camera_intrinsics"] for v in views]).numpy(),
                depth=torch.cat([v["depthmap"][..., 0] for v in views]).numpy(),
            )
            path = output / f"{key}-{name}.npz"
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez(f, images=packed, ids=np.asarray(ids), **ref)
            path.with_suffix(".tmp").replace(path)
            print(key, name, packed.shape, packed.dtype, flush=True)
    print(json.dumps(subset))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    opts = parser.parse_args()
    if not 0 <= opts.index < opts.shards:
        parser.error("Invalid shard")
    prepare(opts)
