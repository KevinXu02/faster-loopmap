"""Matched iteration trajectories and fixed-budget dense-finish controls."""

import argparse
import hashlib
import json
import random
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from loopmap import LoopMapper
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as sdpa

from faster_loopmap import hybrid
from faster_loopmap.attention import accelerate

from .metrics import score
from .scale import cohort

# AVGGT basic grid (arXiv 2512.02541 sec 4.2-4.3), adapted to LoopMap.
# Layer indices count all inter-frame layers. Five register-only layers
# are left untouched. No optional diagonal or dropped-token mean term.
GRIDS = {
    "grid": (0, 2, 2),
    "grid2": (2, 2, 2),
    "avg4": (9, 2, 2),
    "avg2": (9, 1, 2),
}
METHODS = ("dense", "hybrid", "head", *GRIDS)
FINISHES = ("hybrid", "head", *GRIDS)


def grid_attention(cutoff, dh, dw):
    keep = None

    def attend(q, k, v, *, layer, frames, special, grid_hw):
        nonlocal keep
        q, k = q.to(v.dtype), k.to(v.dtype)
        if layer < cutoff:

            def split(x):
                return (
                    x.unflatten(2, (frames, -1)).transpose(1, 2).flatten(0, 1)
                )

            y = sdpa(split(q), split(k), split(v))
            return y.unflatten(0, (-1, frames)).transpose(1, 2).flatten(2, 3)
        if keep is None:
            ids = torch.arange(k.size(2), device=k.device).view(frames, -1)
            patches = ids[1:, special:].reshape(frames - 1, *grid_hw)
            keep = torch.cat(
                (
                    ids[0],
                    ids[1:, :special].flatten(),
                    patches[:, ::dh, ::dw].flatten(),
                )
            )
        return sdpa(q, k.index_select(2, keep), v.index_select(2, keep))

    return attend


@contextmanager
def policy(mapper, images, name):
    if name in GRIDS:
        with (
            patch.object(hybrid, "attend", grid_attention(*GRIDS[name])),
            accelerate(mapper, images, "hybrid"),
        ):
            yield
    else:
        with accelerate(mapper, images, name):
            yield


def predict(mapper, images, name, trace):
    steps = 8 if trace else 4
    opts = dict(
        max_steps=steps,
        adaptive_stopping=False,
        decode_steps=list(range(1, 9)) if trace else None,
    )
    if not name.endswith("+full"):
        with policy(mapper, images, name):
            return mapper.loop(images, **opts)
    original = mapper.model.refine_latent_once
    step = 0

    def mixed(*args, **kwargs):
        nonlocal step
        step += 1
        op = "dense" if step == 4 else name.removesuffix("+full")
        with policy(mapper, images, op):
            return original(*args, **kwargs)

    with patch.object(mapper.model, "refine_latent_once", mixed):
        return mapper.loop(images, **opts)


def metrics(ref, out):
    poses, calib, depth = (
        x.cpu().numpy()
        for x in (out.camera_to_world, out.intrinsics, out.depth)
    )
    scores = score(ref, poses, calib, depth)
    return dict(
        auc3=scores["auc3_pct"],
        depth_pct=100 * scores["depth_abs_rel"],
        ate_pct=100 * scores["relative_ate_rmse"],
        sha256=hashlib.sha256(
            poses.tobytes() + calib.tobytes() + depth.tobytes()
        ).hexdigest(),
    )


def run_scene(mapper, scene, args):
    target = args.output / (scene + ".json")
    idx = np.rint(np.linspace(0, 99, 64)).astype(int)
    with np.load(args.input / (scene + ".npz")) as z:
        if len(set(z["ids"][idx].tolist())) != 64:
            raise ValueError("Repeated images")
        rgb = z["images"][idx]
        if rgb.dtype == np.uint8:
            rgb = rgb.astype(np.float32) / 255
        ref = {k: z[k][idx] for k in ("depth", "c2w", "K")}
    images = torch.from_numpy(rgb)
    data = dict(
        scene=scene,
        gpu=torch.cuda.get_device_name(),
        rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
        trace={},
        timed={},
    )
    rnd = random.Random(scene)

    def measure(names, trace):
        rnd.shuffle(names)
        for name in names:
            torch.cuda.synchronize()
            start = time.perf_counter()
            pred = predict(mapper, images, name, trace)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if trace:
                rows = [
                    metrics(ref, pred.reconstructions[i]) for i in range(1, 9)
                ]
                data["trace"][name] = rows
                print(
                    scene, name, [round(v["auc3"], 2) for v in rows], flush=True
                )
            else:
                if pred.executed_steps != 4:
                    raise ValueError(name)
                row = metrics(ref, pred.primary)
                data["timed"][name] = dict(row, seconds=elapsed)
                print(
                    scene,
                    name,
                    round(elapsed, 3),
                    round(row["auc3"], 2),
                    flush=True,
                )
            del pred

    measure(list(METHODS), True)
    # Every kernel and shape is warm. Only the final iteration is decoded.
    measure([*METHODS, *(n + "+full" for n in FINISHES)], False)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(target)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--shards", type=int, required=True)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    mapper = LoopMapper.from_checkpoint(args.checkpoint)
    args.output.mkdir(exist_ok=True, parents=True)
    with sdpa_kernel(
        [
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ]
    ):
        for scene in cohort()[args.index :: args.shards]:
            run_scene(mapper, scene, args)


if __name__ == "__main__":
    main()
