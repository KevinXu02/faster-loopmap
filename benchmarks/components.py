"""First-call ablations on the same inputs as the speed curve."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .scale import cohort

FIXED = (
    "dense4",
    "flash4",
    "fused4",
    "head",
    "unweighted",
    "unprotected",
    "hybrid",
    "finish",
    "last8",
    "all8",
    "stable8",
)
ADAPTIVE = ("adaptive", "last", "stable", "stack", "native", "oneshot")
SEARCH = ("shared", "near", "merge")
SOLVERS = ("adaptive8", "aitken", "anderson", "broyden")
METHODS = FIXED + ADAPTIVE + SEARCH + SOLVERS
HEAD_MIX = (
    "hybrid-only",
    "focus-hybrid",
    "focus-pool",
    "focus-grid4",
    "focus-grid8",
)
POOL_SWEEP = ("pool2", "pool4", "pool7-exact")
EXTRA = (*HEAD_MIX, *POOL_SWEEP, "late", "avg2+full", "avg4+full", "head+full")
KERNELS = {
    *EXTRA,
    "fused4",
    "head",
    "unweighted",
    "unprotected",
    "hybrid",
    "finish",
    "oneshot",
    "stack",
}


def predict(mapper, images, method):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if method in HEAD_MIX or method in POOL_SWEEP:
        from .head_mix import predict as mixed_predict

        return mixed_predict(mapper, images, method)
    if method in SEARCH:
        from .view_variants import infer

        return infer(mapper, images, method, max_steps=4)
    if method == "adaptive8":
        return mapper.loop(images, max_steps=8)
    if method in SOLVERS:
        from .solver_variants import infer

        return infer(mapper, images, method, max_steps=8)
    if method == "adaptive":
        return mapper.loop(images, max_steps=32)
    if method == "late":
        # This label identifies the long window in the historical pair.
        method = "oneshot"
    if method in ("stack", "oneshot", "native"):
        from faster_loopmap.stack import reconstruct_oneshot, reconstruct_stack

        call = reconstruct_stack if method == "stack" else reconstruct_oneshot
        return call(mapper, images, max_steps=32, fused=method != "native")
    if method in ("last", "stable", "all8", "stable8", "last8"):
        if method == "last8":
            return mapper.loop(images, max_steps=8, adaptive_stopping=False)
        from faster_loopmap.ensemble import reconstruct_ensemble

        adaptive = not method.endswith("8")
        return reconstruct_ensemble(
            mapper,
            images,
            steps=32 if adaptive else 8,
            window=method.removesuffix("8"),
            adaptive=adaptive,
            early_exit=adaptive,
        )

    def four():
        return mapper.loop(images, max_steps=4, adaptive_stopping=False)

    if method == "dense4":
        return four()
    with sdpa_kernel(
        [
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ]
    ):
        if method.endswith("+full"):
            from .grid_trajectory import predict as grid_predict

            return grid_predict(mapper, images, method, trace=False)
        if method == "flash4":
            return four()
        from faster_loopmap import head
        from faster_loopmap.attention import accelerate

        if method == "finish":
            refine = mapper.model.refine_latent_once
            step = 0

            def mixed(*args, **kwargs):
                nonlocal step
                step += 1
                with accelerate(
                    mapper, images, "dense" if step == 4 else "hybrid"
                ):
                    return refine(*args, **kwargs)

            with patch.object(mapper.model, "refine_latent_once", mixed):
                result = four()
            if step != 4:
                raise ValueError("Expected four refinement calls")
            return result

        policy = {"fused4": "dense", "hybrid": "hybrid"}.get(method, "head")
        with accelerate(mapper, images, policy):
            if method == "unweighted":
                combine = head._combine

                def unit_weight(q, k, v, local, ratio):
                    return combine(q, k, v, local, 1.0)

                with patch.object(head, "_combine", unit_weight):
                    return four()
            if method == "unprotected":
                with patch.dict(head._PROTECT, clear=True):
                    return four()
            return four()


def worker(args):
    import numpy as np
    import torch
    from loopmap import LoopMapper

    from .metrics import score

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    images = torch.from_numpy(np.load(args.input / "images.npy"))
    mapper = LoopMapper.from_checkpoint(args.checkpoint)
    events = []
    if args.method in KERNELS:
        import triton

        def record(**kwargs):
            events.append([kwargs["src"].name, kwargs["cache_hit"]])

        triton.knobs.compilation.listener = record
    torch.cuda.synchronize()
    start = time.perf_counter()
    if args.short_window:
        from faster_loopmap import stack

        from .late_exit import short_window

        with patch.object(stack, "may_exit", short_window):
            result = predict(mapper, images, args.method)
    else:
        result = predict(mapper, images, args.method)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    out = result.primary
    poses, intrinsics, depth = (
        x.cpu().numpy()
        for x in (out.camera_to_world, out.intrinsics, out.depth)
    )
    with np.load(args.input / "reference.npz") as scene:
        quality = score(scene, poses, intrinsics, depth)
    data = dict(
        method=args.method,
        first_s=elapsed,
        passes=result.executed_steps,
        gpu=torch.cuda.get_device_name(),
        events=events,
        rgb_sha256=hashlib.sha256(images.numpy().tobytes()).hexdigest(),
        sha256=hashlib.sha256(
            poses.tobytes() + intrinsics.tobytes() + depth.tobytes()
        ).hexdigest(),
        depth_sha256=hashlib.sha256(depth.tobytes()).hexdigest(),
        auc3=quality["auc3_pct"],
        depth_pct=quality["depth_abs_rel"] * 100,
        averaged=getattr(result, "averaged_cameras", 1),
    )
    print(json.dumps(data, allow_nan=False), flush=True)


def launch(args):
    import numpy as np

    scene = cohort()[args.index]
    path = args.output / scene
    path.mkdir(parents=True, exist_ok=True)
    idx = np.rint(np.linspace(0, 99, args.views)).astype(int)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with np.load(args.input / (scene + ".npz")) as z:
            if len(set(z["ids"][idx].tolist())) != args.views:
                raise ValueError("Repeated views")
            rgb = z["images"][idx]
            if rgb.dtype == np.uint8:
                rgb = rgb.astype(np.float32) / 255.0
            np.save(folder / "images.npy", rgb)
            np.savez(
                folder / "reference.npz",
                **{k: z[k][idx] for k in ("depth", "c2w", "K")},
            )
        rng = random.Random(848 + args.index)
        methods = list(args.methods)
        rng.shuffle(methods)
        failed = []
        for method in methods:
            dest = path / (method + ".json")
            if dest.exists():
                continue
            cmd = [
                sys.executable,
                "-m",
                "benchmarks.components",
                "--input",
                tmp,
                "--checkpoint",
                str(args.checkpoint),
                "--method",
                method,
            ]
            # Only the paired 5–8 vs 5–31 experiment needs the old control.
            if method == "oneshot" and "late" in methods:
                cmd.append("--short-window")
            for trial in range(2):
                rec = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
                if rec.returncode:
                    print("FAILED", scene, method, flush=True)
                    failed.append(method)
                    break
                row = json.loads(rec.stdout.splitlines()[-1])
                if method in KERNELS and (
                    not row["events"] or not all(e[1] for e in row["events"])
                ):
                    if trial:
                        raise ValueError(
                            f"Persistent cache unavailable for {method}"
                        )
                    print("Populated missing cache", scene, method, flush=True)
                    continue
                row.update(
                    scene=scene,
                    views=args.views,
                    order=methods.index(method),
                    job=os.getenv("SLURM_JOB_ID"),
                )
                tmpfile = dest.with_suffix(".tmp")
                tmpfile.write_text(json.dumps(row, allow_nan=False) + "\n")
                tmpfile.replace(dest)
                print(
                    scene,
                    method,
                    row["passes"],
                    row["first_s"],
                    row["auc3"],
                    row["depth_pct"],
                    flush=True,
                )
                break
        if failed:
            raise RuntimeError(f"Failed methods {failed}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--views", type=int, choices=(64, 100), default=64)
    p.add_argument("--index", type=int, choices=range(35))
    p.add_argument("--method", choices=METHODS + EXTRA)
    p.add_argument(
        "--methods", nargs="+", choices=METHODS + EXTRA, default=METHODS
    )
    p.add_argument(
        "--short-window", action="store_true", help=argparse.SUPPRESS
    )
    args = p.parse_args()
    if args.method:
        worker(args)
    elif args.index is None or args.output is None:
        p.error("Specify --index and --output for a scene run")
    else:
        launch(args)
