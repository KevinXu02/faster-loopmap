"""Run two fresh processes on identical CPU RGB and record first-call time and peak allocation."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def inputs(path, views):
    if path.is_dir():
        from loopmap import load_images

        paths = sorted(
            p for p in path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if len(paths) < views:
            raise ValueError(f"Found {len(paths)} images, need {views}")
        indices = np.linspace(0, len(paths) - 1, views).round().astype(int)
        return load_images([paths[i] for i in indices]).numpy(), None

    with np.load(path, allow_pickle=False) as data:
        images = data["images"]
        if len(images) < views:
            raise ValueError("Too few images")
        indices = np.linspace(0, len(images) - 1, views).round().astype(int)
        rgb = images[indices]
        if rgb.dtype == np.uint8:
            rgb = rgb.astype(np.float32) / 255
        ref = {k: data[k][indices] for k in ("c2w", "depth")}
        return rgb, ref


def worker(args):
    import torch
    import triton
    from loopmap import LoopMapper

    from faster_loopmap import LoopMapper as FastMapper
    from faster_loopmap.inference import _supported

    rgb, ref = inputs(args.input, args.views)
    if (
        rgb.ndim != 4
        or rgb.shape[1] != 3
        or rgb.dtype != np.float32
        or not (0 <= rgb.min() <= rgb.max() <= 1)
    ):
        raise ValueError("Expected finite FP32 RGB in [0,1], shape (V,3,H,W)")
    images = torch.from_numpy(np.ascontiguousarray(rgb))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    fast = args.worker == "faster"
    mapper = (FastMapper if fast else LoopMapper).from_checkpoint(args.checkpoint)
    if fast and not _supported(mapper.model, mapper.device):
        raise RuntimeError(
            "Accelerated path unavailable. Refusing to time a dense fallback."
        )
    events = []
    if fast and hasattr(triton, "knobs"):

        def listener(**event):
            events.append(bool(event["cache_hit"]))

        triton.knobs.compilation.listener = listener
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if args.fixed:
        result = mapper.loop(images, max_steps=16, adaptive_stopping=False)
    else:
        result = mapper.loop(images, max_steps=32)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    row = {
        "seconds": seconds,
        "iterations": result.executed_steps,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "cache_hits": events,
    }
    scene = result.primary
    for tensor in (scene.camera_to_world, scene.intrinsics, scene.depth, scene.points):
        if not torch.isfinite(tensor).all():
            raise ValueError("Non-finite reconstruction")
    if ref is not None:
        from metrics import score

        row.update(
            score(ref, scene.camera_to_world.cpu().numpy(), scene.depth.cpu().numpy())
        )
    props = torch.cuda.get_device_properties(0)
    print(
        json.dumps(
            {
                "gpu": props.name,
                "uuid": str(props.uuid),
                "torch": torch.__version__,
                "triton": triton.__version__,
                "shape": list(images.shape),
                "rgb_sha256": hashlib.sha256(images.numpy()).hexdigest(),
                "measurement": row,
            },
            allow_nan=False,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="Photo folder or prepared scene .npz"
    )
    parser.add_argument("--views", type=int, default=64)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--fixed", action="store_true", help="Use exactly 16 iterations on both methods"
    )
    parser.add_argument("--faster-first", action="store_true")
    parser.add_argument(
        "--cached",
        action="store_true",
        help="If a kernel compiles, repeat in a new process and retain both measurements",
    )
    parser.add_argument(
        "--worker", choices=("loopmap", "faster"), help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.views < 3:
        parser.error("Use at least 3 views")
    if args.worker:
        worker(args)
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    order = ["loopmap", "faster"]
    if args.faster_first:
        order.reverse()
    pair = {"scene": args.input.stem, "order": order}
    if args.fixed:
        pair["fixed_iterations"] = 16
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    pair["checkpoint_sha256"] = digest.hexdigest()
    metadata = None
    for method in order:
        for attempt in range(2):
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                *sys.argv[1:],
                "--worker",
                method,
            ]
            data = json.loads(subprocess.check_output(cmd, text=True).splitlines()[-1])
            measurement = data.pop("measurement")
            if metadata is not None and data != metadata:
                raise ValueError("Device, software, or RGB inputs differ")
            metadata = data
            if method == "faster" and args.cached:
                hits = measurement["cache_hits"]
                if not hits:
                    raise RuntimeError(
                        "Cannot verify Triton cache reuse. Try Triton 3.6 or omit --cached."
                    )
                if not all(hits):
                    if attempt:
                        raise RuntimeError("Persistent Triton cache not working")
                    pair["compile_call"] = measurement
                    continue
            pair[method] = measurement
            break
    metadata.pop("uuid")
    pair.update(metadata)
    pair["speedup"] = pair["loopmap"]["seconds"] / pair["faster"]["seconds"]
    text = json.dumps(pair, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        print(text, file=f)
    print(text)


if __name__ == "__main__":
    main()
