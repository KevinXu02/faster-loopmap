"""Trace one fresh reconstruction, then decode a separate replay for display."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from loopmap import LoopMapper
from loopmap.inference import decode_cameras_and_points


def arrays(out):
    tensors = out.camera_to_world, out.intrinsics, out.depth
    return tuple(t.cpu().numpy() for t in tensors)


def checksum(values):
    result = hashlib.sha256()
    for value in values:
        result.update(value.tobytes())
    return result.hexdigest()


def save(dest, step, values):
    poses, intrinsics, depth = values
    if not all(np.isfinite(x).all() for x in values) or depth.min() <= 0:
        raise ValueError(f"Invalid reconstruction on pass {step}")
    path = dest / f"{step:02d}.npz"
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, poses=poses, K=intrinsics, depth=depth)
    path.with_suffix(".tmp").replace(path)


def timed(model, infer, faster):
    """A timestamp at the next pass includes the preceding stop decision."""
    markers = [torch.cuda.Event(enable_timing=True) for _ in range(32)]
    origin = torch.cuda.Event(enable_timing=True)
    count = 0
    original = model.refine_latent_once
    events = []

    def mark(*args, **kwargs):
        nonlocal count
        if count:
            markers[count - 1].record()
        count += 1
        return original(*args, **kwargs)

    def record(**kwargs):
        events.append([kwargs["src"].name, kwargs["cache_hit"]])

    with patch.object(model, "refine_latent_once", mark):
        torch.cuda.synchronize()
        start = time.perf_counter()
        origin.record()
        if faster:
            import triton

            triton.knobs.compilation.listener = record
        result = infer()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if faster:
            triton.knobs.compilation.listener = None

    if count != result.executed_steps:
        raise ValueError("Unexpected pass count")
    if faster and events != [["_norm_rope", True]] * 2:
        raise RuntimeError(f"Expected two Triton cache hits, received {events}")
    seconds = [origin.elapsed_time(m) / 1000 for m in markers[: count - 1]]
    seconds.append(elapsed)
    if any(a >= b for a, b in zip([0.0] + seconds[:-1], seconds, strict=True)):
        raise ValueError("Nonmonotonic timestamps")
    return result, seconds, events


def replay(model, infer, count, dest):
    """Decode raw observed passes outside the timer, never feeding them back."""
    original = model.refine_latent_once
    step = 0

    def capture(batch, *args, **kwargs):
        nonlocal step
        outputs, start, state = original(batch, *args, **kwargs)
        step += 1
        if step < count:
            encoded, depth = model.decode_refinement(batch, outputs, start)
            poses, intrinsics, _ = decode_cameras_and_points(encoded, depth)
            values = poses[0], intrinsics[0], depth[0].float()
            save(dest, step, tuple(x.cpu().numpy() for x in values))
        return outputs, start, state

    with patch.object(model, "refine_latent_once", capture):
        result = infer()
    if result.executed_steps != count or step != count:
        raise ValueError("Replay changed the stopping point")
    return result


def trace(args):
    scene = args.root / args.scene
    meta = json.loads((scene / "metrics.json").read_text())
    if meta["variant"] != "reconstruct_oneshot" or meta["cap"] != 32:
        raise ValueError("Expected the reference film for --method oneshot")
    with np.load(scene / "reference.npz") as z:
        rgb = np.ascontiguousarray(z["rgb"].transpose(0, 3, 1, 2), np.float32)
    rgb /= 255.0
    input_hash = checksum([rgb])
    if input_hash != meta["images_sha256"]:
        raise ValueError("Film RGB hash mismatch")
    with np.load(scene / f"{args.method}.npz") as z:
        reference = checksum(z[k] for k in ("poses", "K", "depth"))

    faster = args.method == "faster"
    if faster:
        from faster_loopmap.stack import reconstruct_oneshot

    def infer():
        if faster:
            return reconstruct_oneshot(mapper, images, max_steps=32, fused=True)
        return mapper.loop(images, max_steps=32)

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    images = torch.from_numpy(rgb)
    dest = args.output / args.scene / args.method
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "trace.json").exists():
        raise FileExistsError(dest / "trace.json")
    mapper = LoopMapper.from_checkpoint(args.checkpoint)
    gpu = torch.cuda.get_device_name()
    if gpu != meta["accelerator"]:
        raise ValueError("Expected the same accelerator as the reference")
    result, seconds, events = timed(mapper.model, infer, faster)
    count = result.executed_steps
    final = arrays(result.primary)
    real = checksum(final)
    if real != reference or set(meta["methods"][args.method]["passes"]) != {
        count
    }:
        raise ValueError("Final output or pass count differs from the film")
    print(args.scene, args.method, count, seconds, events, real, flush=True)

    # The final frame comes directly from the timed output. This includes
    # the stable camera ensemble in our method, if it was selected.
    save(dest, count, final)
    repeated = replay(mapper.model, infer, count, dest)
    check = checksum(arrays(repeated.primary))
    if check != real or repeated.signals != result.signals:
        raise ValueError("Replay changed the final output or latent history")
    payload = dict(
        scene=args.scene,
        method=args.method,
        gpu=gpu,
        views=len(images),
        resolution_hw=list(images.shape[2:]),
        passes=count,
        seconds=seconds,
        first_s=seconds[-1],
        events=events,
        input_sha256=input_hash,
        sha256=real,
        reference_sha256=reference,
        replay_sha256=check,
        signals_match=True,
        averaged_cameras=getattr(result, "averaged_cameras", 1),
        exit_reason=getattr(result, "exit_reason", None),
        timing="CPU RGB to synchronized reconstruction after model load",
        markers="CUDA stream before next pass, final synchronized wall time",
        previews="Separate replay of observed passes, timed output at finish",
    )
    temp = dest / "trace.tmp"
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(dest / "trace.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "checkpoint", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument(
        "--method", choices=("loopmap", "faster"), required=True
    )
    parser.add_argument("--scene", required=True)
    trace(parser.parse_args())
