"""Record dense LoopMap attention on selected frames from the teaser.

Each iteration has a Q/K archive and a separate maps archive. Every probability
uses every key in the sequence, even when the display shows only one photo.
"""

import argparse
import hashlib
import json
import math
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

VIEWS = 16
LAYER = 15
STEPS = (1, 2, 4, 8)
HEADS = (8, 5)
SPECIAL = 17
PATCH_SIZE = 16
BIN = 16
BLOCK = 128


def inputs(path, indices):
    with np.load(path) as data:
        source = data["rgb"]
    if (
        source.ndim != 4
        or source.shape[-1] != 3
        or source.dtype != np.uint8
        or len(indices) != VIEWS
        or any(type(i) is not int or not 0 <= i < len(source) for i in indices)
        or len(set(indices)) != VIEWS
    ):
        raise ValueError(f"Expected 16 distinct RGB frame indices for {path}")
    rgb = np.ascontiguousarray(source[indices])
    images = np.ascontiguousarray(rgb.transpose(0, 3, 1, 2), dtype=np.float32)
    images /= 255.0
    return rgb, torch.from_numpy(images)


def pool(weights, frames, special):
    """Reduce the last axis to camera, registers and raster-ordered bins."""
    tiled = weights.unflatten(-1, (frames, -1))
    camera = tiled[..., :1]
    registers = tiled[..., 1:special].amax(-1, keepdim=True)
    patches = tiled[..., special:].unflatten(-1, (-1, BIN)).amax(-1)
    return torch.cat((camera, registers, patches), -1).flatten(-2)


def weights(q, k):
    """Single query chunk, every head and every key. Average after softmax."""
    logits = torch.bmm(q, k.mT).mul_(q.shape[-1] ** -0.5)
    prob = logits.softmax(-1)
    return torch.stack((prob.mean(0), prob[HEADS[0]], prob[HEADS[1]]))


def details(first, frames, special):
    # The first photo supplies all patch queries. Retain the global
    # normalization for the displayed second photo and for every view sum.
    rows = first[:, special:].unflatten(-1, (frames, -1))
    pair = rows[:, :, 1, special:].contiguous()
    by_view = rows.sum(-1)
    anchors = rows[..., :special].sum((-1, -2))
    # Match head_transfer: flatten patches across images *after* removing
    # the special tokens. A 128-patch block can straddle a frame boundary.
    patches = rows[..., special:].flatten(-2)
    mass = patches.unflatten(-1, (-1, BLOCK)).sum(-1)
    top = math.ceil(mass.shape[-1] / 5)
    oracle = mass.topk(top, dim=-1).values.sum(-1)
    concentration = (oracle / mass.sum(-1)).clamp_max(1.0)
    return dict(
        pair=pair, by_view=by_view, special=anchors, top_mass=concentration
    )


@torch.inference_mode()
def attention_maps(q, k, frames=VIEWS, special=SPECIAL, chunk=128):
    """Compute FP32 probabilities without allocating the full square matrix."""
    heads, tokens, _ = q.shape
    per_view, extra = divmod(tokens, frames)
    patches = per_view - special
    if (
        q.shape != k.shape
        or heads <= max(HEADS)
        or frames < 2
        or extra
        or special < 2
        or patches <= 0
        or patches % BIN
        or frames * patches % BLOCK
        or chunk <= 0
    ):
        raise ValueError("Invalid attention grid or incomplete patch blocks")
    # Inference follows the normal model precision. Only this separate
    # probability calculation disables TF32 and autocast.
    tf32 = torch.backends.cuda.matmul.allow_tf32
    matrices, out = [], {}
    try:
        if q.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        with torch.autocast(device_type=q.device.type, enabled=False):
            q, k = q.float(), k.float()
            for i, query in enumerate(q.split(per_view, dim=1)):
                parts = [weights(part, k) for part in query.split(chunk, 1)]
                view = torch.cat(parts, dim=1)
                del parts
                if i == 0:
                    out = details(view, frames, special)
                cols = pool(view, frames, special)
                matrices.append(pool(cols.mT, 1, special).mT)
                del view
            out["matrix"] = torch.cat(matrices, dim=1)
    finally:
        if q.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = tf32
    return out


def norm_hook(records):
    """Observe the real LayerNorm output in SDPA's autocast input dtype."""

    def observe(module, args, output):
        if len(records) + 1 not in STEPS:
            records.append(None)
            return
        device = output.device.type
        dtype = (
            torch.get_autocast_dtype(device)
            if torch.is_autocast_enabled(device)
            else output.dtype
        )
        records.append(output[0].to(dtype).contiguous())

    return observe


@torch.inference_mode()
def observe(mapper, images):
    agg = mapper.model.aggregator
    layer = agg.inter_frame_blocks[LAYER].attn
    if (
        agg.inter_frame_attention_types[LAYER] != "global"
        or agg.patch_token_start != SPECIAL
        or mapper.model.patch_size != PATCH_SIZE
        or not layer.use_qk_norm
        or layer.training
    ):
        raise ValueError("Expected the original global attention layer")
    queries, keys = [], []
    with ExitStack() as stack:
        for norm, records in ((layer.q_norm, queries), (layer.k_norm, keys)):
            stack.enter_context(norm.register_forward_hook(norm_hook(records)))
        result = mapper.loop(
            images, max_steps=STEPS[-1], adaptive_stopping=False
        )
    if not len(queries) == len(keys) == result.executed_steps == STEPS[-1]:
        raise ValueError("Incomplete global attention capture")
    return {step: (queries[step - 1], keys[step - 1]) for step in STEPS}


def save(path, arrays):
    host = {k: v.float().cpu().numpy() for k, v in arrays.items()}
    if any(not np.isfinite(v).all() for v in host.values()):
        raise ValueError(f"Nonfinite values in {path}")
    if "by_view" in host:
        np.testing.assert_allclose(host["by_view"].sum(-1), 1, atol=2e-5)
        if any(v.min() < 0 or v.max() > 1.00002 for v in host.values()):
            raise ValueError(f"Invalid attention weights in {path}")
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, **host)
    temp.replace(path)


@torch.inference_mode()
def capture(mapper, args, scene, indices, digest):
    source = args.source / scene / "reference.npz"
    rgb, images = inputs(source, indices)
    hw = list(images.shape[-2:])
    grid = [n // PATCH_SIZE for n in hw]
    patches = math.prod(grid)
    if any(n % PATCH_SIZE for n in hw):
        raise ValueError("Expected whole image patches")
    dest = args.output / scene
    dest.mkdir(parents=True, exist_ok=True)
    print(scene, indices, grid, flush=True)
    recorded = observe(mapper, images)
    np.save(dest / "rgb.npy", rgb)
    for step, (q, k) in recorded.items():
        if q.shape != (16, VIEWS * (SPECIAL + patches), 64) or not q.is_cuda:
            raise ValueError(f"Unexpected GPU attention tensor {q.shape}")
        maps = attention_maps(q, k, chunk=args.chunk)
        save(dest / f"{step}.npz", dict(q=q, k=k))
        save(dest / f"{step}-maps.npz", maps)
        print(
            scene,
            step,
            "mean top mass",
            maps["top_mass"].mean(1).tolist(),
            "pair max",
            maps["pair"].amax((1, 2)).tolist(),
            flush=True,
        )
    info = dict(
        scene=scene,
        source=str(source),
        indices=indices,
        views=VIEWS,
        resolution_hw=hw,
        grid_hw=grid,
        patch_size=PATCH_SIZE,
        patches=patches,
        layer=LAYER,
        special=SPECIAL,
        steps=STEPS[-1],
        iterations=STEPS,
        adaptive_stopping=False,
        rope=False,
        heads=["mean", *HEADS],
        bin_size=BIN,
        bins_per_view=2 + patches // BIN,
        block_size=BLOCK,
        matrix="Max for camera, registers and each 16-patch bin on both axes.",
        pair="View 0 to view 1, patch keys only, no renormalization.",
        by_view="View 0 patch queries to each view including special tokens.",
        top_mass="Best ceil(20%) of patch blocks divided by all patch mass.",
        precision=(
            "Dense Q/K in SDPA input precision, FP32 logits and softmax "
            "before head averaging."
        ),
        rgb_sha256=hashlib.sha256(images.numpy()).hexdigest(),
        rgb_uint8_sha256=hashlib.sha256(rgb).hexdigest(),
        checkpoint_sha256=digest,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
    )
    temp = dest / "info.tmp"
    temp.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    temp.replace(dest / "info.json")


def main():
    from loopmap import LoopMapper

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--source", type=Path, default=Path("runs/teaser-oneshot"))
    p.add_argument("--output", type=Path, default=Path("runs/attention"))
    p.add_argument("--scene")
    p.add_argument("--chunk", type=int, default=128)
    args = p.parse_args()
    scenes = json.loads(args.manifest.read_text())
    if args.scene:
        scenes = {args.scene: scenes[args.scene]}
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    with args.checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    mapper = LoopMapper.from_checkpoint(args.checkpoint)
    for scene, indices in scenes.items():
        capture(mapper, args, scene, indices, digest)


if __name__ == "__main__":
    main()
