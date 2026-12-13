"""Probe the fixed Berlin head mask on dense LoopMap trajectories.

A query's oracle ranks contiguous blocks of 128 patch keys by their actual
attention mass. It retains ceil(20% of blocks), plus all special tokens.
The score conditions on patch-key mass *after* averaging queries and passes.
"""

import argparse
import hashlib
import json
import math
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import numpy as np
import torch

from faster_loopmap.head import _PROTECT

VIEWS = (16, 32, 64, 96)
LAYERS = (0, 1, 3, 4, 5, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 19, 21, 22, 23)
BLOCK = 128
SAMPLES = 4
STEPS = 4
HEADS = 16
THRESHOLD = 0.65
SEED = 424
FIXED = frozenset((i, h) for i, heads in _PROTECT.items() for h in heads)


def sample_ids(frames, per_frame):
    """Reuse the same stratified CPU draws for every layer and pass."""
    if per_frame % SAMPLES:
        raise ValueError("Incomplete query strata")
    rng = torch.Generator().manual_seed(SEED)
    stride = per_frame // SAMPLES
    bins = torch.arange(frames * SAMPLES)
    return bins * stride + torch.randint(stride, (len(bins),), generator=rng)


def pack(x, frames, special):
    """Frame-major patch keys first, then all special tokens."""
    tiled = x.unflatten(2, (frames, -1))
    patches = tiled[:, :, :, special:].flatten(2, 3)
    anchors = tiled[:, :, :, :special].flatten(2, 3)
    return torch.cat((patches, anchors), dim=2)


def summarize(q, k, frames, special, samples):
    """Sample patch queries, computing their exact softmax against all keys."""
    b, h, n, d = q.shape
    patches = n - special * frames
    if b != 1 or n % frames or patches % BLOCK or patches < BLOCK:
        raise ValueError("Expected one sequence with complete 128-patch blocks")
    blocks = patches // BLOCK
    top = math.ceil(20 * blocks / 100)
    q, k = (pack(x, frames, special) for x in (q, k))
    records = []
    for ids in samples.split(64):
        x = q.index_select(2, ids)
        if x.is_cuda and x.dtype in (torch.float16, torch.bfloat16):
            logits = torch.bmm(
                x.flatten(0, 1), k.flatten(0, 1).mT, out_dtype=torch.float32
            ).unsqueeze(0)
        else:
            logits = x.float() @ k.float().mT
        prob = logits.mul_(d**-0.5).softmax(-1)
        del logits
        anchors = prob[..., patches:].sum(-1)
        mass = prob[..., :patches].unflatten(-1, (blocks, BLOCK)).sum(-1)
        oracle = mass.sort(descending=True).values.cumsum(-1)[..., top - 1]
        # Keep the original 22-column reduction layout. Small changes in
        # FP32 summation can matter if almost all mass sits on special keys.
        record = anchors.new_zeros(b, h, len(ids), 22)
        record[..., 0] = anchors
        record[..., 18] = oracle + anchors
        records.append(record)
    means = torch.cat(records, dim=2)[0].mean(1)
    return means[:, (0, 18)]


def concentration(means):
    """Reduce the original FP32 per-pass means in FP64, as in calibration."""
    averaged = np.asarray(means, dtype=np.float64).mean(axis=0)
    special, oracle = averaged[..., 0], averaged[..., 1]
    if not np.all(special < 1):
        raise ValueError("Conditional patch mass is undefined")
    return (oracle - special) / (1 - special)


def selected(scores):
    return {
        (LAYERS[i], h)
        for i, row in enumerate(scores)
        for h, value in enumerate(row)
        if value > THRESHOLD
    }


def probe(rows, frames, special, samples, attention, module, inputs, qkv):
    q, k, v = (
        qkv.unflatten(-1, (3, attention.num_heads, -1))
        .transpose(1, 3)
        .unbind(2)
    )
    q = attention.q_norm(q).to(v.dtype)
    k = attention.k_norm(k).to(v.dtype)
    with torch.autocast(q.device.type, enabled=False):
        rows.append(summarize(q, k, frames, special, samples))


@torch.inference_mode()
def measure(mapper, images):
    """Observe the dense global QKV projections without changing inference."""
    agg = mapper.model.aggregator
    frames = len(images)
    patches = math.prod(n // mapper.model.patch_size for n in images.shape[-2:])
    ids = sample_ids(frames, patches).to(mapper.device)
    rows = {}
    with ExitStack() as stack:
        for i, block in enumerate(agg.inter_frame_blocks):
            if agg.inter_frame_attention_types[i] != "global":
                continue
            rows[i] = []
            hook = partial(
                probe,
                rows[i],
                frames,
                agg.patch_token_start,
                ids,
                block.attn,
            )
            stack.enter_context(block.attn.qkv.register_forward_hook(hook))
        result = mapper.loop(images, max_steps=STEPS, adaptive_stopping=False)
    if tuple(rows) != LAYERS or result.executed_steps != STEPS:
        raise ValueError("Unexpected model configuration")
    means = torch.stack([torch.stack(r) for r in rows.values()], dim=1)
    if means.shape != (STEPS, len(LAYERS), HEADS, 2):
        raise ValueError("Incomplete global attention probe")
    means = means.cpu().numpy()
    scores = concentration(means)
    return dict(
        per_pass=means.tolist(),
        scores=scores.tolist(),
        patches_per_frame=patches,
        blocks=frames * patches // BLOCK,
        queries_per_layer_pass=len(ids),
        signals=result.signals,
    )


def selection(size, n):
    if not 0 < n <= size:
        raise ValueError("Cannot sample more views than provided")
    return np.rint(np.linspace(0, size - 1, n)).astype(int)


def images_from_array(rgb, n):
    data = np.ascontiguousarray(rgb[selection(len(rgb), n)])
    if data.dtype == np.uint8:
        data = data.astype(np.float32) / 255.0
    if (
        data.ndim != 4
        or data.shape[1] != 3
        or data.dtype != np.float32
        or not np.isfinite(data).all()
        or data.min() < 0
        or data.max() > 1
    ):
        raise ValueError("Expected VCHW RGB in uint8 or float32 [0,1]")
    return torch.from_numpy(data)


def sources(args):
    if args.berlin_root:
        from .rooms import load_smerf

        yield (
            "berlin",
            "living_room",
            load_smerf(args.berlin_root, "living_room", 96)["images"].numpy(),
        )
        return
    paths = sorted(args.input.glob("*.npz"))
    if not paths:
        raise ValueError("Missing input NPZ files")
    for path in paths[args.index :: args.shards]:
        dataset, sep, scene = path.stem.partition("-")
        if not (dataset and sep and scene):
            raise ValueError("Use <dataset>-<scene>.npz")
        with np.load(path, allow_pickle=False) as data:
            yield dataset, scene, data["images"]


def run(args):
    from loopmap import LoopMapper

    if not 0 <= args.index < args.shards:
        raise ValueError("Invalid shard")
    if len(FIXED) != 55:
        raise ValueError("Expected the original 55 protected heads")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    mapper = LoopMapper.from_checkpoint(args.checkpoint)
    with args.checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.mkdir(exist_ok=True, parents=True)
    for dataset, scene, rgb in sources(args):
        for n in args.views:
            if n > len(rgb):
                continue
            dest = args.output / f"{dataset}-{scene}-{n}.json"
            images = images_from_array(rgb, n)
            metadata = dict(
                dataset=dataset,
                scene=scene,
                views=n,
                source_views=len(rgb),
                resolution=list(images.shape[-2:]),
                rgb_sha256=hashlib.sha256(images.numpy().tobytes()).hexdigest(),
                checkpoint_sha256=digest,
                torch=torch.__version__,
                gpu=torch.cuda.get_device_name(),
                layers=LAYERS,
                block=BLOCK,
                seed=SEED,
                passes=STEPS,
                threshold=THRESHOLD,
            )
            record = dict(**metadata, **measure(mapper, images))
            picked = selected(record["scores"])
            print(
                dataset, scene, n, len(picked), len(picked & FIXED), flush=True
            )
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, allow_nan=False) + "\n")
            tmp.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    launch = sub.add_parser("run")
    source = launch.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--berlin-root", type=Path)
    launch.add_argument("--checkpoint", type=Path, required=True)
    launch.add_argument("--output", type=Path, required=True)
    launch.add_argument(
        "--views", nargs="+", type=int, choices=VIEWS, default=VIEWS
    )
    launch.add_argument("--index", type=int, default=0)
    launch.add_argument("--shards", type=int, default=1)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
