"""Compare shared and query-specific sets of 25 views on dense trajectories."""

import argparse
import hashlib
import json
import math
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .head_transfer import images_from_array

MIDDLE = (11, 12, 13, 15, 16)
BUDGET = 25
VIEWS = (64, 96)
FIELDS = ("diverse", "diverse_with_self", "nearest")


def choose(similarity, budget=BUDGET):
    """Farthest-first from view zero and two self-inclusive sets."""
    n = len(similarity)
    if not 1 <= budget < n:
        raise ValueError("Expected fewer anchors than views")
    near = similarity[0].clone()
    near[0] = torch.inf
    chosen = [torch.zeros(1, device=near.device, dtype=torch.long)]
    for _ in range(1, budget):
        j = near.argmin().view(1)
        chosen.append(j)
        near.scatter_(0, j, torch.inf)
        near = torch.maximum(near, similarity.index_select(0, j)[0])
    fixed = torch.cat(chosen).expand(n, -1)
    ids = torch.arange(n, device=near.device)
    same = fixed.clone()
    same[:, -1] = torch.where((fixed == ids[:, None]).any(1), fixed[:, -1], ids)
    # Include self, even for clips whose frames have identical descriptors.
    nearest = similarity.clone().fill_diagonal_(torch.inf).topk(budget).indices
    return torch.stack((fixed, same, nearest))


def hook(state, n, special, layer, attn, module, args, qkv):
    q, k, v = (
        qkv.unflatten(-1, (3, attn.num_heads, -1)).transpose(1, 3).unbind(2)
    )
    k = attn.k_norm(k).to(v.dtype)[0]
    q = attn.q_norm(q).to(v.dtype)[0] if layer else None
    tokens = k.shape[1] // n
    with torch.autocast(k.device.type, enabled=False):
        if layer == 0:
            patches = k.unflatten(1, (n, tokens))[:, :, special:]
            desc = F.normalize(
                patches.mean(2, dtype=torch.float32).transpose(0, 1).flatten(1)
            )
            state["ids"] = choose(desc @ desc.T)
            state["anchors"].append(state["ids"][0, 0])
            return
        samples = []
        view = torch.arange(n, device=k.device)
        for shift in (47, 321):
            idx = (
                view * tokens
                + special
                + (view * 173 + shift) % (tokens - special)
            )
            logits = q.index_select(1, idx).float() @ k.float().mT
            weights = (logits / math.sqrt(k.size(-1))).softmax(-1)
            mass = weights.mean(0).unflatten(-1, (n, tokens)).sum(-1)
            selected = mass.expand(3, -1, -1).gather(2, state["ids"])
            samples.append(selected.sum(2).mean(1))
            del logits, weights
        state["means"].append(torch.stack(samples).mean(0))


@torch.inference_mode()
def measure(mapper, images):
    agg = mapper.model.aggregator
    state = {"anchors": [], "means": []}
    with ExitStack() as stack:
        for layer in (0, *MIDDLE):
            attn = agg.inter_frame_blocks[layer].attn
            f = partial(
                hook, state, len(images), agg.patch_token_start, layer, attn
            )
            stack.enter_context(attn.qkv.register_forward_hook(f))
        result = mapper.loop(images, max_steps=4, adaptive_stopping=False)
    values = (
        torch.stack(state["means"])
        .reshape(4, len(MIDDLE), len(FIELDS))
        .cpu()
        .numpy()
    )
    anchors = torch.stack(state["anchors"]).tolist()
    if len(anchors) != 4 or any(len(set(v)) != BUDGET for v in anchors):
        raise ValueError("Duplicate anchors")
    return dict(
        measurements=values.tolist(), anchors=anchors, signals=result.signals
    )


def run(args):
    from loopmap import LoopMapper

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    sources = sorted(
        p
        for d in args.input
        for p in d.glob("*.npz")
        if not p.name.startswith("eth3d-")
    )
    if len(sources) != 83:
        raise ValueError(f"Expected 83 sources, found {len(sources)}")
    mapper = LoopMapper.from_checkpoint(args.checkpoint)
    args.output.mkdir(exist_ok=True, parents=True)
    for source in sources[args.index :: args.shards]:
        with np.load(source) as data:
            rgb = data["images"]
        for n in VIEWS:
            dest = args.output / f"{source.stem}-{n}.json"
            if dest.exists():
                continue
            images = images_from_array(rgb, n)
            ds, name = source.stem.split("-", 1)
            r = dict(
                dataset=ds,
                scene=name,
                views=n,
                rgb_sha256=hashlib.sha256(images.numpy()).hexdigest(),
                **measure(mapper, images),
            )
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(r, allow_nan=False) + "\n")
            tmp.replace(dest)
            print(
                ds, name, n, np.mean(r["measurements"], axis=(0, 1)), flush=True
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    opts = p.parse_args()
    if not 0 <= opts.index < opts.shards:
        p.error("Invalid shard")
    run(opts)
