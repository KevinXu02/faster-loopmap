"""Time mass-corrected attention on compact keys, after the gather."""

import argparse
import json
import math
import statistics
import time
from functools import partial

import torch
from torch.nn.attention.flex_attention import flex_attention

from faster_loopmap.head import _combine


def trial(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    output = fn()
    torch.cuda.synchronize()
    cold = time.perf_counter() - t
    for _ in range(2):
        fn()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
    for event in events:
        event.record()
        fn()
    torch.cuda.synchronize()
    ms = statistics.median(
        a.elapsed_time(b) for a, b in zip(events[:-1], events[1:], strict=True)
    )
    return output, cold, ms


def flex(options):
    def apply(q, k, v, bias):
        def modify(score, b, h, q_idx, kv_idx):
            return score + bias[kv_idx]

        return flex_attention(q, k, v, score_mod=modify, kernel_options=options)

    return torch.compile(apply, dynamic=True, fullgraph=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["TRITON"], default="TRITON")
    p.add_argument("--tile", type=int, nargs=2)
    p.add_argument("--prescale", action="store_true")
    args = p.parse_args()
    torch.manual_seed(72)
    options = {"BACKEND": "TRITON"}
    if args.tile:
        options.update(BLOCK_M=args.tile[0], BLOCK_N=args.tile[1])
    if args.prescale:
        options.update(PRESCALE_QK=True)
    fn = flex(options)
    for views, pixels, heads in [
        (64, 672, 16),
        (64, 672, 6),
        (100, 1024, 16),
        (100, 1024, 6),
        (32, 672, 16),
    ]:
        special = views * 17
        n = pixels * views
        count = special + n // 8
        q = torch.randn(1, heads, n, 64, device="cuda", dtype=torch.bfloat16)
        k, v = torch.randn(
            2, 1, heads, count, 64, device="cuda", dtype=torch.bfloat16
        )
        bias = torch.zeros(count, device="cuda")
        bias[special:] = math.log(8)
        ref, initial, base = trial(partial(_combine, q, k, v, special, 8))
        inputs = (q, k, v, bias)
        out, cold, ms = trial(partial(fn, *inputs))
        err = float((out.float() - ref.float()).norm() / ref.float().norm())
        row = dict(
            options=options,
            views=views,
            patches=pixels,
            heads=heads,
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            flash_first_s=initial,
            flash_ms=base,
            first_s=cold,
            ms=ms,
            speedup=base / ms,
            relative_l2=err,
        )
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
