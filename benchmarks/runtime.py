"""Run the upstream synthetic memory benchmark with fixed-pass operators.

Like loopmap-benchmark-memory, use CPU inputs, two warmup views and TF32.
The early-stop heuristic is disabled for all three methods. The hybrid
method still dedicates its last iteration to full attention.
"""

import argparse
import sys
from unittest.mock import patch

import torch
from loopmap import LoopMapper
from loopmap.cli import benchmark_memory

from faster_loopmap.attention import accelerate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy", choices=("dense", "head", "hybrid"), required=True
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--frames", type=int, nargs="+", required=True)
    args = parser.parse_args()
    original = LoopMapper.loop

    def fixed(mapper, images, *, max_steps, adaptive_stopping):
        assert adaptive_stopping is False
        if args.policy == "head":
            with accelerate(mapper, images, "head"):
                return original(
                    mapper, images, max_steps=max_steps, adaptive_stopping=False
                )
        # Let the upstream loop and decoder account for exactly four passes.
        model = mapper.model
        forward = model.refine_latent_once
        position = 0

        def step(*params, **opts):
            nonlocal position
            position += 1
            policy = "dense" if position == max_steps else "hybrid"
            with accelerate(mapper, images, policy):
                return forward(*params, **opts)

        with patch.object(model, "refine_latent_once", step):
            result = original(
                mapper, images, max_steps=max_steps, adaptive_stopping=False
            )
            if position != max_steps:
                raise RuntimeError("Upstream refinement hook changed")
            return result

    torch.manual_seed(0)
    argv = [
        "loopmap-benchmark-memory",
        "--checkpoint",
        args.checkpoint,
        "--tf32",
        "--frames",
        *map(str, args.frames),
    ]
    with patch.object(sys, "argv", argv):
        if args.policy == "dense":
            benchmark_memory.main()
        else:
            with patch.object(LoopMapper, "loop", fixed):
                benchmark_memory.main()


if __name__ == "__main__":
    main()
