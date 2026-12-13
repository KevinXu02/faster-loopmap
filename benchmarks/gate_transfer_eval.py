"""Run one matched 64-view policy shard using MapAnything's dense evaluator."""

import argparse
import hashlib
import json
from pathlib import Path

from .sweep import scenes

METHODS = ("adaptive", "adaptive-gate-last", "adaptive-gate", "oneshot")
DATASETS = ("scannetppv2", "tav2_wb")
SHARDS = 6


def cohort():
    selected = [s for s in scenes() if s.split("/")[0] in DATASETS]
    if len(selected) != 35:
        raise ValueError("Expected all 30 ScanNet++ v2 and 5 TartanAir scenes")
    return selected


def digest(x):
    return hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()


def run(args):
    from . import ensemble_eval, evaluate, stack_eval

    predict = (
        stack_eval.predict
        if args.method == "oneshot"
        else ensemble_eval.predict
    )
    hashes = []

    def audited(mapper, images, *, method, max_steps):
        # Quality only. Hash transfers are intentionally included in this
        # adapter call, so its timings are excluded from the report.
        rgb = digest(images)
        result = predict(mapper, images, method=method, max_steps=max_steps)
        hashes.append(dict(rgb=rgb, depth=digest(result.primary.depth)))
        return result

    args.output = args.output / str(args.index) / args.method
    args.steps, args.views = 32, 64
    args.sets_per_scene, args.seed_offset = 1, 0
    args.scenes = cohort()[args.index :: SHARDS]
    args.check_reference, args.datasets = False, None
    package = Path(__file__).resolve().parents[1] / "faster_loopmap"
    sources = [
        Path(__file__),
        Path(ensemble_eval.__file__),
        Path(stack_eval.__file__),
        *sorted((package / "ensemble").glob("*.py")),
        *sorted((package / "stack").glob("*.py")),
    ]
    sha = hashlib.sha256(b"".join(p.read_bytes() for p in sources))
    evaluate.reconstruct = audited
    evaluate.run(args)
    if len(hashes) != len(args.scenes):
        raise ValueError("Missing predictions")
    audit = dict(gate_transfer_sha256=sha.hexdigest(), hashes=hashes)
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "data-root", "checkpoint"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument(
        "--index", type=int, choices=range(SHARDS), required=True
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--method", choices=METHODS, required=True)
    run(parser.parse_args())
