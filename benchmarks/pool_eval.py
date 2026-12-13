"""Run the early-pooling variants through the upstream MapAnything scorer."""

import hashlib
from pathlib import Path

METHODS = ("pool4", "focus-pool", "pool7-exact")
SETS = 2


def tasks():
    from .sweep import scenes

    names = [s for s in scenes() if s.startswith("tav2_wb/")]
    for start in range(0, 10, SETS):
        for name in names:
            for method in METHODS:
                yield method, name, start


def source_digest():
    folder = Path(__file__).parent
    return hashlib.sha256(
        (folder / "head_mix.py").read_bytes() + Path(__file__).read_bytes()
    ).hexdigest()


def main():
    import json
    from unittest.mock import patch

    from . import evaluate, head_mix

    def predict(mapper, images, *, method, max_steps):
        if method not in METHODS or max_steps != 32:
            raise ValueError("Expected an early-pooling variant at 32 steps")
        return head_mix.predict(mapper, images, method)

    run = evaluate.run

    def measure(args):
        if args.check_reference or args.views != 100:
            raise ValueError("Expected 100-view inference")
        digest = source_digest()
        run(args)
        path = args.output / "run.json"
        meta = json.loads(path.read_text())
        meta["pool_sha256"] = digest
        path.write_text(json.dumps(meta, indent=2) + "\n")

    with (
        patch.object(evaluate, "METHODS", METHODS),
        patch.object(evaluate, "run", measure),
        patch.object(evaluate, "reconstruct", predict),
        patch.object(evaluate.LoopMapAdapter, "hash_rgb", True),
    ):
        evaluate.main()


if __name__ == "__main__":
    main()
