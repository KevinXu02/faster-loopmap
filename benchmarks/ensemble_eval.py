"""Evaluate a single fixed camera policy or the adaptive upstream baseline."""

import hashlib
import json
from pathlib import Path

from faster_loopmap.ensemble import reconstruct_ensemble
from faster_loopmap.ensemble.window import WINDOWS

from . import evaluate

POLICIES = (
    "adaptive",
    "last",
    *WINDOWS,
    "adaptive-stable",
    "adaptive-fused",
    "adaptive-gate",
    "adaptive-gate-last",
)


def predict(mapper, images, *, method, max_steps):
    if method in ("last", "adaptive"):
        return mapper.loop(
            images,
            max_steps=max_steps,
            adaptive_stopping=None if method == "adaptive" else False,
        )
    if method.startswith("adaptive-"):
        return reconstruct_ensemble(
            mapper,
            images,
            steps=max_steps,
            adaptive=True,
            window="last" if method == "adaptive-gate-last" else "stable",
            fused=method == "adaptive-fused",
            early_exit=method in ("adaptive-gate", "adaptive-gate-last"),
        )
    return reconstruct_ensemble(mapper, images, steps=max_steps, window=method)


def main():
    # Use the identical upstream dataloader, adapter and scoring code.
    run = evaluate.run

    def evaluate_policy(args):
        if args.check_reference or args.method not in POLICIES:
            raise ValueError("Provide --checkpoint and --method")
        run(args)
        path = args.output / "run.json"
        meta = json.loads(path.read_text())
        meta["adaptive"] = args.method.startswith("adaptive")
        package = Path(__file__).resolve().parents[1] / "faster_loopmap"
        meta["ensemble_sha256"] = hashlib.sha256(
            Path(__file__).read_bytes()
            + b"".join(
                p.read_bytes()
                for p in sorted((package / "ensemble").glob("*.py"))
            )
        ).hexdigest()
        path.write_text(json.dumps(meta, indent=2) + "\n")

    evaluate.run = evaluate_policy
    evaluate.METHODS = POLICIES
    evaluate.reconstruct = predict
    evaluate.main()


if __name__ == "__main__":
    main()
