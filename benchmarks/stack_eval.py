"""Run the combined acceleration policy via the original WAI adapter."""

import hashlib
import json
from pathlib import Path

from faster_loopmap.stack import reconstruct_oneshot, reconstruct_stack

from . import evaluate


def predict(mapper, images, *, method, max_steps):
    if method == "oneshot":
        return reconstruct_oneshot(mapper, images, max_steps=max_steps)
    if method != "stack":
        raise ValueError("Expected --method stack")
    return reconstruct_stack(mapper, images, max_steps=max_steps)


def main():
    run = evaluate.run
    package = Path(__file__).resolve().parents[1] / "faster_loopmap"
    files = [
        Path(__file__),
        *sorted((package / "ensemble").glob("*.py")),
        *sorted((package / "stack").glob("*.py")),
    ]
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()

    def evaluate_stack(args):
        if (
            args.check_reference
            or args.method not in ("stack", "oneshot")
            or args.steps < 3
        ):
            raise ValueError(
                "Use --checkpoint --method stack or oneshot, --steps >=3"
            )
        run(args)
        path = args.output / "run.json"
        meta = json.loads(path.read_text())
        meta["stack_sha256"] = digest
        path.write_text(json.dumps(meta, indent=2) + "\n")

    evaluate.run = evaluate_stack
    evaluate.METHODS = ("stack", "oneshot")
    evaluate.reconstruct = predict
    evaluate.main()


if __name__ == "__main__":
    main()
