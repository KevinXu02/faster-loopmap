"""Compare one-scene adaptive runs to the same cameras in a multi-scene run."""

import argparse
import json
from pathlib import Path
from statistics import fmean

from .ensemble_report import HARD
from .report import METRICS, identifiers, load, read_run, summarize


def merge(baseline, shards):
    reference, rows, values = read_run(
        baseline / "adaptive-32", 64, HARD, 4, "adaptive", 32
    )
    parts = [
        ([r for r in rows if r["scene"] == key.split("/")[1]], {})
        for key in HARD
    ]
    # Use the first group per scene as a warmup for every policy.
    parts[0] = (parts[0][0], values)
    scores = {"adaptive": summarize(parts, 64)}
    for method in ("adaptive-stable", "adaptive-fused"):
        runs, by_scene, hashes = [], {}, set()
        for i, key in enumerate(HARD):
            folder = shards / str(i) / (method + "-32")
            meta, items, values = read_run(folder, 64, [key], 4, method, 32)
            if meta != reference or identifiers(items) != identifiers(
                parts[i][0]
            ):
                raise ValueError(f"Unmatched inputs at {folder}")
            if method == "adaptive-stable" and [r["passes"] for r in items] != [
                r["passes"] for r in parts[i][0]
            ]:
                raise ValueError(f"Changed latent stopping times at {folder}")
            hashes.add(load(folder / "run.json")["ensemble_sha256"])
            runs.append((items, values))
            by_scene[key] = {
                m: fmean(next(iter(values.values()))[m]) for m in METRICS
            }
        if len(hashes) != 1:
            raise ValueError("Different ensemble code across shards")
        data = summarize(runs, 64)
        data["ensemble_sha256"] = hashes.pop()
        data["per_scene"] = by_scene
        scores[method] = data
    for v in scores.values():
        v["speedup"] = scores["adaptive"]["seconds"] / v["seconds"]
    return dict(metadata=reference, policies=scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "shards", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    stats = merge(args.baseline, args.shards)
    args.output.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
