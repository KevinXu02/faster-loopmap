"""Pair the camera runs and summarize both macro and per-scene effects."""

import argparse
import json
from pathlib import Path
from statistics import fmean

from .report import METRICS, identifiers, load, read_run, summarize
from .sweep import scenes

HARD = (
    "scannetppv2/725b8f0cba",
    "tav2_wb/OldScandinavia",
    "tav2_wb/Supermarket",
)


def compare(root, hard=False, extra=()):
    n, repeats = (64, 4) if hard else (16, 2)
    keys = HARD if hard else scenes()
    policies = ["adaptive-32", "last-8", "all-8", "last3-8", "stable-8"]
    if hard:
        policies += ["last-32", "all-32", "last3-32", "stable-32"]
    else:
        policies += ["last-5", "all-5"]
    policies.extend(extra)
    reference = None
    results = {}
    for label in policies:
        method, k = label.rsplit("-", 1)
        folder = root / label
        details, rows, values = read_run(
            folder,
            n,
            keys,
            repeats,
            method,
            int(k),
            method.startswith("adaptive"),
        )
        pair = details, identifiers(rows)
        if reference is None:
            reference = pair
        if pair != reference:
            raise ValueError(f"Mismatched cameras or environments at {label}")
        stats = summarize([(rows, values)], n)
        stats["ensemble_sha256"] = load(folder / "run.json")["ensemble_sha256"]
        if hard:
            stats["per_scene"] = {}
            for key in keys:
                dataset, scene = key.split("/")
                raw = load(
                    folder / "raw" / f"{dataset}_per_scene_results.json"
                )[scene]
                stats["per_scene"][key] = {m: fmean(raw[m]) for m in METRICS}
        results[label] = stats
        stats["speedup"] = results["adaptive-32"]["seconds"] / stats["seconds"]
    return {
        "metadata": reference[0],
        "views": n,
        "sets_per_scene": repeats,
        "policies": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hard", action="store_true")
    parser.add_argument("--extra", nargs="*", default=[])
    args = parser.parse_args()
    report = compare(args.root, args.hard, args.extra)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
