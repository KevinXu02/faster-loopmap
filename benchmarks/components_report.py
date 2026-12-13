"""Audit first-inference comparisons and generate compact, paired means."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean

from .components import ADAPTIVE, FIXED, KERNELS, METHODS, SEARCH, SOLVERS
from .scale import cohort

# Each table is an independent comparison. Always recompute ratios from times.
TABLES = {
    "loop": ("dense4", "last8", "adaptive"),
    "selection": ("dense4", "shared", "near", "merge"),
    "sampling": ("fused4", "unprotected", "unweighted", "head"),
    "hybrid": ("fused4", "hybrid", "finish"),
    "fusion": ("flash4", "fused4"),
    "cameras": ("last8", "all8", "stable8"),
    "stopping": ("adaptive", "last", "stable"),
    "solvers": SOLVERS,
    "together": ("adaptive", "stable", "native", "oneshot"),
    "startup": ("stack", "oneshot"),
}


def validate(row, method, pair, *, short_control=False):
    if (
        row["method"] != method
        or row["gpu"] != "NVIDIA H200"
        or row["scene"] != pair["scene"]
        or row["rgb_sha256"] != pair["rgb_sha256"]
        or row["views"] != 64
        or not 0 < row["first_s"] < math.inf
        or not 0 <= row["auc3"] <= 100
        or not 0 <= row["depth_pct"] < math.inf
    ):
        raise ValueError(
            f"Invalid input or output for {method} on {pair['scene']}"
        )
    fixed = method in FIXED + SEARCH or method.endswith("+full")
    if fixed and row["passes"] != (8 if method.endswith("8") else 4):
        raise ValueError("Pass count changed in fixed-budget experiment")
    limit = 32 if method in ADAPTIVE or method == "late" else 8
    if not 1 <= row["passes"] <= limit:
        raise ValueError("Invalid number of passes")
    events = row["events"]
    if bool(events) != (method in KERNELS) or not all(hit for _, hit in events):
        raise ValueError("Unexpected cache state")
    if method in ("adaptive", "oneshot") and not short_control:
        old = pair["methods"]["adaptive" if method == "adaptive" else "fused"]
        if row["sha256"] != old["sha256"] or row["passes"] != old["passes"]:
            raise ValueError(f"{method} differs from original scaling study")


def read_scene(source, pair):
    scene = pair["scene"]
    methods = {}
    jobs = set()
    for name in METHODS:
        row = json.loads((source / scene / (name + ".json")).read_text())
        validate(row, name, pair)
        jobs.add(row.get("job"))
        methods[name] = {
            k: v
            for k, v in row.items()
            if k not in ("scene", "method", "views", "rgb_sha256", "job", "gpu")
        }
    if len(jobs) != 1:
        raise ValueError(f"Methods were not run in one allocation on {scene}")
    if sorted(r["order"] for r in methods.values()) != list(
        range(len(METHODS))
    ):
        raise ValueError("Unexpected method order")
    for policy in (("last", "stable"), ("last8", "all8", "stable8")):
        if (
            len(
                {
                    (methods[m]["passes"], methods[m]["depth_sha256"])
                    for m in policy
                }
            )
            != 1
        ):
            raise ValueError(
                f"Depth predictions or stopping differ for {policy} on {scene}"
            )
    return dict(scene=scene, rgb_sha256=pair["rgb_sha256"], methods=methods)


def means(rows):
    stats = {}
    for method in METHODS:
        trials = [r["methods"][method] for r in rows]
        stats[method] = {
            k: fmean(t[k] for t in trials)
            for k in ("first_s", "passes", "auc3", "depth_pct", "averaged")
        }
    return dict(n=len(rows), methods=stats)


def build(source, pairs):
    selected = [r for r in pairs if r["views"] == 64]
    if sorted(r["scene"] for r in selected) != sorted(cohort()):
        raise ValueError("Unpaired scene sample")
    rows = [read_scene(source, pair) for pair in selected]
    count = Counter(r["scene"].split("-", 1)[0] for r in rows)
    if count != {"scannetppv2": 30, "tav2_wb": 5}:
        raise ValueError("Unmatched datasets")
    groups = {"all": means(rows)}
    for dataset in sorted(count):
        groups[dataset] = means(
            [r for r in rows if r["scene"].startswith(dataset + "-")]
        )
    return dict(
        protocol=dict(
            views=64,
            gpu="NVIDIA H200",
            inputs=(
                "Same ordered RGB tensors as the 64-view slice of scale-"
                "pairs.json."
            ),
            inference=(
                "One process per method. CPU RGB through synchronized GPU "
                "cameras, depth and points after model load. Persistent "
                "kernel cache."
            ),
            accuracy=(
                "Local AUC@3 and camera-scale depth AbsRel, both percent. "
                "Each sequence has equal weight."
            ),
            fixed_four=[m for m in FIXED + SEARCH if not m.endswith("8")],
            fixed_eight=[m for m in FIXED if m.endswith("8")],
            adaptive_eight=SOLVERS,
            adaptive_32=ADAPTIVE,
            camera_check_iterations_inclusive=[5, 31],
        ),
        tables=TABLES,
        groups=groups,
        samples=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument(
        "--pairs", type=Path, default=Path("results/scale-pairs.json")
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = build(args.source, json.loads(args.pairs.read_text()))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
