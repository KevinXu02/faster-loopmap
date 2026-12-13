"""Validate and pool the adaptive attention ablation, one row per scene."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from .components import HEAD_MIX, POOL_SWEEP
from .scale import cohort

BASE = "oneshot"
METHODS = (BASE, *HEAD_MIX)
MEASURES = ("first_s", "passes", "auc3", "depth_pct")


def load_scene(source, scene, reference, views=64, *, methods=METHODS):
    rows = {
        method: json.loads((source / scene / (method + ".json")).read_text())
        for method in methods
    }
    if len({r["job"] for r in rows.values()}) != 1:
        raise ValueError(f"Mixed allocations in {scene}")
    if sorted(r["order"] for r in rows.values()) != list(range(len(rows))):
        raise ValueError(f"Invalid order in {scene}")
    samples = {}
    for method, r in rows.items():
        if (
            r["scene"] != scene
            or r["views"] != views
            or r["rgb_sha256"] != reference["rgb_sha256"]
            or r["method"] != method
            or r["gpu"] != "NVIDIA H200"
            or not 3 <= r["passes"] <= 32
            or not 0 < r["first_s"] < math.inf
            or not 0 <= r["auc3"] <= 100
            or not 0 <= r["depth_pct"] < math.inf
        ):
            raise ValueError(f"Invalid run for {scene}/{method}")
        expected = [["_norm_rope", True]] * 2
        if method in ("hybrid-only", "focus-hybrid", "focus-pool", *POOL_SWEEP):
            expected += [["_mass_kernel", True]]
        if r["events"] != expected:
            raise ValueError(f"Unexpected Triton activity for {scene}/{method}")
        baseline = BASE if views == 64 else "fused"
        if (
            method == BASE
            and r["sha256"] != reference["methods"][baseline]["sha256"]
        ):
            raise ValueError(f"Different output for original path on {scene}")
        samples[method] = {
            k: r[k] for k in (*MEASURES, "averaged", "order", "sha256")
        }
    return dict(
        scene=scene, rgb_sha256=reference["rgb_sha256"], methods=samples
    )


def summarize(rows, *, methods=METHODS):
    means = {
        m: {k: fmean(s["methods"][m][k] for s in rows) for k in MEASURES}
        for m in methods
    }
    for method, avg in means.items():
        avg["speedup_vs_head"] = means[BASE]["first_s"] / avg["first_s"]
        avg["faster"] = sum(
            row["methods"][method]["first_s"] < row["methods"][BASE]["first_s"]
            for row in rows
        )
        avg["delta_auc3"] = avg["auc3"] - means[BASE]["auc3"]
        avg["delta_depth_pp"] = avg["depth_pct"] - means[BASE]["depth_pct"]
    return dict(count=len(rows), methods=means)


def build(source, components, long_source, scale):
    reference = {r["scene"]: r for r in components["samples"]}
    rows = [load_scene(source, scene, reference[scene]) for scene in cohort()]
    groups = {"all": summarize(rows)}
    for name in ("scannetppv2", "tav2_wb"):
        subset = [s for s in rows if s["scene"].startswith(name + "-")]
        groups[name] = summarize(subset)
    long_rows = [
        load_scene(long_source, pair["scene"], pair, 100)
        for pair in scale
        if pair["views"] == 100 and pair["scene"].startswith("tav2_wb-")
    ]
    long_scenes = [s for s in cohort() if s.startswith("tav2_wb-")]
    if sorted(r["scene"] for r in long_rows) != sorted(long_scenes):
        raise ValueError("Expected all TartanAir scenes at 100 views")
    return dict(
        protocol=dict(
            views=64,
            hardware="NVIDIA H200",
            camera_check_iterations_inclusive=[5, 31],
            timing=(
                "One fresh process per method. CPU RGB after model load "
                "through synchronized reconstruction. All Triton cache "
                "hits."
            ),
            accuracy=(
                "Local AUC@3 and camera-scale depth AbsRel in percent. "
                "Equal scene weights. Deltas are variant minus oneshot."
            ),
            schedule=(
                "Full first and last iterations, adaptive up to 32, "
                "stable camera averaging, fused kernels and one depth "
                "decode."
            ),
            comparison=(
                "Only the middle iterations differ. Speedup divides the "
                "original by-head mean time by each mean time."
            ),
        ),
        groups=groups,
        samples=rows,
        tartanair_100=dict(
            views=100, samples=long_rows, **summarize(long_rows)
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("long_source", type=Path)
    parser.add_argument(
        "--scale", type=Path, default=Path("results/scale-pairs.json")
    )
    parser.add_argument(
        "--components", type=Path, default=Path("results/components.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/head-mix.json")
    )
    args = parser.parse_args()
    report = build(
        args.source,
        json.loads(args.components.read_text()),
        args.long_source,
        json.loads(args.scale.read_text()),
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
