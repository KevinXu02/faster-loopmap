"""Validate fresh-process pairs and summarize latency, quality and tail risk."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from . import METHODS


def ratio(pairs):
    if not pairs:
        return None
    return sum(a["first_s"] for a, _ in pairs) / sum(
        b["first_s"] for _, b in pairs
    )


def summarize(rows, *, expected=None):
    by_scene = {}
    for row in rows:
        group = by_scene.setdefault(row["scene"], {})
        method = row["method"]
        if method in group:
            raise ValueError("Duplicate scene and method")
        if not row["events"] or not all(hit for _, hit in row["events"]):
            raise ValueError("Triton cache miss in timed process")
        if any(name == "_mass_kernel" for name, _ in row["events"]):
            raise ValueError("Unexpected early pooling in by-head comparison")
        if not 3 <= row["iterations"] <= row["max_steps"] <= 32:
            raise ValueError("Invalid iteration count")
        if (
            not all(
                math.isfinite(row[k]) for k in ("first_s", "auc3", "depth_pct")
            )
            or row["first_s"] <= 0
        ):
            raise ValueError("Invalid measurement")
        group[method] = row
    if expected is not None and len(by_scene) != expected:
        raise ValueError(f"Expected {expected} scenes, got {len(by_scene)}")
    methods = {r["method"] for r in rows}
    if "current" not in methods or any(
        set(group) != methods for group in by_scene.values()
    ):
        raise ValueError("Missing paired measurement")
    if (
        len({(r["gpu"], r["torch"], r["views"], r["max_steps"]) for r in rows})
        != 1
    ):
        raise ValueError("Mixed protocols")
    for group in by_scene.values():
        if len({r["input_sha256"] for r in group.values()}) != 1:
            raise ValueError("Input mismatch")
        reference = group["current"]
        for method in methods & {"add", "packed", "packed-add"}:
            sample = group[method]
            if any(
                reference[k] != sample[k]
                for k in ("output_sha256", "iterations", "auc3", "depth_pct")
            ):
                raise ValueError(
                    f"{method} changed outputs for {reference['scene']}"
                )
    summary = {}
    for method in sorted(methods):
        pairs = [(s["current"], s[method]) for s in by_scene.values()]
        seconds = mean(b["first_s"] for _, b in pairs)
        delta_auc = [b["auc3"] - a["auc3"] for a, b in pairs]
        delta_depth = [b["depth_pct"] - a["depth_pct"] for a, b in pairs]
        same_steps = [
            (a, b) for a, b in pairs if a["iterations"] == b["iterations"]
        ]
        longest = [
            (a, b) for a, b in same_steps if a["iterations"] == a["max_steps"]
        ]
        summary[method] = dict(
            equal_step_speedup=ratio(same_steps),
            both_at_cap=len(longest),
            both_at_cap_speedup=ratio(longest),
            first_s=seconds,
            speedup=mean(a["first_s"] for a, _ in pairs) / seconds,
            median_speedup=median(
                a["first_s"] / b["first_s"] for a, b in pairs
            ),
            wins=sum(b["first_s"] < a["first_s"] for a, b in pairs),
            iterations=mean(b["iterations"] for _, b in pairs),
            changed_iterations=sum(
                a["iterations"] != b["iterations"] for a, b in pairs
            ),
            auc3=mean(b["auc3"] for _, b in pairs),
            delta_auc3_points=mean(delta_auc),
            worst_delta_auc3_points=min(delta_auc),
            depth_abs_rel_pct=mean(b["depth_pct"] for _, b in pairs),
            delta_depth_pp=mean(delta_depth),
            worst_delta_depth_pp=max(delta_depth),
            peak_gb=max(b["peak_gb"] for _, b in pairs),
            same_output=sum(
                a["output_sha256"] == b["output_sha256"] for a, b in pairs
            ),
        )
    return dict(
        scenes=len(by_scene),
        gpu=rows[0]["gpu"],
        views=rows[0]["views"],
        max_steps=rows[0]["max_steps"],
        summary=summary,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--scenes", type=int, required=True)
    p.add_argument("--methods", nargs="+", choices=METHODS, required=True)
    args = p.parse_args()
    groups = []
    for folder in args.folders:
        rows = [
            json.loads(path.read_text())
            for path in sorted(folder.glob("*/*.json"))
            if path.stem in args.methods
        ]
        if {r["method"] for r in rows} != set(args.methods):
            raise ValueError("Missing requested methods")
        groups.append(dict(**summarize(rows, expected=args.scenes), rows=rows))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(
            dict(
                timing=(
                    "Seconds from a loaded model and CPU images to "
                    "synchronized cameras, depth and point cloud. One "
                    "call per fresh process. Includes optional attention "
                    "imports. Custom Triton kernels use the disk cache."
                ),
                speedup=(
                    "Mean current seconds divided by mean candidate "
                    "seconds within each group. Current uses dense "
                    "first and last iterations with by-head sampling "
                    "in between (d43a795)."
                ),
                quality=(
                    "AUC@3 points and depth AbsRel percentage points, "
                    "candidate minus current. Positive AUC and negative "
                    "depth deltas are improvements."
                ),
                groups=groups,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
