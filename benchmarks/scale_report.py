"""Validate the paired view-count sweep and export figures and raw timings."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np

from .scale import VIEWS, cohort, jobs


def point(n, rows):
    result = {"views": n, "scenes": len(rows)}
    for field, prefix in (("first_s", ""), ("total_s", "total_")):
        ref, fast = np.array(
            [
                [r["methods"][m][field] for r in rows]
                for m in ("adaptive", "fused")
            ],
            dtype=float,
        )
        result[prefix + "baseline_s"] = fmean(ref)
        result[prefix + "faster_s"] = fmean(fast)
        result[prefix + "speedup"] = fmean(ref) / fmean(fast)
        result[prefix + "wins"] = int(np.sum(ref > fast))
        result[prefix + "median_ratio"] = median(ref / fast)
        result[prefix + "mean_ratio"] = fmean(ref / fast)
    for key, m in (("baseline", "adaptive"), ("faster", "fused")):
        vals = [r["methods"][m] for r in rows]
        result[key + "_passes"] = fmean(r["passes"] for r in vals)
        result[key + "_auc3"] = fmean(r["quality"]["auc3_pct"] for r in vals)
        result[key + "_absrel_pct"] = 100 * fmean(
            r["quality"]["depth_abs_rel"] for r in vals
        )
    return result


def check(row, name, n, first, hw):
    if row["scene"] != name or row["views"] != n:
        raise ValueError(f"Wrong scene at {name}, {n}")
    expected = ["adaptive", "fused"] if first else ["fused", "adaptive"]
    if row["order"] != expected or list(row["methods"]) != expected:
        raise ValueError("Unexpected paired order")
    for method, r in row["methods"].items():
        if r["method"] != method or r["views"] != n or r["resolution"] != hw:
            raise ValueError(f"Wrong dimensions for {name}")
        if r["events"] != (
            [["_norm_rope", True]] * 2 if method == "fused" else []
        ):
            raise ValueError(f"Unexpected Triton event {name} {n}")
        if (
            not 1 <= r["passes"] <= 32
            or not 0 < r["first_s"] < r["total_s"] < math.inf
        ):
            raise ValueError("Bad timing or pass count")
        if not math.isclose(
            r["import_s"] + r["load_s"] + r["first_s"],
            r["total_s"],
            abs_tol=1e-6,
        ):
            raise ValueError("Inconsistent timer")
        if (
            not 0 <= r["quality"]["auc3_pct"] <= 100
            or not 0 <= r["quality"]["depth_abs_rel"] < math.inf
        ):
            raise ValueError("Bad local diagnostic")


def collect(source, inputs):
    rows = []
    ids = {}
    fingerprints = {}
    gpus = set()
    for name, n, first in jobs():
        r = json.loads((source / f"{name}-{n}.json").read_text())
        if name not in ids:
            with np.load(inputs / (name + ".npz")) as z:
                rgb = z["images"]
                ids[name] = (z["ids"], list(rgb.shape[-2:]))
                for size in VIEWS:
                    selected = rgb[
                        np.rint(np.linspace(0, 99, size)).astype(int)
                    ]
                    if selected.dtype == np.uint8:
                        selected = selected.astype(np.float32) / 255.0
                    fingerprints[name, size] = hashlib.sha256(
                        np.ascontiguousarray(selected)
                    ).hexdigest()
        names, hw = ids[name]
        ix = np.rint(np.linspace(0, 99, n)).astype(int)
        ordered = names[ix].tolist()
        if (
            len(set(ordered)) != n
            or fingerprints[name, n] != r["rgb_sha256"]
            or hashlib.sha256(json.dumps(ordered).encode()).hexdigest()
            != r["image_ids_sha256"]
        ):
            raise ValueError(f"Bad selection {name} {n}")
        check(r, name, n, first, hw)
        gpus.update(t["gpu"] for t in r["methods"].values())
        rows.append(r)
    if gpus != {"NVIDIA H200"}:
        raise ValueError(f"Mixed or unexpected devices {gpus}")
    if len(rows) != len(cohort()) * len(VIEWS) or len(
        set(r["rgb_sha256"] for r in rows)
    ) != len(rows):
        raise ValueError("Missing or duplicate records")
    return sorted(rows, key=lambda r: (r["views"], r["scene"]))


def group(rows):
    by_n = defaultdict(list)
    for row in rows:
        by_n[row["views"]].append(row)
    if not all(
        {r["scene"] for r in by_n[n]} == {r["scene"] for r in rows}
        for n in VIEWS
    ):
        raise ValueError("Different scenes across view counts")
    return {"points": [point(n, by_n[n]) for n in VIEWS]}


def report(rows):
    data = group(rows)
    data["protocol"] = {
        "baseline": "LoopMap adaptive",
        "faster": "Ours (fused)",
        "pass_cap": 32,
        "camera_check_iterations_inclusive": [5, 31],
        "views_per_scene": 100,
        "sampler_offset": 0,
        "timed_processes_per_method_per_input": 1,
        "cache": "Triton disk hits required",
        "speedup": "ratio of arithmetic mean times",
        "first_s": "CPU RGB to synchronized GPU cameras, depth and points",
        "total_s": "first_s plus process launch, imports and model loading",
        "quality": "Local pose AUC@3 and camera-scaled depth AbsRel",
    }
    total = {"pairs": len(rows), "scenes": len(cohort())}
    for field, prefix in (("first_s", ""), ("total_s", "total_")):
        ref, fast = (
            math.fsum(r["methods"][m][field] for r in rows)
            for m in ("adaptive", "fused")
        )
        total[prefix + "baseline_s"] = ref
        total[prefix + "faster_s"] = fast
        total[prefix + "speedup"] = ref / fast
        total[prefix + "wins"] = sum(p[prefix + "wins"] for p in data["points"])
    data["all_pairs"] = total
    data["datasets"] = {
        ds: group([r for r in rows if r["scene"].startswith(ds + "-")])
        for ds in ("scannetppv2", "tav2_wb")
    }
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--web", type=Path, default=Path("web"))
    args = parser.parse_args()
    rows = collect(args.source, args.inputs)
    data = report(rows)
    for name, value in (("scale", data), ("scale-pairs", rows)):
        (args.results / (name + ".json")).write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n"
        )
    payload = json.dumps(data, indent=2, allow_nan=False)
    (args.web / "scale-data.js").write_text(
        "const SCALING = " + payload + ";\n"
    )
    for p in data["points"]:
        print(
            p["views"],
            p["scenes"],
            *(
                round(p[k], 3)
                for k in (
                    "baseline_s",
                    "faster_s",
                    "speedup",
                    "total_speedup",
                    "wins",
                )
            ),
        )


if __name__ == "__main__":
    main()
