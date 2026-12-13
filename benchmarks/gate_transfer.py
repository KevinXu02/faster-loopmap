"""Audit four paired MapAnything evaluations at 64 views per scene.

Run benchmarks.gate_transfer_eval for each method and shard first. The report
contains the upstream WAI metrics and pass counts. The audit hashes raw model
depth separately because MapAnything normalizes geometry before scoring it.
"""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from .ablation import LAST, STABLE, check_pair, delta_summary
from .exit_report import paired_records
from .gate_transfer_eval import DATASETS, METHODS, SHARDS, cohort
from .report import METRICS, NAMES, identifiers, load, read_run

BASE = "adaptive"
CONTRASTS = {
    "last_minus_adaptive": (LAST, BASE),
    "stable_minus_adaptive": (STABLE, BASE),
    "stable_minus_last": (STABLE, LAST),
    "oneshot_minus_adaptive": ("oneshot", BASE),
}


def read_shard(root, index):
    expected = cohort()[index::SHARDS]
    rows, hashes, scores = {}, {}, {}
    reference = None
    for method in METHODS:
        path = root / str(index) / method
        details, items, _ = read_run(path, 64, expected, 1, method, 32)
        if load(path / "run.json")["seed_offset"] != 0:
            raise ValueError(f"Wrong sampling offset at {path}")
        audit = load(path / "audit.json")
        details["gate_transfer_sha256"] = audit["gate_transfer_sha256"]
        if reference is None:
            reference = details
        if details != reference:
            raise ValueError(f"Changed checkpoint, code or hardware at {path}")
        rows[method] = items
        hashes[method] = audit["hashes"]
        if len(items) != len(hashes[method]):
            raise ValueError(f"Wrong digest count at {path}")
        if identifiers(items) != identifiers(rows[BASE]):
            raise ValueError(f"Different ordered inputs at {path}")
        scores[method] = list(paired_records(path, items))

    output = []
    for i, ref in enumerate(rows[BASE]):
        samples = {m: rows[m][i] for m in METHODS}
        checks = {m: hashes[m][i] for m in METHODS}
        label = f"{ref['dataset']}/{ref['scene']}"
        if len({h["rgb"] for h in checks.values()}) != 1:
            raise ValueError(f"RGB mismatch for {label}")
        check_pair(ref, samples[STABLE], samples[LAST], samples["oneshot"])
        if checks[STABLE]["depth"] != checks[LAST]["depth"]:
            raise ValueError(f"Camera averaging changed raw depth for {label}")
        if (
            samples[LAST]["passes"] == ref["passes"]
            and checks[LAST]["depth"] != checks[BASE]["depth"]
        ):
            raise ValueError(f"Same-stop depth mismatch for {label}")
        methods = {}
        for m, r in samples.items():
            reason = r.get("exit_reason", "latent" if r["stopped"] else "cap")
            if (
                (reason == "cap") != (not r["stopped"])
                or (reason == "cap" and r["passes"] != 32)
                or len(r["signals"]) != r["passes"] - 1
                or not all(map(math.isfinite, r["signals"]))
            ):
                raise ValueError(f"Inconsistent stop for {m} in {label}")
            methods[m] = dict(
                passes=r["passes"],
                executed_steps=r["passes"],
                exit_reason=reason,
                averaged_cameras=r.get("averaged_cameras", 1),
                stopped=r["stopped"],
                **scores[m][i],
            )
        output.append(
            (
                NAMES[ref["dataset"]],
                dict(
                    scene=ref["scene"],
                    unique_views=ref["unique_views"],
                    size_hw=ref["size_hw"],
                    rgb_sha256=checks[BASE]["rgb"],
                    methods=methods,
                ),
            )
        )
    return reference, output


def average(records):
    return dict(
        passes=fmean(r["passes"] for r in records),
        exit_counts=dict(Counter(r["exit_reason"] for r in records)),
        averaged_cameras=fmean(r["averaged_cameras"] for r in records),
        averaged=sum(r["averaged_cameras"] > 1 for r in records),
        **{k: fmean(r[k] for r in records) for k in METRICS},
    )


def paired(scenes, method, baseline):
    deltas = []
    for s in scenes:
        a, b = s["methods"][method], s["methods"][baseline]
        deltas.append(
            dict(
                scene=s["scene"],
                averaged=a["averaged_cameras"],
                passes_saved=b["passes"] - a["passes"],
                auc5=a["pose_auc_5"] - b["pose_auc_5"],
                depth_pp=100 * (a["z_depth_abs_rel"] - b["z_depth_abs_rel"]),
                xyz_pp=100 * (a["pointmaps_abs_rel"] - b["pointmaps_abs_rel"]),
            )
        )
    return dict(
        **delta_summary(deltas),
        reduced=sum(d["passes_saved"] > 0 for d in deltas),
        increased=sum(d["passes_saved"] < 0 for d in deltas),
        mean_passes_saved=fmean(d["passes_saved"] for d in deltas),
    )


def stats(scenes):
    return dict(
        count=len(scenes),
        sets_with_repeats=sum(s["unique_views"] < 64 for s in scenes),
        minimum_unique_views=min(s["unique_views"] for s in scenes),
        methods={
            m: average([s["methods"][m] for s in scenes]) for m in METHODS
        },
        paired={k: paired(scenes, *pair) for k, pair in CONTRASTS.items()},
    )


def by_dataset(scenes):
    scenes = sorted(scenes, key=lambda s: s["scene"])
    filters = {
        "camera_exit": lambda m: m[STABLE]["exit_reason"] == "camera",
        "fallback": lambda m: m[STABLE]["exit_reason"] != "camera",
        "averaged": lambda m: m[STABLE]["averaged_cameras"] > 1,
        "upstream_32": lambda m: m[BASE]["passes"] == 32,
    }
    subsets = {}
    for label, keep in filters.items():
        subset = [s for s in scenes if keep(s["methods"])]
        if subset:
            subsets[label] = stats(subset)
    return dict(**stats(scenes), subsets=subsets, scenes=scenes)


def build(root):
    grouped = defaultdict(list)
    settings = None
    for index in range(SHARDS):
        details, rows = read_shard(root, index)
        if settings is None:
            settings = details
        if settings != details:
            raise ValueError(f"Different settings in shard {index}")
        for dataset, row in rows:
            grouped[dataset].append(row)
    keys = sorted(f"{k}/{s['scene']}" for k in grouped for s in grouped[k])
    if keys != cohort():
        raise ValueError("Did not cover the expected full allocation")
    datasets = {k: by_dataset(grouped[k]) for k in DATASETS}
    inputs = [s["rgb_sha256"] for d in datasets.values() for s in d["scenes"]]
    return dict(
        metadata=settings,
        views=64,
        max_steps=32,
        camera_check_iterations_inclusive=[5, 31],
        sets_per_scene=1,
        seed_offset=0,
        count=len(inputs),
        ordered_rgb_sha256=hashlib.sha256("".join(inputs).encode()).hexdigest(),
        checked=dict(
            identical_ordered_inputs=True,
            identical_gate_decisions=True,
            identical_gate_raw_depth=True,
            same_stop_matches_baseline_raw_depth=True,
        ),
        datasets=datasets,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = build(args.root)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for key, group in result["datasets"].items():
        print(key, group["count"], group["sets_with_repeats"])
        for method, values in group["methods"].items():
            print(method, values)
        print("Stable minus last", group["paired"]["stable_minus_last"])
