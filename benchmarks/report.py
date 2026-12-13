"""Check the paired inputs and pool raw MapAnything scores across shards."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

from .sweep import LABELS, VIEWS, jobs, run_name

METRICS = (
    "pointmaps_abs_rel",
    "pointmaps_inlier_thres_103",
    "pose_ate_rmse",
    "pose_auc_5",
    "z_depth_abs_rel",
    "z_depth_inlier_thres_103",
    "ray_dirs_err_deg",
)
NAMES = {
    "ETH3D": "eth3d",
    "ScanNetPP": "scannetppv2",
    "TartanAirV2WB": "tav2_wb",
}
HASH_FIELDS = (
    "benchmark_sha256",
    "checkpoint_sha256",
    "dataset_revision",
    "code_sha256",
    "torch",
    "device",
)


def load(path):
    return json.loads(path.read_text())


def identifiers(records):
    return [
        (r["dataset"], r["scene"], r["images"], r["size_hw"]) for r in records
    ]


def measured(records):
    """Exclude the first call per resolution in each fresh process."""
    seen = set()
    for row in records:
        key = tuple(row["size_hw"])
        if key in seen:
            yield row["loop_seconds"]
        seen.add(key)


def read_run(path, views, scenes, repeats, method, steps, adaptive=True):
    meta = load(path / "run.json")
    expected = dict(
        mode="loopmap",
        views=views,
        sets_per_scene=repeats,
        method=method,
        max_steps=steps,
        adaptive=adaptive,
    )
    if any(meta[k] != value for k, value in expected.items()):
        raise ValueError(f"Unexpected run settings in {path}")
    counts = Counter({s: repeats for s in scenes})
    if sorted(scenes) != sorted(
        f"{key}/{name}"
        for key, names in meta["scenes"].items()
        for name in names
    ):
        raise ValueError(f"Wrong scene selection in {path}")
    records = [
        json.loads(line)
        for line in (path / "sets.jsonl").read_text().splitlines()
    ]
    if (
        Counter(f"{NAMES[r['dataset']]}/{r['scene']}" for r in records)
        != counts
    ):
        raise ValueError(f"Missing or extra input sets in {path}")
    for r in records:
        if (
            len(r["images"]) != views
            or r["unique_views"] != len(set(r["images"]))
            or not 1 <= r["passes"] <= steps
            or (not adaptive and r["passes"] != steps)
            or not (0 < r["loop_seconds"] < math.inf)
        ):
            raise ValueError(f"Invalid record in {path}")

    # Validate against upstream output per shard. Combine individual samples,
    # since some shards contain more scenes than others.
    reported = load(path / "results.json")
    scores = {}
    for dataset, names in meta["scenes"].items():
        raw = load(path / "raw" / f"{dataset}_per_scene_results.json")
        values = {}
        for metric in METRICS:
            if any(len(raw[n][metric]) != repeats for n in names):
                raise ValueError(f"Wrong {metric} count in {path}")
            seq = [x for n in names for x in raw[n][metric]]
            if not all(map(math.isfinite, seq)) or not math.isclose(
                fmean(seq),
                reported[dataset][metric],
                rel_tol=1e-6,
                abs_tol=1e-10,
            ):
                raise ValueError(f"Inconsistent {metric} values in {path}")
            values[metric] = seq
        scores[dataset] = values
    return {k: meta[k] for k in HASH_FIELDS}, records, scores


def summarize(runs, views):
    records, seconds = [], []
    pooled = defaultdict(lambda: defaultdict(list))
    for items, scores in runs:
        records.extend(items)
        seconds.extend(measured(items))
        for dataset, metrics in scores.items():
            for key, seq in metrics.items():
                pooled[dataset][key].extend(seq)
    datasets = {
        name: {key: fmean(values) for key, values in metrics.items()}
        for name, metrics in pooled.items()
    }
    return {
        "sets": len(records),
        "timed_sets": len(seconds),
        "sets_with_repeats": sum(r["unique_views"] < views for r in records),
        "mean_unique_views": fmean(r["unique_views"] for r in records),
        "passes": fmean(r["passes"] for r in records),
        "seconds": sum(seconds),
        "mean_seconds": fmean(seconds),
        "median_seconds": median(seconds),
        "datasets": datasets,
        "average": {
            key: fmean(d[key] for d in datasets.values()) for key in METRICS
        },
    }


def compare(root, steps, sizes=VIEWS):
    from faster_loopmap import METHODS

    reference = None
    pairs = {}
    by_view = {}
    checksum = hashlib.sha256()
    for n in sizes:
        results = defaultdict(list)
        for views, method, index, scenes in jobs():
            if views != n:
                continue
            path = root / run_name(n, method, index)
            details, records, scores = read_run(
                path, n, scenes, 10, METHODS[LABELS.index(method)], steps
            )
            if reference is None:
                reference = details
            if details != reference:
                raise ValueError(f"Different code, weights or device in {path}")
            ids = identifiers(records)
            if method == "dense":
                pairs[n, index] = ids
                checksum.update(json.dumps(ids, separators=(",", ":")).encode())
            elif ids != pairs[n, index]:
                raise ValueError(f"Unmatched image order in {path}")
            results[method].append((records, scores))
        by_view[n] = {k: summarize(results[k], n) for k in LABELS}
        for row in by_view[n].values():
            row["speedup"] = by_view[n]["dense"]["seconds"] / row["seconds"]
    totals = {}
    for key in LABELS:
        rows = [r[key] for r in by_view.values()]
        totals[key] = {
            **{
                field: sum(row[field] for row in rows)
                for field in (
                    "sets",
                    "timed_sets",
                    "sets_with_repeats",
                    "seconds",
                )
            },
            "average": {
                m: fmean(row["average"][m] for row in rows) for m in METRICS
            },
        }
        totals[key]["speedup"] = (
            totals["dense"]["seconds"] / totals[key]["seconds"]
        )
    return dict(
        metadata=reference,
        cap=steps,
        ordered_inputs_sha256=checksum.hexdigest(),
        totals=totals,
        by_view=by_view,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument(
        "--views", type=int, nargs="+", choices=VIEWS, default=VIEWS
    )
    args = parser.parse_args()
    output = compare(args.root, args.steps, args.views)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(output["totals"], indent=2))
