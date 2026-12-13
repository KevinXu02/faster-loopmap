"""Audit matched LoopMap and Ours runs of the full MapAnything benchmark.

python -m benchmarks.full_report runs/full32 results/full.json

An optional --views list restricts the report to complete input sizes. Every
selected size still needs the entire scene manifest and both methods.
"""

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from . import full_sweep, sweep
from .exit_report import paired_records
from .report import METRICS, NAMES, identifiers, load, read_run

BASE, OURS = full_sweep.METHODS
REPEATS = 10
CAP = 32
HIGHER = {
    "pose_auc_5",
    "pointmaps_inlier_thres_103",
    "z_depth_inlier_thres_103",
}
EXTRA = {BASE: "ensemble_sha256", OURS: "stack_sha256"}
PINNED = ("dataset_revision", "benchmark_sha256", "checkpoint_sha256")
ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = {
    "methods": {BASE: "LoopMap", OURS: "Ours"},
    "camera_check_iterations_inclusive": [5, 31],
    "inputs": (
        "Epoch 0, seed offsets 0–9. sets_with_repeats counts inputs with "
        "repeated views. repeated_inputs counts additional seeds with the "
        "same ordered image IDs in a scene. Both remain in the evaluation."
    ),
    "quality": (
        "All sets. Average within each dataset and view count, then give "
        "every dataset and every selected view count equal weight."
    ),
    "passes": "Mean iterations over all sets, including warmup inputs.",
    "timing": (
        "Synchronized GPU RGB to reconstruction. Exclude the first input "
        "per resolution in each fresh shard on both sides. Speedup is "
        "total LoopMap time divided by total Ours time on matched warm sets."
    ),
    "paired": (
        "Deltas are Ours minus LoopMap in native units. Wins count strictly "
        "better sets. Extremes identify individual sets by seed offset."
    ),
    "shard_sha256": (
        "SHA-256 over run.json, sets.jsonl, results.json, then all raw "
        "JSON files in filename order, using the original bytes."
    ),
    "higher_is_better": sorted(HIGHER),
}


def encoded(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False).encode()


def shard_hash(path):
    digest = hashlib.sha256()
    for name in ("run.json", "sets.jsonl", "results.json"):
        digest.update((path / name).read_bytes())
    for raw in sorted((path / "raw").glob("*.json")):
        digest.update(raw.read_bytes())
    return digest.hexdigest()


def source_hashes():
    """Recreate the exact source digests recorded by the three adapters."""
    package = ROOT / "faster_loopmap"
    folder = ROOT / "benchmarks"
    common = [p for p in sorted(package.glob("*.py")) if p.name != "cli.py"]
    ensemble = sorted((package / "ensemble").glob("*.py"))
    stack = sorted((package / "stack").glob("*.py"))

    def digest(paths):
        return hashlib.sha256(
            b"".join(p.read_bytes() for p in paths)
        ).hexdigest()

    return {
        "code_sha256": digest([*common, folder / "evaluate.py"]),
        "ensemble_sha256": digest([folder / "ensemble_eval.py", *ensemble]),
        "stack_sha256": digest([folder / "stack_eval.py", *ensemble, *stack]),
    }


def pinned():
    original = load(ROOT / "results/mapanything.json")["metadata"]
    return {k: original[k] for k in PINNED}


def key(row):
    return NAMES[row["dataset"]], row["scene"]


def reference_sets(root, sizes, pins):
    """The old dense run used fewer shards. Compare within each scene."""
    inputs = defaultdict(list)
    for n, method, index, selected in sweep.jobs():
        if n not in sizes or method != "dense":
            continue
        path = root / sweep.run_name(n, method, index)
        details, records, _ = read_run(path, n, selected, REPEATS, method, 4)
        if any(details[k] != v for k, v in pins.items()):
            raise ValueError(f"Unexpected reference metadata in {path}")
        # Earlier ten-set jobs predate the configurable offset.
        if load(path / "run.json").get("seed_offset", 0) != 0:
            raise ValueError(f"Unexpected reference seed offset in {path}")
        for r, ident in zip(records, identifiers(records), strict=True):
            inputs[n, *key(r)].append(ident)
    return inputs


def check_scores(path, meta, pooled):
    """Check the original upstream files as well as read_run's summary."""
    raw = path / "raw"
    combined = load(raw / "per_dataset_results.json")
    reported = load(path / "results.json")
    expected = set(pooled) | {"Average"}
    if set(combined) != expected or set(reported) != expected:
        raise ValueError(f"Unexpected dataset in {path}")
    for metric in METRICS:
        mean = fmean(fmean(v[metric]) for v in pooled.values())
        for result in (combined, reported):
            if not math.isclose(
                mean, result["Average"][metric], rel_tol=1e-6, abs_tol=1e-9
            ):
                raise ValueError(f"Inconsistent overall {metric} in {path}")
    for dataset, names in meta["scenes"].items():
        scores = load(raw / f"{dataset}_per_scene_results.json")
        # The upstream file also contains empty arrays for unselected scenes.
        if {s for s, values in scores.items() if any(values.values())} != set(
            names
        ):
            raise ValueError(f"Unexpected raw scene in {path}")
        average = load(raw / f"{dataset}_avg_across_all_scenes.json")
        for metric, values in pooled[dataset].items():
            upper = {
                "pose_auc_5": 100,
                "ray_dirs_err_deg": 180,
                "pointmaps_inlier_thres_103": 1,
                "z_depth_inlier_thres_103": 1,
            }.get(metric, math.inf)
            if any(x < 0 or x > upper + 1e-9 for x in values):
                raise ValueError(f"Out of range {metric} in {path}")
            for summary in (combined[dataset], average):
                if not math.isclose(
                    fmean(values), summary[metric], rel_tol=1e-6, abs_tol=1e-9
                ):
                    raise ValueError(f"Inconsistent {metric} in {path}")


def check_iteration(r, method, path):
    k = r["passes"]
    signals = r["signals"]
    if (
        type(k) is not int
        or len(signals) != k - 1
        or not all(0 <= s < math.inf for s in signals)
        or k < (3 if method == OURS else 2)
    ):
        raise ValueError(f"Invalid iteration history in {path}")
    # Ours always spends a final full iteration *after* the stop decision.
    tested = signals if method == BASE else signals[:-1]
    reason = "latent" if tested[-1] < 0.2 else "cap"
    if method == OURS and r["exit_reason"] == "camera":
        if (
            not 6 <= k <= CAP
            or reason == "latent"
            or tested[-1] > min(0.8, 1.1 * tested[-2])
        ):
            raise ValueError(f"Impossible camera stop in {path}")
        reason = "camera"
    if (
        any(s < 0.2 for s in tested[:-1])
        or r["stopped"] is not (reason != "cap")
        or (reason == "cap" and k != CAP)
        or (method == OURS and r["exit_reason"] != reason)
        or (method == OURS and not 1 <= r["averaged_cameras"] <= k - 2)
    ):
        raise ValueError(f"Inconsistent stopping decision in {path}")
    return reason


def read_side(path, views, selected, method, expected):
    details, records, scores = read_run(
        path, views, selected, REPEATS, method, CAP
    )
    meta = load(path / "run.json")
    if meta["seed_offset"] != 0:
        raise ValueError(f"Unexpected seed offset in {path}")
    for field in (*PINNED, "code_sha256", EXTRA[method]):
        if meta.get(field) != expected[field]:
            raise ValueError(f"Unexpected {field} in {path}")
    check_scores(path, meta, scores)
    # Upstream repeats one epoch permutation with a new offset each time.
    labels = [key(r) for r in records]
    order = []
    for dataset, scenes in meta["scenes"].items():
        first = labels[len(order) : len(order) + len(scenes)]
        if sorted(first) != sorted((dataset, s) for s in scenes):
            raise ValueError(f"Incorrect first seed group in {path}")
        order.extend(first * REPEATS)
    if order != labels:
        raise ValueError(f"Incorrect seed order in {path}")
    for r in records:
        if not re.fullmatch(r"[a-f0-9]{64}", r.get("rgb_sha256", "")):
            raise ValueError(f"Invalid RGB digest in {path}")
        if (
            len(r["size_hw"]) != 2
            or not all(type(v) is int and v > 0 for v in r["size_hw"])
            or not all(isinstance(v, str) and v for v in r["images"])
        ):
            raise ValueError(f"Invalid input dimensions or IDs in {path}")
        r["exit_reason"] = check_iteration(r, method, path)
    return details, records, list(paired_records(path, records))


def pairs(sides, n, index, reference):
    """Pair first in execution order, then mark the common timed subset."""
    original, improved = [sides[m][1] for m in (BASE, OURS)]
    ids = identifiers(original)
    if ids != identifiers(improved):
        raise ValueError(f"Unmatched image order in {n} views, shard {index}")
    seen, offsets = set(), Counter()
    for i, (a, b) in enumerate(zip(original, improved, strict=True)):
        dataset, scene = key(a)
        seed = offsets[dataset, scene]
        offsets[dataset, scene] += 1
        if a["rgb_sha256"] != b["rgb_sha256"]:
            raise ValueError(f"Unmatched RGB at {n}/{dataset}/{scene}/{seed}")
        if reference is not None:
            old = reference.get((n, dataset, scene), [])
            if len(old) != REPEATS or old[seed] != ids[i]:
                raise ValueError(
                    f"Reference input mismatch at {n}/{dataset}/{scene}/{seed}"
                )
        shape = tuple(a["size_hw"])
        timed = shape in seen
        seen.add(shape)
        methods = {}
        for method, (_, rows, metrics) in sides.items():
            r = rows[i]
            methods[method] = dict(
                **metrics[i],
                passes=r["passes"],
                exit_reason=r["exit_reason"],
                averaged_cameras=r.get("averaged_cameras", 1),
                seconds=r["loop_seconds"] if timed else None,
            )
        delta = {
            k: methods[OURS][k] - methods[BASE][k] for k in (*METRICS, "passes")
        }
        delta["seconds"] = (
            b["loop_seconds"] - a["loop_seconds"] if timed else None
        )
        yield dict(
            views=n,
            shard=index,
            dataset=dataset,
            scene=scene,
            seed_offset=seed,
            rgb_sha256=a["rgb_sha256"],
            image_ids_sha256=hashlib.sha256(encoded(a["images"])).hexdigest(),
            size_hw=a["size_hw"],
            unique_views=a["unique_views"],
            timed=timed,
            methods=methods,
            delta=delta,
            speedup=a["loop_seconds"] / b["loop_seconds"] if timed else None,
        )


def group(rows, field):
    out = defaultdict(list)
    for r in rows:
        out[r[field]].append(r)
    return dict(sorted(out.items()))


def changes(rows, metric):
    """Strict per-set wins and losses in the metric's own direction."""
    sign = 1 if metric in HIGHER else -1
    values = [r["delta"][metric] * sign for r in rows]

    def extreme(value):
        r = rows[values.index(value)]
        return {
            k: r[k] for k in ("views", "dataset", "scene", "seed_offset")
        } | {"delta": r["delta"][metric]}

    return dict(
        wins=sum(v > 0 for v in values),
        ties=values.count(0),
        losses=sum(v < 0 for v in values),
        best=extreme(max(values)),
        worst=extreme(min(values)),
    )


def summary(rows):
    """Only quality metrics are macro-averaged. Times use actual paired sets."""
    warm = [r for r in rows if r["timed"]]
    distinct = {(r["dataset"], r["scene"], r["image_ids_sha256"]) for r in rows}
    methods = {}
    for method in (BASE, OURS):
        samples = [r["methods"][method] for r in rows]
        cells = defaultdict(list)
        for r in rows:
            cells[r["views"], r["dataset"]].append(r["methods"][method])
        quality = {
            metric: fmean(
                fmean(r[metric] for r in cell) for cell in cells.values()
            )
            for metric in METRICS
        }
        seconds = math.fsum(r["methods"][method]["seconds"] for r in warm)
        methods[method] = dict(
            **quality,
            passes=fmean(r["passes"] for r in samples),
            exit_counts=dict(Counter(r["exit_reason"] for r in samples)),
            averaged_cameras=fmean(r["averaged_cameras"] for r in samples),
            averaged=sum(r["averaged_cameras"] > 1 for r in samples),
            seconds=seconds,
            mean_seconds=seconds / len(warm) if warm else None,
        )
    return dict(
        count=len(rows),
        timed_sets=len(warm),
        sets_with_repeats=sum(r["unique_views"] < r["views"] for r in rows),
        repeated_inputs=len(rows) - len(distinct),
        mean_unique_views=fmean(r["unique_views"] for r in rows),
        speedup=methods[BASE]["seconds"] / methods[OURS]["seconds"]
        if warm
        else None,
        wins=sum(r["speedup"] > 1 for r in warm),
        methods=methods,
        delta={
            k: methods[OURS][k] - methods[BASE][k] for k in (*METRICS, "passes")
        },
        paired={
            **{m: changes(rows, m) for m in (*METRICS, "passes")},
            "seconds": changes(warm, "seconds") if warm else None,
        },
    )


def datasets(rows):
    return {
        ds: dict(
            **summary(records),
            scenes=[
                dict(scene=name, **summary(batch))
                for name, batch in group(records, "scene").items()
            ],
        )
        for ds, records in group(rows, "dataset").items()
    }


def aggregate(rows):
    long = [r for r in rows if r["views"] >= 16]
    return dict(
        totals=summary(rows),
        by_dataset=datasets(rows),
        by_view={
            n: dict(**summary(records), datasets=datasets(records))
            for n, records in group(rows, "views").items()
        },
        long=dict(totals=summary(long), by_dataset=datasets(long))
        if long
        else None,
    )


def compare(root, reference=None, sizes=sweep.VIEWS):
    sizes = sorted(sizes)
    if (
        not sizes
        or len(sizes) != len(set(sizes))
        or not set(sizes) <= set(sweep.VIEWS)
    ):
        raise ValueError("Select distinct benchmark view counts")
    pins = pinned()
    expected = {**pins, **source_hashes()}
    prior = reference_sets(reference, sizes, pins) if reference else None
    jobs = [job for job in full_sweep.jobs() if job[0] in sizes]
    folders = {
        root / sweep.run_name(n, method, i)
        for n, i, _ in jobs
        for method in full_sweep.METHODS
    }
    actual = {
        p.parent
        for n in sizes
        for p in (root / f"{n:03d}").glob("*/*/run.json")
    }
    if actual != folders:
        raise ValueError(f"Missing or extra shard at {min(actual ^ folders)}")
    rows, shards = [], []
    common = None
    for n, i, selected in jobs:
        sides = {}
        for method in full_sweep.METHODS:
            path = root / sweep.run_name(n, method, i)
            sides[method] = read_side(path, n, selected, method, expected)
            details = sides[method][0]
            if common is None:
                common = details
            if details != common:
                raise ValueError(f"Different code or hardware in {path}")
            shards.append(
                dict(
                    views=n,
                    method=method,
                    index=i,
                    sha256=shard_hash(path),
                )
            )
        rows.extend(pairs(sides, n, i, prior))
    slots = sorted(
        (n, scene, seed)
        for n in sizes
        for scene in sweep.scenes()
        for seed in range(REPEATS)
    )
    observed = [
        (r["views"], f"{r['dataset']}/{r['scene']}", r["seed_offset"])
        for r in rows
    ]
    if sorted(observed) != slots:
        raise ValueError("Incomplete or repeated scene and seed")
    rows = [r for _, r in sorted(zip(observed, rows, strict=True))]
    inputs = [
        [
            r[k]
            for k in (
                "views",
                "dataset",
                "scene",
                "seed_offset",
                "size_hw",
                "image_ids_sha256",
                "rgb_sha256",
            )
        ]
        for r in rows
    ]
    return dict(
        metadata={**common, **expected},
        protocol=PROTOCOL,
        cap=CAP,
        sets_per_scene=REPEATS,
        seed_offset=0,
        views=sizes,
        reference_checked=reference is not None,
        ordered_inputs_sha256=hashlib.sha256(encoded(inputs)).hexdigest(),
        shards=shards,
        **aggregate(rows),
        samples=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--views", type=int, nargs="+", choices=sweep.VIEWS, default=sweep.VIEWS
    )
    args = parser.parse_args()
    report = compare(args.root, args.reference, args.views)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_bytes(encoded(report) + b"\n")
    temp.replace(args.output)
    print(json.dumps(report["totals"], indent=2, allow_nan=False))
