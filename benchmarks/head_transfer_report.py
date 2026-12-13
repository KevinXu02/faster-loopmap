"""Validate fixed-head transfer samples, keeping Berlin out of test averages."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from .head_transfer import (
    BLOCK,
    FIXED,
    HEADS,
    LAYERS,
    SAMPLES,
    SEED,
    STEPS,
    THRESHOLD,
    VIEWS,
    concentration,
    selected,
)
from .scale import cohort

PRIMARY = {"scannetppv2": 30, "tav2_wb": 5}
OUTDOOR = ("sv_street", "sv_nature", "sv_waterfront")
SPATIAL = ("sv_interior", *OUTDOOR)
EXPECTED = {**PRIMARY, **dict.fromkeys(SPATIAL, 12), "eth3d": 11}
FIELDS = (
    "selected",
    "hits",
    "missed",
    "fixed_only",
    "precision",
    "recall",
    "jaccard",
    "correlation",
    "fixed_mean",
    "other_mean",
    "top55_hits",
)
MASK = np.array(
    [[(layer, head) in FIXED for head in range(HEADS)] for layer in LAYERS]
)


def original_means(path):
    """Read just the original two calibration observables from a dense log."""
    rows = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["room"] != "living_room":
            continue
        key = (r["step"], r["layer"])
        if key in rows or r["frames"] != 96 or r["queries"] != 96 * SAMPLES:
            raise ValueError("Unexpected Berlin calibration sample")
        info = r["head_metrics"]
        rows[key] = np.stack((info["special"], info["oracle_20"]), axis=-1)
    keys = [(step, i) for step in range(1, STEPS + 1) for i in LAYERS]
    if set(rows) != set(keys):
        raise ValueError("Incomplete original calibration")
    return np.stack([rows[k] for k in keys]).reshape(
        STEPS, len(LAYERS), HEADS, 2
    )


def metrics(scores, reference):
    picked = selected(scores)
    if not picked:
        raise ValueError("No heads exceeded the concentration threshold")
    common = len(picked & FIXED)
    # Keep the top-55 rank diagnostic separate from the threshold decision.
    rank = np.argsort(-scores.ravel(), kind="stable")[: len(FIXED)]
    return dict(
        selected=len(picked),
        hits=common,
        fixed_only=len(FIXED - picked),
        missed=len(picked - FIXED),
        precision=common / len(FIXED),
        recall=common / len(picked),
        jaccard=common / len(picked | FIXED),
        correlation=float(np.corrcoef(reference.ravel(), scores.ravel())[0, 1]),
        fixed_mean=float(scores[MASK].mean()),
        other_mean=float(scores[~MASK].mean()),
        top55_hits=int(MASK.ravel()[rank].sum()),
    )


def verified_means(row, environment):
    n = row["views"]
    size = row["resolution"]
    p = row["patches_per_frame"]
    if (
        n not in VIEWS
        or n > row["source_views"]
        or row["layers"] != list(LAYERS)
        or row["seed"] != SEED
        or row["block"] != BLOCK
        or row["passes"] != STEPS
        or row["threshold"] != THRESHOLD
        or row["queries_per_layer_pass"] != n * SAMPLES
        or row["blocks"] * BLOCK != p * n
        or len(size) != 2
        or any(side % 16 for side in size)
        or p != (size[0] // 16) * (size[1] // 16)
        or any(row[k] != value for k, value in environment.items())
    ):
        raise ValueError(f"Unexpected probe settings for {row['scene']}")
    means = np.array(row["per_pass"], dtype=np.float64)
    if (
        means.shape != (STEPS, len(LAYERS), HEADS, 2)
        or not np.isfinite(means).all()
        or means.min() < 0
        or means.max() > 1.00001
        or not np.array_equal(concentration(means), row["scores"])
    ):
        raise ValueError(f"Invalid head probe for {row['scene']}")
    return means


def summarize(rows):
    group = dict(
        n=len(rows), scenes=len({(r["dataset"], r["scene"]) for r in rows})
    )
    for field in FIELDS:
        values = [r[field] for r in rows]
        group[field] = dict(
            mean=fmean(values), min=min(values), max=max(values)
        )
    return group


def split(rows):
    return dict(
        overall=summarize(rows),
        by_views={
            str(n): summarize(part)
            for n in VIEWS
            if (part := [r for r in rows if r["views"] == n])
        },
    )


def validate_pool(rows, scale_only=False):
    sizes = {}
    seen = set()
    hashes = set()
    for row in rows:
        name = row["dataset"], row["scene"]
        n = row["views"]
        size = row["source_views"]
        if (
            sizes.setdefault(name, size) != size
            or (*name, n) in seen
            or row["rgb_sha256"] in hashes
        ):
            raise ValueError(f"Duplicate or inconsistent probe {name}, {n}")
        seen.add((*name, n))
        hashes.add(row["rgb_sha256"])
    expected = PRIMARY if scale_only else EXPECTED
    counts = defaultdict(int)
    for (dataset, scene), size in sizes.items():
        counts[dataset] += 1
        if dataset in PRIMARY and size != 100:
            raise ValueError("Expected the 100-view scale input")
        if dataset in SPATIAL and size != 96:
            raise ValueError("Expected all 96 SpatialVID-HQ frames")
        for n in VIEWS:
            if ((dataset, scene, n) in seen) != (size >= n):
                raise ValueError(
                    f"Missing or invalid size {dataset} {scene} {n}"
                )
    names = {f"{d}-{s}" for d, s in sizes if d in PRIMARY}
    if counts != expected or names != set(cohort()):
        raise ValueError(f"Incomplete or unexpected cohort {dict(counts)}")


def build(sources, berlin, original=None, scale_only=False):
    record = json.loads(berlin.read_text())
    environment = {k: record[k] for k in ("checkpoint_sha256", "torch", "gpu")}
    if (
        record["dataset"] != "berlin"
        or record["scene"] != "living_room"
        or record["views"] != 96
        or record["source_views"] != 96
        or len(FIXED) != 55
    ):
        raise ValueError("Expected the original 96-view living room")
    means = verified_means(record, environment)
    ref = concentration(means)
    if selected(ref) != FIXED:
        raise ValueError("Berlin failed to recover the fixed mask")
    calibration = dict(
        dataset="berlin",
        scene="living_room",
        views=96,
        rgb_sha256=record["rgb_sha256"],
        scores=ref.tolist(),
        selected=len(FIXED),
        matches_fixed=True,
    )
    if original is not None:
        baseline = original_means(original)
        if selected(concentration(baseline)) != FIXED:
            raise ValueError("Original calibration disagrees with the mask")
        calibration.update(
            original_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
            compared_values=baseline.size,
            max_abs_per_pass_delta=float(np.max(np.abs(baseline - means))),
            max_abs_score_delta=float(
                np.max(np.abs(concentration(baseline) - ref))
            ),
        )
    samples = []
    for directory in sources:
        for path in sorted(directory.glob("*.json")):
            row = json.loads(path.read_text())
            values = verified_means(row, environment)
            scores = concentration(values)
            keep = (
                "dataset",
                "scene",
                "views",
                "source_views",
                "resolution",
                "rgb_sha256",
                "blocks",
                "scores",
            )
            item = {k: row[k] for k in keep}
            item.update(metrics(scores, ref))
            samples.append(item)
    validate_pool(samples, scale_only)
    samples.sort(key=lambda r: (r["dataset"], r["scene"], r["views"]))
    groups = defaultdict(list)
    for row in samples:
        groups[row["dataset"]].append(row)
    data = dict(
        protocol=dict(
            **environment,
            views=VIEWS,
            layers=LAYERS,
            heads_per_layer=HEADS,
            passes=STEPS,
            samples_per_view=SAMPLES,
            seed=SEED,
            patches_per_block=BLOCK,
            oracle_block_fraction=0.20,
            threshold_exclusive=THRESHOLD,
            fixed_heads=sorted(FIXED),
            definition=(
                "For each query rank 128-patch blocks by actual attention mass "
                "and take ceil(20% of all blocks). Divide the mean retained "
                "patch mass by the mean total patch mass across all sampled "
                "queries and four dense passes. Special keys are excluded."
            ),
            metrics={
                "hits": "Fixed heads above the threshold on this input",
                "missed": "Other heads above the threshold",
                "fixed_only": "Fixed heads at or below the threshold",
                "precision": "Hits divided by 55",
                "recall": "Hits divided by all above-threshold heads",
                "jaccard": "Intersection over union of the two head sets",
                "correlation": "Pearson r across 304 scores with Berlin",
                "top55_hits": "Fixed heads among the 55 highest scores",
                "scores": "One row per global layer, columns 0 through 15",
            },
            aggregation="Unweighted inputs. Repeated sizes share source views.",
        ),
        calibration=calibration,
        datasets={k: split(rows) for k, rows in groups.items()},
        samples=samples,
    )
    if not scale_only:
        data["matched_83"] = split(
            [r for r in samples if r["dataset"] != "eth3d"]
        )
        data["outdoor_36"] = split(
            [r for r in samples if r["dataset"] in OUTDOOR]
        )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, nargs="+", required=True)
    parser.add_argument("--berlin", type=Path, required=True)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--scale-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = build(args.source, args.berlin, args.original, args.scale_only)
    args.output.write_text(json.dumps(data, allow_nan=False) + "\n")
    for name, group in data["datasets"].items():
        row = group["overall"]
        print(
            name,
            row["n"],
            row["hits"],
            row["missed"],
            row["jaccard"],
            flush=True,
        )


if __name__ == "__main__":
    main()
