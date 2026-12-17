"""Recompute the published tables from paired measurements. Standard library only."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SIZES = (16, 24, 32, 50, 64, 80, 100)
MAP_SIZES = (16, 24, 32, 50, 100)
METHODS = ("loopmap", "faster")


def require(test, reason):
    if not test:
        raise ValueError(reason)


def read(name, fields):
    with (RESULTS / name).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("views", "seed_offset", "unique_views", "shard", "timed"):
            if key in row:
                row[key] = int(row[key])
        for method in METHODS:
            for field in ("iterations", "s", *fields):
                key = method + "_" + field
                if field == "s" and row.get("timed") == 0:
                    require(row[key] == "", "Warmup time in timing pool")
                    continue
                x = float(row[key])
                require(math.isfinite(x) and x >= 0, f"Invalid {key}")
                if field in ("peak_gib", "s"):
                    require(x > 0, key)
                if field == "iterations":
                    require(1 <= x <= 32 and x.is_integer(), key)
                if field.startswith("auc"):
                    require(x <= 100, key)
                row[key] = x
        require(len(row["rgb_sha256"]) == 64, "Missing RGB digest")
    return rows


def complete(rows, keys, expected):
    actual = {tuple(row[k] for k in keys) for row in rows}
    require(
        len(actual) == len(rows) and actual == expected,
        "Missing, duplicate or unexpected pairs",
    )


def paired(rows, field, macro=False):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["views"]) if macro else None].append(r)
    return tuple(
        mean(mean(r[m + "_" + field] for r in g) for g in groups.values())
        for m in METHODS
    )


def report(label, rows, quality=False):
    timed = [r for r in rows if r.get("timed", 1)]
    a, b = paired(timed, "s")
    ratios = [r["loopmap_s"] / r["faster_s"] for r in timed]
    print(
        f"{label:18} {len(rows):4} pairs, {len(timed):4} timed   {a:.3f} -> {b:.3f} s   {a / b:.3f}x  median {median(ratios):.3f}x  wins {sum(x > 1 for x in ratios)}"
    )
    fields = ["iterations", "auc5" if quality else "auc3", "depth_pct"]
    if quality:
        fields.append("points_pct")
    print(
        "  "
        + ", ".join(
            f"{k} {x:.4f} -> {y:.4f}"
            for k in fields
            for x, y in [paired(rows, k, quality and k != "iterations")]
        )
    )
    if "loopmap_peak_gib" in rows[0]:
        print(
            "  Max allocated GiB",
            " -> ".join(
                f"{max(r[m + '_peak_gib'] for r in rows):.4f}" for m in METHODS
            ),
        )
    return a / b


def compare(original, pair, *fields):
    require(original["rgb_sha256"] == pair["rgb_sha256"], "RGB mismatch")
    for m in METHODS:
        for field in fields:
            require(
                math.isclose(original[m + "_" + field], pair[m][field], abs_tol=1e-9),
                f"Different {m} {field} on {pair['scene']}",
            )


def audit():
    manifest = json.loads((HERE / "manifest.json").read_text())
    scenes = [
        (Path(f["path"]).parent.name, Path(f["path"]).stem) for f in manifest["files"]
    ]
    selected = [s for s in scenes if s[0] != "eth3d"]
    require(len(selected) == 35 and len(scenes) == 48, "Scene manifest changed")
    first = read("first_call.csv", ("auc3", "depth_pct"))
    complete(
        first, ("dataset", "scene", "views"), {(*s, v) for s in selected for v in SIZES}
    )
    hashes = {(r["dataset"], r["scene"], r["views"]): r["rgb_sha256"] for r in first}
    require(len(set(hashes.values())) == 245, "Duplicate first-call inputs")
    print("H200 first call")
    for size in SIZES:
        report(str(size), [r for r in first if r["views"] == size])
    ratio = report("All", first)
    require(round(ratio, 2) == 2.38, "First-call headline changed")
    require(
        round(median(r["loopmap_s"] / r["faster_s"] for r in first), 2) == 1.87,
        "Median speedup changed",
    )
    require(
        sum(r["first"] == "faster" for r in first) == 122
        and all(r["first"] in METHODS for r in first),
        "Unexpected method order",
    )

    print("\nMapAnything, H200. Equal weight per dataset and view count for quality.")
    rows = read("mapanything.csv", ("auc5", "depth_pct", "points_pct"))
    complete(
        rows,
        ("dataset", "scene", "views", "seed_offset"),
        {(*s, v, i) for s in scenes for v in MAP_SIZES for i in range(10)},
    )
    groups = defaultdict(list)
    for r in rows:
        require(
            r["timed"] in (0, 1) and 1 <= r["unique_views"] <= r["views"],
            "Invalid flags",
        )
        groups[r["views"], r["shard"], r["height"], r["width"]].append(r["timed"])
    require(
        len(groups) == 110 and all(g.count(0) == 1 for g in groups.values()),
        "Unexpected warmup exclusions",
    )
    for d in sorted({s[0] for s in scenes}):
        report(d, [r for r in rows if r["dataset"] == d], True)
    for size in MAP_SIZES:
        report(str(size), [r for r in rows if r["views"] == size], True)
    warm = report("All", rows, True)
    require(round(warm, 2) == 2.64, "Warm speedup changed")
    for k, expected in [
        ("auc5", (95.27, 95.32)),
        ("depth_pct", (2.76, 2.64)),
        ("points_pct", (4.48, 4.12)),
    ]:
        require(
            tuple(round(x, 2) for x in paired(rows, k, True)) == expected,
            f"{k} headline changed",
        )
    changes = [r["faster_points_pct"] - r["loopmap_points_pct"] for r in rows]
    print(
        "3D error increases",
        sum(x > 0 for x in changes),
        "within ±0.1 pp",
        sum(abs(x) <= 0.1 for x in changes),
    )
    print(
        "Inputs containing repeated views",
        sum(r["unique_views"] < r["views"] for r in rows),
    )

    (check,) = json.loads((RESULTS / "mapanything_check.json").read_text())
    (original,) = [
        r
        for r in rows
        if (r["dataset"], r["scene"], r["views"], r["seed_offset"])
        == (check["dataset"], check["scene"], check["views"], check["offset"])
    ]
    ids = json.dumps(check["images"], separators=(",", ":")).encode()
    require(
        hashlib.sha256(ids).hexdigest() == original["image_ids_sha256"],
        "Image order differs",
    )
    compare(original, check, "auc5", "depth_pct", "points_pct", "iterations")
    print("MapAnything public API check matches the archived input and scores.")

    print("\nRTX PRO 6000, 64 views")
    rtx = read("rtx64.csv", ("auc3", "depth_pct", "peak_gib"))
    complete(
        rtx,
        ("dataset", "scene", "mode"),
        {(*s, m) for s in selected for m in ("fixed", "adaptive")},
    )
    for r in rtx:
        require(
            r["rgb_sha256"] == hashes[r["dataset"], r["scene"], 64], "RTX input differs"
        )
        if r["mode"] == "fixed":
            require(
                r["loopmap_iterations"] == r["faster_iterations"] == 16,
                "Fixed iteration count differs",
            )
    for mode, expected in (("fixed", 1.84), ("adaptive", 2.46)):
        subset = [r for r in rtx if r["mode"] == mode]
        require(round(report(mode, subset), 2) == expected, "RTX speedup changed")
        require(
            tuple(round(max(r[m + "_peak_gib"] for r in subset), 2) for m in METHODS)
            == (9.67, 8.79),
            "RTX peak allocation changed",
        )

    print("\nH200 public API spot check")
    checks = []
    for f in sorted((RESULTS / "release").glob("*.json")):
        pair = json.loads(f.read_text())
        ds, scene = pair["scene"].split("-", 1)
        v = pair["shape"][0]
        (original,) = [
            r for r in first if (r["dataset"], r["scene"], r["views"]) == (ds, scene, v)
        ]
        compare(original, pair, "auc3", "depth_pct", "iterations")
        require(
            pair["checkpoint_sha256"]
            == "7ac34169981e2846142595f1a4080a22134b68b6a9e8f41e391d103ed3621e57",
            "Wrong checkpoint",
        )
        require(
            pair["shape"] == [v, 3, int(original["height"]), int(original["width"])],
            "Wrong shape",
        )
        require(
            math.isclose(
                pair["speedup"], pair["loopmap"]["seconds"] / pair["faster"]["seconds"]
            ),
            "Speedup mismatch",
        )
        require(
            pair["gpu"] == "NVIDIA H200"
            and pair["faster"]["cache_hits"]
            and all(pair["faster"]["cache_hits"]),
            "Unexpected hardware/cache",
        )
        row = {"dataset": ds, "scene": scene, "views": v}
        for m in METHODS:
            require(
                0 < pair[m]["peak_gib"] <= pair[m]["reserved_gib"],
                "Invalid allocation peak",
            )
            row[m + "_reserved_gib"] = pair[m]["reserved_gib"]
            for field in ("seconds", "iterations", "peak_gib", "auc3", "depth_pct"):
                row[m + "_" + ("s" if field == "seconds" else field)] = pair[m][field]
        checks.append(row)
    complete(
        checks,
        ("dataset", "scene", "views"),
        {
            (*min(s for s in selected if s[0] == d), v)
            for d in ("scannetppv2", "tav2_wb")
            for v in (16, 64, 100)
        },
    )
    require(round(report("Release", checks), 2) == 2.16, "Release speedup changed")
    for key, expected in (
        ("peak_gib", (12.72, 11.35)),
        ("reserved_gib", (17.84, 16.84)),
    ):
        peaks = tuple(round(max(r[m + "_" + key] for r in checks), 2) for m in METHODS)
        require(peaks == expected, f"Release {key} changed")
        if key == "reserved_gib":
            print("  Max reserved GiB", *peaks, sep="  ")


BALANCED_SIZES = (8, 16, 24, 32, 50, 64)


def balanced_stats(rows):
    """Pool time across matched calls, quality across dataset × size cells."""
    timed = [r for r in rows if r["timed"]]
    cells = defaultdict(list)
    for r in rows:
        cells[r["dataset"], r["views"]].append(r)
    result = {}
    for m in METHODS:
        result[m] = {
            "seconds": mean(r[m + "_s"] for r in timed),
            "iterations": mean(r[m + "_iterations"] for r in rows),
            **{
                key: max(r[m + "_" + key] for r in rows)
                for key in ("peak_gib", "evaluator_peak_gib")
            },
            **{
                key: mean(
                    mean(r[m + "_" + key] for r in cell) for cell in cells.values()
                )
                for key in ("auc5", "depth_pct", "points_pct")
            },
        }
    return {
        **result,
        "speedup": result["loopmap"]["seconds"] / result["faster"]["seconds"],
        "median": median(r["loopmap_s"] / r["faster_s"] for r in timed),
        "auc_drop5": sum(r["loopmap_auc5"] - r["faster_auc5"] > 5 for r in rows),
        "depth_up1": sum(
            r["faster_depth_pct"] - r["loopmap_depth_pct"] > 1 for r in rows
        ),
        "point_up1": sum(
            r["faster_points_pct"] - r["loopmap_points_pct"] > 1 for r in rows
        ),
        "pairs": len(rows),
        "timed": len(timed),
    }


def balanced():
    rows = read(
        "balanced.csv",
        ("auc5", "depth_pct", "points_pct", "peak_gib", "evaluator_peak_gib"),
    )
    scenes = {(r["dataset"], r["scene"]) for r in rows}
    require(len(scenes) == 48, "Expected 48 scenes")
    for name, count in [("eth3d", 13), ("scannetppv2", 30), ("tav2_wb", 5)]:
        require(sum(d == name for d, _ in scenes) == count, name)
    complete(
        rows,
        ("dataset", "scene", "views", "seed_offset"),
        {(d, s, n, i) for d, s in scenes for n in BALANCED_SIZES for i in range(10)},
    )
    with (RESULTS / "mapanything.csv").open(encoding="utf-8") as f:
        old = {
            (r["dataset"], r["scene"], int(r["views"]), int(r["seed_offset"])): r[
                "rgb_sha256"
            ]
            for r in csv.DictReader(f)
        }
    shards = {}
    excluded = defaultdict(int)
    for r in rows:
        n = r["views"]
        h, w = int(r["height"]), int(r["width"])
        require(
            0 < r["unique_views"] <= n and (h, w) in ((336, 512), (512, 512)),
            "Input dimensions",
        )
        if n in MAP_SIZES:
            key = (r["dataset"], r["scene"], n, r["seed_offset"])
            require(old[key] == r["rgb_sha256"], "Historical RGB mismatch")
        branch = (
            "asap3r"
            if n * (17 + h * w // 256) > 53248
            else "sampled"
            if n > 24
            else "dense"
        )
        require(r["attention"] == branch, "Wrong attention route")
        require(r["timed"] in (0, 1), "Invalid timing marker")
        require(shards.setdefault(r["shard"], n) == n, "Mixed shard sizes")
        excluded[r["shard"], h, w] += 1 - r["timed"]
        for m in METHODS:
            require(
                r[m + "_evaluator_peak_gib"] >= r[m + "_peak_gib"] > 0,
                "Memory boundary",
            )
    require(
        len(shards) == 70 and len(excluded) == 99 and set(excluded.values()) == {1},
        "Warmup exclusions",
    )
    groups = {
        "All": rows,
        "8–24": [r for r in rows if r["views"] <= 24],
        "32–64": [r for r in rows if r["views"] >= 32],
        **{str(n): [r for r in rows if r["views"] == n] for n in BALANCED_SIZES},
        **{
            d: [r for r in rows if r["dataset"] == d]
            for d in sorted({d for d, _ in scenes})
        },
        "K32": [r for r in rows if r["loopmap_iterations"] == 32],
    }
    return {name: balanced_stats(subset) for name, subset in groups.items()}


def print_balanced():
    print(
        "v0.4 vs Balanced · RTX PRO 6000 · seconds / AUC@5 / depth % / points % / peak GiB"
    )
    for label, stats in balanced().items():
        print(
            label,
            stats["pairs"],
            f"{stats['speedup']:.2f}x",
            *(
                f"{m} "
                + " / ".join(
                    f"{stats[m][k]:.3f}"
                    for k in ("seconds", "auc5", "depth_pct", "points_pct", "peak_gib")
                )
                for m in METHODS
            ),
        )


def long_sequences(dataset, filename, scene_count):
    rows = read(filename, ("auc3", "depth_pct", "peak_gib"))
    sizes = (100, 128, 256)
    with (RESULTS / "first_call.csv").open(encoding="utf-8") as f:
        cached = {
            r["scene"]: r["rgb_sha256"]
            for r in csv.DictReader(f)
            if r["dataset"] == dataset and r["views"] == "100"
        }
    require(len(cached) == scene_count, f"Unexpected scene count for {dataset}")
    expected = {(s, n) for s in cached for n in sizes}
    if dataset == "tav2_wb":
        expected.remove(("DesertGasStation", 256))  # Only 226 distinct frames.
    complete(rows, ("scene", "views"), expected)
    require(len({r["rgb_sha256"] for r in rows}) == len(rows), "Duplicate input")
    for r in rows:
        require(r["dataset"] == dataset and r["first"] in METHODS, "Bad pair")
        if r["views"] == 100:
            require(r["rgb_sha256"] == cached[r["scene"]], "Cached input changed")
    equal = [r for r in rows if r["loopmap_iterations"] == r["faster_iterations"]]
    capped = [r for r in equal if r["loopmap_iterations"] == 32]
    print(f"Long sequences on {dataset} · prototype vs Balanced · RTX PRO 6000")
    for size in sizes:
        report(str(size), [r for r in rows if r["views"] == size])
    report("All", rows)
    report("Equal iterations", equal)
    report("Both at 32", capped)
    print(
        "Worst changes",
        f"AUC@3 {min(r['faster_auc3'] - r['loopmap_auc3'] for r in rows):+.2f},",
        f"depth {max(r['faster_depth_pct'] - r['loopmap_depth_pct'] for r in rows):+.3f} pp",
    )
    if dataset == "scannetppv2":
        require(
            len(capped) == 35
            and all(r["faster_auc3"] > r["loopmap_auc3"] for r in capped),
            "Full-budget camera results changed",
        )
    return rows


if __name__ == "__main__":
    print_balanced()
    scan = long_sequences("scannetppv2", "long_scannet.csv", 30)
    tartan = long_sequences("tav2_wb", "long_tartanair.csv", 5)
    speedup = report("Long combined", scan + tartan)
    require(round(speedup, 2) == 1.53, "Long-sequence headline changed")
    print("Archived v0.3 results follow")
    audit()
