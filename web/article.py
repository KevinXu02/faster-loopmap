"""Derive the timing control and the small accuracy table from audited files."""

import json
from pathlib import Path

ROOT = Path(__file__).parent
RESULTS = ROOT.parent / "results"


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text())


def film(record):
    clips = []
    for scene in record["scenes"]:
        methods = {}
        for name, r in scene["methods"].items():
            methods[name] = [
                [
                    t,
                    err["rotation_median_deg"],
                    err["translation_median_deg"],
                    100 * err["depth_abs_rel"],
                ]
                for t, err in zip(r["seconds"], r["scores"], strict=True)
            ]
        clips.append(dict(scene=scene["scene"], methods=methods))
    return clips


def chapter_starts(record):
    """Derive seek targets from the actual edit, including pauses and holds."""
    frames = [record["drive"]["frames"]]
    frames.extend(clip["frames"] for clip in record["scenes"])
    return [sum(frames[:i]) / record["fps"] for i in range(len(frames) + 1)]


def quality(group):
    """Project the unrounded paired measurements into a small table."""
    metrics = ("pose_auc_5", "z_depth_abs_rel", "pointmaps_abs_rel")

    def values(data):
        return [data[k] * (1 if k == "pose_auc_5" else 100) for k in metrics]

    return {
        "count": group["count"],
        "timed": group["timed_sets"],
        "speedup": group["speedup"],
        "loopmap": values(group["methods"]["adaptive"]),
        "ours": values(group["methods"]["oneshot"]),
        "delta": values(group["delta"]),
    }


def quality_table(full):
    sizes = [2, 4, 8, 16, 24, 32, 50, 100]
    if (
        full["views"] != sizes
        or full["cap"] != 32
        or not full["reference_checked"]
        or full["sets_per_scene"] != 10
    ):
        raise ValueError("Expected audited results at all eight input sizes")

    def pool(group, n):
        datasets = group.get("by_dataset") or group["datasets"]
        totals = group.get("totals") or group
        if totals["count"] != 480 * n:
            raise ValueError("Missing scene or sampler offset")
        rows = {}
        for name, count in (("eth3d", 13), ("scannetppv2", 30), ("tav2_wb", 5)):
            row = datasets[name]
            if row["count"] != count * n * 10:
                raise ValueError(f"Incomplete coverage for {name}")
            rows[name] = quality(row)
        rows["all"] = quality(totals)
        return rows

    result = dict(full=pool(full, 8), long=pool(full["long"], 5))
    for n in sizes[3:]:
        result[str(n)] = pool(full["by_view"][str(n)], 1)
    return result


def export():
    speed = read("oneshot-startup")
    accuracy = read("gate-transfer")
    old = {(r["scene"], r["views"]): r for r in read("startup")}
    quality = read("oneshot-quality")
    cases = []
    for row in speed:
        scene, n = row["scene"], row["views"]
        before = old[scene, n]
        if not row["oneshot"] or row["input_sha256"] != before["input_sha256"]:
            raise ValueError("Different inputs or attention backend")
        metrics = quality[f"{scene}-{n}"]
        for method, scores in metrics.items():
            if any(
                t["sha256"] != scores["sha256"] for t in row["records"][method]
            ):
                raise ValueError("First-call and scored predictions differ")
        cases.append(
            dict(
                scene=scene,
                views=n,
                cold=row["cold"]["first_s"],
                quality={
                    m: dict(auc=v["auc3_pct"], depth=100 * v["depth_abs_rel"])
                    for m, v in metrics.items()
                },
                original=before["medians"]["fused"]["first_s"],
                **row["medians"],
            )
        )
    if len(cases) != 6:
        raise ValueError("Incomplete startup study")
    table = []
    gates = []
    for ds in ("scannetppv2", "tav2_wb"):
        group = accuracy["datasets"][ds]
        methods = group["methods"]
        paired = group["paired"]["oneshot_minus_adaptive"]
        table.append(
            dict(
                ds=ds,
                n=group["count"],
                views=accuracy["views"],
                before=methods["adaptive"]["passes"],
                after=methods["oneshot"]["passes"],
                auc=paired["delta_auc5"],
                depth=paired["delta_depth_pp"],
                xyz=paired["delta_xyz_pp"],
            )
        )
        points = []
        for r in group["scenes"]:
            orig, last, avg, fast = (
                r["methods"][m]
                for m in (
                    "adaptive",
                    "adaptive-gate-last",
                    "adaptive-gate",
                    "oneshot",
                )
            )
            if last["passes"] != avg["passes"] or r["unique_views"] != 64:
                raise ValueError("Gate comparison is not paired")
            points.append(
                [
                    orig["passes"],
                    last["passes"],
                    avg["pose_auc_5"] - last["pose_auc_5"],
                    fast["passes"],
                ]
            )
        gates.extend(sorted(points))
    views = read("view-transfer")
    stats = views["by_views"]["96"]["matched_83"]
    coverage = [stats[k] for k in ("diverse", "diverse_with_self", "nearest")]
    gains = sorted(
        r["nearest"] - r["diverse"]
        for r in views["samples"]
        if r["views"] == 96
    )
    heads = read("head-transfer")["matched_83"]["by_views"]
    overlap = [
        [int(n), x["hits"]["mean"], x["missed"]["mean"]]
        for n, x in sorted(heads.items())
    ]
    if len(gates) != 35 or len(gains) != 83 or len(overlap) != 4:
        raise ValueError("Incomplete article comparisons")
    report = read("components")
    record = read("teaser")
    mix = read("head-mix")
    variants = {
        **mix["groups"],
        "tav2_wb_100": mix["tartanair_100"],
    }
    data = dict(
        film=film(record),
        chapters=chapter_starts(record),
        components={k: report[k] for k in ("tables", "groups")},
        headMix={
            key: {"methods": group["methods"], "n": group["count"]}
            for key, group in variants.items()
        },
        cases=cases,
        table=table,
        full=quality_table(read("full")),
        gates=gates,
        coverage=coverage,
        gains=gains,
        overlap=overlap,
    )
    (ROOT / "article-data.js").write_text(
        "const MEASURED = "
        + json.dumps(data, indent=2, allow_nan=False)
        + ";\n"
    )


if __name__ == "__main__":
    export()
