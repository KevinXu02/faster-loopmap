"""Check matched traces and first calls, then export the article's curves."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from .components_report import validate
from .report import load
from .scale import cohort

TRACE = ("dense", "head", "hybrid", "avg2", "avg4", "grid", "grid2")
FINISH = {
    "fused4": "dense",
    "head+full": "head+full",
    "finish": "hybrid+full",
    "avg2+full": "avg2+full",
    "avg4+full": "avg4+full",
}
FIRST = (*FINISH, "oneshot", "late")
QUALITY = ("auc3", "depth_pct")


def read_scene(args, pair, reference):
    scene = pair["scene"]
    data = load(args.trace / (scene + ".json"))
    trace, timed = data["trace"], data["timed"]
    expected = set(TRACE) | {m + "+full" for m in TRACE if m != "dense"}
    if (
        data["scene"] != scene
        or data["gpu"] != "NVIDIA H200"
        or data["rgb_sha256"] != pair["rgb_sha256"]
        or data["rgb_sha256"] != reference["rgb_sha256"]
        or set(trace) != set(TRACE)
        or set(timed) != expected
    ):
        raise ValueError(f"Unpaired trace for {scene}")
    for m, values in trace.items():
        if len(values) != 8 or (
            m != "hybrid" and values[3]["sha256"] != timed[m]["sha256"]
        ):
            raise ValueError(
                f"Trace and separate decode disagree on {scene}/{m}"
            )
    for row in [r for rows in trace.values() for r in rows] + list(
        timed.values()
    ):
        if not (
            0 <= row["auc3"] <= 100
            and 0 <= row["depth_pct"] < math.inf
            and 0 < row.get("seconds", 1) < math.inf
        ):
            raise ValueError(f"Invalid measurement for {scene}")
    for m, old in (("dense", "fused4"), ("head", "head")):
        if timed[m]["sha256"] != reference["methods"][old]["sha256"]:
            raise ValueError(f"Original prediction changed on {scene}/{m}")
    fresh = {}
    for m in FIRST:
        record = load(args.first / scene / (m + ".json"))
        validate(record, m, pair, short_control=m == "oneshot")
        if (
            m == "late"
            and record["sha256"] != pair["methods"]["fused"]["sha256"]
        ):
            raise ValueError(f"Long-window output changed on {scene}")
        if (
            m in FINISH
            and m != "finish"
            and record["sha256"] != timed[FINISH[m]]["sha256"]
        ):
            raise ValueError(f"Warm/cold prediction mismatch for {scene}/{m}")
        fresh[m] = record
    base, late = fresh["oneshot"], fresh["late"]
    if (
        {r["order"] for r in fresh.values()} != set(range(len(FIRST)))
        or len({r["job"] for r in fresh.values()}) != 1
        or late["passes"] > base["passes"]
        or (
            late["passes"] == base["passes"]
            and late["sha256"] != base["sha256"]
        )
        or (late["passes"] < base["passes"] and late["passes"] < 10)
    ):
        raise ValueError(f"Inconsistent timing pair for {scene}")
    return dict(
        scene=scene,
        rgb_sha256=data["rgb_sha256"],
        trace={
            m: [{k: r[k] for k in QUALITY} for r in values]
            for m, values in trace.items()
        },
        warm={
            m: {k: r[k] for k in (*QUALITY, "seconds")}
            for m, r in timed.items()
        },
        first={
            m: {k: r[k] for k in (*QUALITY, "first_s", "passes")}
            for m, r in fresh.items()
        },
        hybrid_repeat=trace["hybrid"][3]["sha256"] == timed["hybrid"]["sha256"],
    )


def series(values, key):
    direction = 1 if key == "auc3" else -1
    rows = [[v[key] for v in scene] for scene in values]
    changes = [
        [direction * (b - a) for a, b in zip(r[:-1], r[1:], strict=True)]
        for r in rows
    ]
    return dict(
        mean=list(map(fmean, zip(*rows, strict=True))),
        improved=[None]
        + [sum(x > 0 for x in step) for step in zip(*changes, strict=True)],
        monotonic4=sum(min(r[:3]) > 0 for r in changes),
        monotonic8=sum(min(r) > 0 for r in changes),
        better8vs4=sum(direction * (r[7] - r[3]) > 0 for r in rows),
    )


def summarize(rows):
    def average(mode):
        return {
            m: {k: fmean(r[mode][m][k] for r in rows) for k in record}
            for m, record in rows[0][mode].items()
        }

    trace = {
        m: {k: series([r["trace"][m] for r in rows], k) for k in QUALITY}
        for m in TRACE
    }
    first = average("first")
    diffs = [
        {
            k: r["first"]["late"][k] - r["first"]["oneshot"][k]
            for k in first["late"]
        }
        for r in rows
    ]
    return dict(
        n=len(rows),
        trace=trace,
        warm=average("warm"),
        first=first,
        hybrid_repeat=sum(r["hybrid_repeat"] for r in rows),
        late_exit=dict(
            speedup=first["oneshot"]["first_s"] / first["late"]["first_s"],
            changed=sum(r["passes"] < 0 for r in diffs),
            losses=sum(r["auc3"] < 0 for r in diffs),
            worst_auc3=min(r["auc3"] for r in diffs),
            worst_depth_pp=max(r["depth_pct"] for r in diffs),
        ),
    )


def web_data(groups):
    return {
        ds: dict(
            n=g["n"],
            trace={m: g["trace"][m] for m in TRACE[:5]},
            methods={m: g["first"][m] for m in FINISH},
        )
        for ds, g in groups.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, default=Path("runs/grid-trajectory"))
    p.add_argument("--first", type=Path, default=Path("runs/stage"))
    p.add_argument(
        "--output", type=Path, default=Path("results/iteration-ablation.json")
    )
    p.add_argument("--web", type=Path, default=Path("web/refinement-data.js"))
    args = p.parse_args()
    ref = {
        r["scene"]: r for r in load(Path("results/components.json"))["samples"]
    }
    pairs = {
        r["scene"]: r
        for r in load(Path("results/scale-pairs.json"))
        if r["views"] == 64
    }
    if set(ref) != set(pairs) or set(ref) != set(cohort()) or len(ref) != 35:
        raise ValueError("Expected the same 35 scenes as the first-call study")
    rows = [read_scene(args, pairs[s], ref[s]) for s in sorted(ref)]
    groups = {"all": summarize(rows)}
    for ds in ("scannetppv2", "tav2_wb"):
        groups[ds] = summarize(
            [r for r in rows if r["scene"].startswith(ds + "-")]
        )
    data = dict(
        protocol=dict(
            views=64,
            gpu="NVIDIA H200",
            metrics=(
                "Continuous signed pose AUC@3 and camera-scaled depth "
                "AbsRel, both in percent."
            ),
            trace="Decode each of eight fixed iterations. No camera averaging.",
            warm=(
                "Four fixed iterations after the traces. Decode once at the "
                "end. +full replaces iteration four with full attention."
            ),
            first=(
                "New process per method with a persistent Triton cache. All "
                "fixed methods end with full attention. The adaptive pair "
                "differs only in the last eligible camera check (8 vs. 31)."
            ),
            finish_names=FINISH,
        ),
        groups=groups,
        samples=rows,
    )
    args.output.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    args.web.write_text(
        "const REFINEMENT = "
        + json.dumps(web_data(groups), allow_nan=False)
        + ";\n"
    )


if __name__ == "__main__":
    main()
