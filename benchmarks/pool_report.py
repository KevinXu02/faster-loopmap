"""Pair 100-view cold calls and a separate MapAnything TartanAir check."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean, median

from . import full_report, pool_eval
from .head_mix_report import BASE, load_scene, summarize
from .report import METRICS, load, read_run
from .scale import cohort

METHODS = (BASE, "pool2", "pool4", "focus-pool", "pool7-exact")
WAI = (BASE, *pool_eval.METHODS)
# a4946ba used identical scoring and inference. Its CLI allowed only
# pool4 and focus-pool before we added pool7-exact to the same sweep.
ORIGINAL = "7ad58504f2c09ee0e80a90ade54c6a8733298010673720aada0823a24b7a95a9"


def local_summary(samples):
    result = summarize(samples, methods=METHODS)
    pairs = [s["methods"] for s in samples]
    for method, means in result["methods"].items():
        means["median_scene_speedup"] = median(
            p[BASE]["first_s"] / p[method]["first_s"] for p in pairs
        )
        equal = [p for p in pairs if p[BASE]["passes"] == p[method]["passes"]]
        means["same_iterations"] = len(equal)
        means["speedup_same_iterations"] = (
            sum(p[BASE]["first_s"] for p in equal)
            / sum(p[method]["first_s"] for p in equal)
            if equal
            else None
        )
    return result


def timing(source, scale):
    references = {r["scene"]: r for r in scale if r["views"] == 100}
    rows = [
        load_scene(source, scene, references[scene], 100, methods=METHODS)
        for scene in cohort()
    ]
    groups = {"all": local_summary(rows)}
    for name in ("scannetppv2", "tav2_wb"):
        groups[name] = local_summary(
            [r for r in rows if r["scene"].startswith(name + "-")]
        )
    groups["baseline_32"] = local_summary(
        [r for r in rows if r["methods"][BASE]["passes"] == 32]
    )
    return dict(groups=groups, samples=rows)


def check_input(expected, record):
    if (
        expected["rgb_sha256"] != record["rgb_sha256"]
        or expected["size_hw"] != record["size_hw"]
        or expected["unique_views"] != record["unique_views"]
        or expected["image_ids_sha256"]
        != hashlib.sha256(full_report.encoded(record["images"])).hexdigest()
    ):
        raise ValueError("Image mismatch with the full benchmark")


def quality_summary(rows):
    means = {}
    for method in WAI:
        means[method] = {
            key: fmean(r["methods"][method][key] for r in rows)
            for key in (*METRICS, "passes")
        }
        for key in ("pose_auc_5", "z_depth_abs_rel", "pointmaps_abs_rel"):
            deltas = [
                r["methods"][method][key] - r["methods"][BASE][key]
                for r in rows
            ]
            means[method]["delta_" + key] = fmean(deltas)
            means[method]["median_delta_" + key] = median(deltas)
    return dict(count=len(rows), methods=means)


def quality(source, full):
    if (
        full["protocol"]["camera_check_iterations_inclusive"] != [5, 31]
        or full["cap"] != 32
        or full["metadata"]["stack_sha256"]
        != full_report.source_hashes()["stack_sha256"]
    ):
        raise ValueError("Mismatched by-head control")
    refs = {
        (r["scene"], r["seed_offset"]): r
        for r in full["samples"]
        if r["dataset"] == "tav2_wb" and r["views"] == 100
    }
    if len(refs) != 50 or len({r["rgb_sha256"] for r in refs.values()}) != 50:
        raise ValueError("Expected 50 distinct TartanAir sets")
    rows = {}
    for (name, start), ref in refs.items():
        rows[name, start] = dict(
            scene=name,
            seed_offset=start,
            rgb_sha256=ref["rgb_sha256"],
            methods={
                BASE: {k: ref["methods"][BASE][k] for k in (*METRICS, "passes")}
            },
        )
    digest = pool_eval.source_digest()
    sources = set()
    for method, scene, start in pool_eval.tasks():
        path = source / method / scene / str(start)
        meta = load(path / "run.json")
        details, records, scores = read_run(
            path, 100, [scene], pool_eval.SETS, method, 32
        )
        allowed = {digest} if method == "pool7-exact" else {digest, ORIGINAL}
        if (
            meta["seed_offset"] != start
            or meta["pool_sha256"] not in allowed
            or any(v != full["metadata"][k] for k, v in details.items())
        ):
            raise ValueError(f"Protocol mismatch in {path}")
        sources.add(meta["pool_sha256"])
        full_report.check_scores(path, meta, scores)
        for i, record in enumerate(records):
            key = record["scene"], start + i
            check_input(refs[key], record)
            full_report.check_iteration(record, BASE, path)
            rows[key]["methods"][method] = dict(
                passes=record["passes"],
                **{m: scores["tav2_wb"][m][i] for m in METRICS},
            )
    samples = [rows[k] for k in sorted(rows)]
    groups = {
        "all": quality_summary(samples),
        "other_draws": quality_summary(
            [r for r in samples if r["seed_offset"]]
        ),
    }
    for name in sorted({r["scene"] for r in samples}):
        groups[name] = quality_summary(
            [r for r in samples if r["scene"] == name]
        )
    return dict(groups=groups, samples=samples, source_hashes=sorted(sources))


def build(source, scale, full):
    local = timing(source / "v100", scale)
    wai = quality(source / "wai", full)
    first = {r["rgb_sha256"] for r in wai["samples"] if not r["seed_offset"]}
    timing_ids = {
        r["rgb_sha256"]
        for r in local["samples"]
        if r["scene"].startswith("tav2_wb-")
    }
    if first != timing_ids:
        raise ValueError("Unexpected overlap between timing and quality inputs")
    return dict(
        protocol=dict(
            views=100,
            gpu="NVIDIA H200",
            schedule="Full first and last iterations. Camera checks at 5–31.",
            timing=(
                "One fresh process per variant per scene. CPU RGB after load "
                "to synchronized reconstruction. Triton cache hits only. "
                "Local AUC@3 and camera-scale depth AbsRel in percent."
            ),
            quality=(
                "MapAnything TartanAir WB, 10 draws per scene. Compare with "
                "the matching oneshot records in results/full.json. "
                "Depth AbsRel is a fraction. No timing from these runs. "
                "Draw 0 overlaps the timing study, draws 1–9 are separate."
            ),
            pool_sha256=pool_eval.source_digest(),
        ),
        timing=local,
        mapanything=wai,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    report = build(
        args.source,
        load(args.results / "scale-pairs.json"),
        load(args.results / "full.json"),
    )
    (args.results / "early-pool.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
