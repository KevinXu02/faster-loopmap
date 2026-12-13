"""Build a standalone benchmark viewer from the raw paired benchmark runs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from benchmarks import ablation
from benchmarks.exit_report import POLICIES, paired_records
from benchmarks.report import NAMES
from benchmarks.sweep import VIEWS, jobs, run_name

ROOT = Path(__file__).parent
DATASETS = {
    "eth3d": "ETH3D",
    "scannetppv2": "ScanNet++ v2",
    "tav2_wb": "TartanAir v2 WB",
}
METRICS = dict(
    a5="pose_auc_5",
    ate="pose_ate_rmse",
    ray="ray_dirs_err_deg",
    depth="z_depth_abs_rel",
    di="z_depth_inlier_thres_103",
    point="pointmaps_abs_rel",
    pi="pointmaps_inlier_thres_103",
)


def read(path):
    return json.loads(path.read_text())


def wai_metrics(raw):
    return {
        k: raw[m] * (1 if k in ("a5", "ray") else 100)
        for k, m in METRICS.items()
    }


def full(report):
    """Use the audited pools, including small inputs only in the full pool."""
    if (
        tuple(report["views"]) != VIEWS
        or report["sets_per_scene"] != 10
        or report["cap"] != 32
    ):
        raise ValueError("Expected the complete 32-iteration MapAnything run")
    pools = {
        "all": report["by_dataset"],
        "long": report["long"]["by_dataset"],
        **{
            int(n): group["datasets"]
            for n, group in report["by_view"].items()
            if int(n) >= 16
        },
    }
    for view, datasets in pools.items():
        for dataset, group in datasets.items():
            for entry in (group, *group["scenes"]):
                for method in ("adaptive", "oneshot"):
                    row = entry["methods"][method]
                    yield dict(
                        study="full",
                        v=view,
                        ds=DATASETS[dataset],
                        scene=entry.get("scene", ""),
                        m=method,
                        n=entry["count"],
                        timed=entry["timed_sets"],
                        sets_with_repeats=entry["sets_with_repeats"],
                        repeated_inputs=entry["repeated_inputs"],
                        gate=row["exit_counts"].get("camera", 0),
                        k=row["passes"],
                        t=row["mean_seconds"],
                        **wai_metrics(row),
                    )


def paired(report):
    """Keep the native 64-view quality audit separate from timed runs."""
    for dataset, group in report["datasets"].items():
        for entry in (group, *group["scenes"]):
            scene = entry.get("scene", "")
            for method, row in entry["methods"].items():
                yield dict(
                    study="paired",
                    v=report["views"],
                    ds=DATASETS[dataset],
                    scene=scene,
                    m=method,
                    n=report["sets_per_scene"] if scene else group["count"],
                    gate=int(row["exit_reason"] == "camera")
                    if scene
                    else row["exit_counts"].get("camera", 0),
                    k=row["passes"],
                    **wai_metrics(row),
                )


def wai(root):
    """Take original, ordered view sets, matching each to its raw result."""
    buckets = defaultdict(list)

    def add(path, study, method):
        meta = read(path / "run.json")
        rows = [
            json.loads(line)
            for line in (path / "sets.jsonl").read_text().splitlines()
        ]
        seen = set()
        for row, raw in zip(rows, paired_records(path, rows), strict=True):
            shape = tuple(row["size_hw"])
            sample = dict(
                k=row["passes"],
                gate=int(row.get("exit_reason") == "camera"),
                t=row["loop_seconds"] if shape in seen else None,
                **wai_metrics(raw),
            )
            seen.add(shape)
            ds = DATASETS[NAMES[row["dataset"]]]
            for scene in ("", row["scene"]):
                buckets[study, meta["views"], ds, scene, method].append(sample)

    for n, method, i, _ in jobs():
        if n < 16:
            continue
        add(root / "full" / run_name(n, method, i), "sparse", method)
    for method in POLICIES:
        add(root / "gate" / "transfer" / method, "gate", method)
        for i in range(3):
            add(root / "gate" / "hard" / str(i) / method, "gate", method)
    for method in ablation.POLICIES:
        for shard in (None, 0, 1, 2):
            add(ablation.folder(root, method, shard), "combined", method)
    for method in ("adaptive", "oneshot"):
        for shard in (None, 0, 1, 2):
            add(
                ablation.folder(root, method, shard, oneshot=True),
                "oneshot",
                method,
            )
    for folder in ("transfer", "camwai"):
        for path in sorted((root / folder).glob("*/run.json")):
            add(path.parent, "camera", path.parent.name)
    for (study, n, ds, scene, method), samples in buckets.items():
        timed = [s["t"] for s in samples if s["t"] is not None]
        yield dict(
            study=study,
            v=n,
            ds=ds,
            scene=scene,
            m=method,
            n=len(samples),
            timed=len(timed),
            gate=sum(s["gate"] for s in samples),
            t=fmean(timed) if timed else None,
            **{key: fmean(s[key] for s in samples) for key in ("k", *METRICS)},
        )


def local(results):
    for scene, methods in read(results / "camera-rooms.json")[
        "per_room"
    ].items():
        v = (
            128
            if scene.endswith("chain")
            else 96
            if scene in ("living_room", "study", "bedroom")
            else 64
        )
        ds = (
            "Hypersim"
            if scene.startswith("ai_")
            else "SMERF NYC"
            if scene.startswith("nyc_")
            else "SMERF Berlin"
        )
        for m, d in methods.items():
            yield dict(
                study="room",
                ds=ds,
                v=v,
                scene=scene,
                m=m,
                n=1,
                t=d["median_s"],
                k=d["passes"],
                a3=d["auc3"],
                a5=d["auc5"],
                far3=d.get("far_auc3"),
                depth=d["depth_abs_rel"] * 100,
                ate=d["ate_rmse"] * 100,
                mem=d["peak_gib"],
            )
    for key, info in read(results / "long.json").items():
        scene = key.rsplit("-", 1)[0]
        for m, d in zip(
            ("dense", "head", "hybrid"), info["methods"].values(), strict=True
        ):
            yield dict(
                study="long",
                ds="SMERF NYC" if scene.startswith("nyc") else "SMERF Berlin",
                scene=scene,
                m=m,
                n=1,
                v=info["views"],
                cap=info["cap"],
                t=d["median_s"],
                k=d["passes"],
                a3=d["auc3"],
                a5=d["auc5"],
                far3=d.get("far_auc3"),
                depth=d["depth_abs_rel"] * 100,
                ate=d["ate_rmse"] * 100,
                mem=d["peak_gib"],
            )
    for scene, info in read(results / "stack-long.json")["cases"].items():
        for method, raw in info["methods"].items():
            m = raw["metrics"]
            yield dict(
                study="chains",
                ds="SMERF NYC" if scene.startswith("nyc") else "SMERF Berlin",
                v=info["views"],
                cap=info["cap"],
                scene=scene,
                m=method,
                n=1,
                t=raw["median_s"],
                k=raw["runs"][-1]["passes"],
                a3=m["auc3_pct"],
                a5=m["auc5_pct"],
                far3=m.get("far_auc3_pct"),
                depth=m["depth_abs_rel"] * 100,
                ate=m["relative_ate_rmse"] * 100,
                mem=max(r["peak_gib"] for r in raw["runs"]),
            )
    for n, items in read(results / "fixed4-h200.json").items():
        if int(n) < 16:
            continue
        for m, r in items.items():
            yield dict(
                study="runtime",
                ds="H200",
                scene="",
                v=int(n),
                m=m,
                n=1,
                t=r["seconds"],
                mem=r["peak_allocated_gib"],
                reserved=r["peak_reserved_gib"],
            )


def traces(rows):
    for city in ("berlin", "nyc"):
        for band in ("all", "easy", "hard", "long"):
            subset = [
                r
                for r in rows
                if r["city"] == city
                and r["views"] >= 16
                and (
                    band == "all"
                    or (band == "easy" and r["radius"] <= 2)
                    or (band == "hard" and r["radius"] >= 7)
                    or (band == "long" and r["views"] >= 64)
                )
            ]
            for method in (
                "last-adaptive",
                "last-1",
                "last-4",
                "last-5",
                "last-8",
                "all-8",
                "stable-8",
                "last-16",
                "last-32",
                "all-32",
                "stable-32",
                "stable-adaptive",
                "adaptive-gate",
            ):
                if method not in subset[0]["scores"]:
                    continue
                records = [r["scores"][method] for r in subset]
                yield dict(
                    study="trace",
                    ds="SMERF " + ("Berlin" if city == "berlin" else "NYC"),
                    v=band,
                    scene="",
                    m=method,
                    n=len(records),
                    **{
                        short: fmean(s[metric] for s in records)
                        for short, metric in (
                            ("k", "steps"),
                            ("used", "used"),
                            ("a1", "auc1"),
                            ("a3", "auc3"),
                            ("a5", "auc5"),
                            ("a30", "auc30"),
                            ("far5", "far_auc5"),
                            ("ate", "center_error_pct"),
                        )
                    },
                )


def export(root):
    results = ROOT.parent / "results"
    records = [
        *wai(root),
        *local(results),
        *traces(read(root / "replay.json")),
        *paired(read(results / "gate-transfer.json")),
    ]
    if (results / "full.json").exists():
        records.extend(full(read(results / "full.json")))
    for r in records:
        for k, v in r.items():
            if isinstance(v, float):
                r[k] = round(v, 7)
    payload = dict(rows=records, paper=read(ROOT / "paper.json")["values"])
    text = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    (ROOT / "data.js").write_text("const BENCH = " + text + ";\n")
    print(len(records), "rows,", len(text), "characters")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    export(parser.parse_args().runs)
