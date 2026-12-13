"""Check held-out sampler offsets, matched RGB groups and stopping decisions."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from .ensemble_report import HARD
from .report import (
    METRICS,
    NAMES,
    identifiers,
    load,
    read_run,
    summarize,
)
from .sweep import scenes

POLICIES = ("adaptive", "adaptive-stable", "stable", "adaptive-gate")


def by_dataset(records, results):
    """Keep warmups identical to the per-process report across datasets."""
    groups = defaultdict(list)
    seen = set()
    for r in records:
        size = tuple(r["size_hw"])
        groups[NAMES[r["dataset"]]].append((r, size in seen))
        seen.add(size)
    out = {}
    for key, pairs in groups.items():
        timed = [r["loop_seconds"] for r, ok in pairs if ok]
        out[key] = dict(
            count=len(pairs),
            timed=len(timed),
            seconds=sum(timed),
            passes=fmean(r["passes"] for r, _ in pairs),
            exits=sum(r.get("exit_reason") == "camera" for r, _ in pairs),
            metrics={k: fmean(v) for k, v in results[key].items()},
        )
    return out


def sample_signature(row):
    return row["dataset"], row["scene"], tuple(row["images"])


def paired_records(path, rows):
    """Attach upstream score vectors in original order within each scene."""
    raw = {}
    indices = Counter()
    for row in rows:
        key = NAMES[row["dataset"]]
        if key not in raw:
            raw[key] = load(path / "raw" / f"{key}_per_scene_results.json")
        scene = row["scene"]
        n = indices[key, scene]
        indices[key, scene] += 1
        yield {name: raw[key][scene][name][n] for name in METRICS}


def compare(root, prior, hard=False):
    n, repeats, offset = (64, 4, 4) if hard else (16, 2, 2)
    groups = [[k] for k in HARD] if hard else [scenes()]
    out = {}
    paths = {}
    pairings = {}
    previous = set()
    if prior is not None:
        previous = {
            sample_signature(json.loads(line))
            for line in prior.read_text().splitlines()
        }
    reference = None
    baselines = []
    checked = set()
    for policy in POLICIES:
        all_runs = []
        datasets = defaultdict(list)
        reason = Counter()
        paths[policy] = []
        for i, keys in enumerate(groups):
            path = (
                root / "hard" / str(i) if hard else root / "transfer"
            ) / policy
            steps = 8 if policy == "stable" else 32
            details, rows, metrics = read_run(
                path, n, keys, repeats, policy, steps, policy != "stable"
            )
            meta = load(path / "run.json")
            if meta["seed_offset"] != offset:
                raise ValueError(f"Wrong seed range at {path}")
            details["ensemble_sha256"] = meta["ensemble_sha256"]
            if reference is None:
                reference = details
            if reference != details:
                raise ValueError(f"Code or hardware mismatch at {path}")
            if policy == "adaptive":
                baselines.append(rows)
                checked.update(map(sample_signature, rows))
            if identifiers(rows) != identifiers(baselines[i]):
                raise ValueError(f"Unmatched inputs at {path}")
            for row, baseline in zip(rows, baselines[i], strict=True):
                k = row["passes"]
                if policy == "adaptive-stable" and k != baseline["passes"]:
                    raise ValueError("Ensembling changed the original stop")
                if policy == "adaptive-gate":
                    reason[row["exit_reason"]] += 1
                    if row["exit_reason"] == "camera":
                        if not 5 <= k <= 31 or not k <= baseline["passes"]:
                            raise ValueError("Bad camera exit")
                        if row["averaged_cameras"] < 3:
                            raise ValueError(
                                "Fewer than two stable transitions"
                            )
                    elif k != baseline["passes"]:
                        raise ValueError("Fallback changed the baseline budget")
                    if row["signals"] != baseline["signals"][: k - 1]:
                        raise ValueError("Different latent history")
            for key, stats in by_dataset(rows, metrics).items():
                datasets[key].append(stats)
            all_runs.append((rows, metrics))
            paths[policy].extend(
                zip(rows, paired_records(path, rows), strict=True)
            )
        stats = summarize(all_runs, n)
        stats["speedup"] = (
            out["adaptive"]["seconds"] / stats["seconds"] if out else 1.0
        )
        stats["exit_counts"] = dict(reason)
        for key, parts in datasets.items():
            count = sum(d["count"] for d in parts)
            timed = sum(d["timed"] for d in parts)
            seconds = sum(d["seconds"] for d in parts)
            info = dict(
                count=count,
                timed=timed,
                passes=sum(d["passes"] * d["count"] for d in parts) / count,
                exits=sum(d["exits"] for d in parts),
                seconds=seconds,
                mean_seconds=seconds / timed,
            )
            info["speedup"] = (
                out["adaptive"]["timing"][key]["seconds"] / seconds
                if out
                else 1.0
            )
            stats.setdefault("timing", {})[key] = info
        out[policy] = stats
    for method in ("adaptive-stable", "adaptive-gate", "stable"):
        changes = []
        for (base, ref), (row, score) in zip(
            paths["adaptive"], paths[method], strict=True
        ):
            changes.append(
                dict(
                    scene=base["scene"],
                    dataset=base["dataset"],
                    saved=base["passes"] - row["passes"],
                    exit=row.get("exit_reason"),
                    delta_auc5=score["pose_auc_5"] - ref["pose_auc_5"],
                    delta_depth_pp=100
                    * (score["z_depth_abs_rel"] - ref["z_depth_abs_rel"]),
                )
            )
        pairings[method] = dict(
            wins=sum(r["delta_auc5"] > 1e-5 for r in changes),
            losses=sum(r["delta_auc5"] < -1e-5 for r in changes),
            worst_auc5=min(changes, key=lambda r: r["delta_auc5"]),
            worst_depth=max(changes, key=lambda r: r["delta_depth_pp"]),
            reduced=sum(r["saved"] > 0 for r in changes),
        )
    return dict(
        metadata=reference,
        views=n,
        seed_offset=offset,
        sets_per_scene=repeats,
        distinct_inputs=len(checked),
        shared_ordered_inputs=len(checked & previous) if previous else None,
        policies=out,
        paired=pairings,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--previous", type=Path, help="Parent of transfer/ and camwai/"
    )
    args = p.parse_args()
    data = {}
    for group, old in (("transfer", "transfer"), ("hard", "camwai")):
        hist = (
            args.previous / old / "adaptive-32/sets.jsonl"
            if args.previous
            else None
        )
        data[group] = compare(args.root, hist, group == "hard")
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
