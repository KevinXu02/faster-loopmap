"""Audit the matched last-camera ablation and the combined 32-pass policy."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from .ensemble_report import HARD
from .exit_report import paired_records
from .report import NAMES, identifiers, load, read_run, summarize
from .sweep import scenes

STABLE = "adaptive-gate"
LAST = "adaptive-gate-last"
POLICIES = ("adaptive", STABLE, LAST, "stack")


def folder(root, method, shard=None, *, oneshot=False):
    base = root / (
        "oneeval" if oneshot else "stack" if method == "stack" else "avgtest"
    )
    return (
        base / "transfer" if shard is None else base / "hard" / str(shard)
    ) / method


def decisions(r):
    return r["passes"], r["signals"], r["stopped"], r.get("exit_reason")


def check_pair(ref, stable, last, stack):
    if decisions(stable) != decisions(last) or last["averaged_cameras"] != 1:
        raise ValueError("Different stopping decisions or last camera averaged")
    k = stable["passes"]
    if stable["signals"] != ref["signals"][: k - 1] or k > ref["passes"]:
        raise ValueError("Unexpected dense trajectory")
    if stable["exit_reason"] == "camera":
        if not 5 <= k <= 31 or stable["averaged_cameras"] < 3:
            raise ValueError("Bad early exit")
    elif k != ref["passes"]:
        raise ValueError("Changed fallback budget")
    for row in (stable, stack):
        if not 1 <= row["averaged_cameras"] <= max(1, row["passes"] - 2):
            raise ValueError("Bad window size")
        if (
            row["exit_reason"] not in ("camera", "latent", "cap")
            or len(row["signals"]) != row["passes"] - 1
        ):
            raise ValueError("Invalid exit records")
    if stack["exit_reason"] == "camera" and not 6 <= stack["passes"] <= 32:
        raise ValueError("Missing dense finish")


def delta_summary(pairs):
    # Only pose deltas above the numerical tolerance count as wins or losses.
    wins = sum(row["auc5"] > 1e-5 for row in pairs)
    losses = sum(row["auc5"] < -1e-5 for row in pairs)
    return dict(
        n=len(pairs),
        wins=wins,
        losses=losses,
        ties=len(pairs) - wins - losses,
        averaged=sum(row["averaged"] > 1 for row in pairs),
        delta_auc5=fmean(row["auc5"] for row in pairs),
        delta_depth_pp=fmean(row["depth_pp"] for row in pairs),
        delta_xyz_pp=fmean(row["xyz_pp"] for row in pairs),
        worst_auc5=min(pairs, key=lambda r: r["auc5"]),
        best_auc5=max(pairs, key=lambda r: r["auc5"]),
        worst_depth=max(pairs, key=lambda r: r["depth_pp"]),
    )


def compare(root, hard=False, previous=None, *, oneshot=False):
    policies = ("adaptive", "oneshot") if oneshot else POLICIES
    contrasts = (
        (("oneshot_minus_adaptive", "oneshot", "adaptive"),)
        if oneshot
        else (
            ("stable_minus_last", STABLE, LAST),
            ("stack_minus_adaptive", "stack", "adaptive"),
        )
    )
    views, repeats, offset = (64, 4, 4) if hard else (16, 2, 2)
    groups = (
        {i: [key] for i, key in enumerate(HARD)} if hard else {None: scenes()}
    )
    runs = defaultdict(list)
    timing = defaultdict(lambda: defaultdict(list))
    diffs = defaultdict(lambda: defaultdict(list))
    reference = None
    hashes = {}
    for shard, keys in groups.items():
        rows, scores = {}, {}
        for method in policies:
            path = folder(root, method, shard, oneshot=oneshot)
            details, records, raw = read_run(
                path, views, keys, repeats, method, 32
            )
            meta = load(path / "run.json")
            tag = (
                "stack_sha256"
                if method in ("stack", "oneshot")
                else "ensemble_sha256"
            )
            if hashes.setdefault(tag, meta[tag]) != meta[tag]:
                raise ValueError(f"Inconsistent source at {path}")
            if reference is None:
                reference = details
            if details != reference or meta["seed_offset"] != offset:
                raise ValueError(f"Unmatched settings at {path}")
            rows[method] = records
            if identifiers(records) != identifiers(rows["adaptive"]):
                raise ValueError(f"Unmatched ordered inputs at {path}")
            if previous is not None and method == (
                "adaptive" if oneshot else STABLE
            ):
                prior_path = (
                    previous / "hard" / str(shard)
                    if hard
                    else previous / "transfer"
                ) / method
                _, old, _ = read_run(
                    prior_path, views, keys, repeats, method, 32
                )
                if identifiers(records) != identifiers(old) or any(
                    decisions(a) != decisions(b)
                    or a.get("averaged_cameras") != b.get("averaged_cameras")
                    for a, b in zip(records, old, strict=True)
                ):
                    raise ValueError(f"Changed original gate at {path}")
            scores[method] = list(paired_records(path, records))
            runs[method].append((records, raw))
            seen = set()
            for row in records:
                shape = tuple(row["size_hw"])
                timing[method][NAMES[row["dataset"]]].append(
                    (row, shape in seen)
                )
                seen.add(shape)
        for i, ref in enumerate(rows["adaptive"]):
            if oneshot:
                row = rows["oneshot"][i]
                if (
                    row["exit_reason"] == "camera"
                    and not 6 <= row["passes"] <= 32
                    or not 1 <= row["averaged_cameras"] <= row["passes"] - 2
                    or len(row["signals"]) != row["passes"] - 1
                ):
                    raise ValueError("Invalid one-shot trace")
            else:
                check_pair(*(rows[m][i] for m in POLICIES))
            for label, method, baseline in contrasts:
                a, b = scores[method][i], scores[baseline][i]
                diffs[label][NAMES[ref["dataset"]]].append(
                    dict(
                        scene=ref["scene"],
                        group=i,
                        averaged=rows[method][i]["averaged_cameras"],
                        auc5=a["pose_auc_5"] - b["pose_auc_5"],
                        depth_pp=100
                        * (a["z_depth_abs_rel"] - b["z_depth_abs_rel"]),
                        xyz_pp=100
                        * (a["pointmaps_abs_rel"] - b["pointmaps_abs_rel"]),
                    )
                )
    stats = {m: summarize(items, views) for m, items in runs.items()}
    for method, s in stats.items():
        s["speedup"] = stats["adaptive"]["seconds"] / s["seconds"]
        s["timing"] = {}
        for key, data in timing[method].items():
            times = [r["loop_seconds"] for r, warm in data if warm]
            total = sum(times)
            s["timing"][key] = dict(
                count=len(data),
                timed=len(times),
                seconds=total,
                mean_seconds=fmean(times),
                passes=fmean(r["passes"] for r, _ in data),
                exits=sum(r.get("exit_reason") == "camera" for r, _ in data),
                exit_counts=dict(
                    Counter(r.get("exit_reason", "upstream") for r, _ in data)
                ),
                speedup=stats["adaptive"]["timing"][key]["seconds"] / total
                if method != "adaptive"
                else 1.0,
            )
    return dict(
        metadata={**reference, **hashes},
        views=views,
        sets_per_scene=repeats,
        seed_offset=offset,
        checked_previous_gate=previous is not None and not oneshot,
        checked_previous_baseline=previous is not None and oneshot,
        policies=stats,
        paired={
            label: {ds: delta_summary(pairs) for ds, pairs in items.items()}
            for label, items in diffs.items()
        },
    )


def build(root, previous=None, *, oneshot=False):
    out = {
        label: compare(root, hard, previous, oneshot=oneshot)
        for label, hard in (("transfer", False), ("hard", True))
    }
    if out["transfer"]["metadata"] != out["hard"]["metadata"]:
        raise ValueError("Mismatched configurations between view counts")
    groups = [part["policies"] for part in out.values()]
    seconds = {m: sum(g[m]["seconds"] for g in groups) for m in groups[0]}
    out["total"] = dict(
        sets=sum(g["adaptive"]["sets"] for g in groups),
        timed=sum(g["adaptive"]["timed_sets"] for g in groups),
        seconds=seconds,
        speedup={m: seconds["adaptive"] / v for m, v in seconds.items()},
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--oneshot", action="store_true")
    args = p.parse_args()
    data = build(args.root, args.previous, oneshot=args.oneshot)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data["total"])
