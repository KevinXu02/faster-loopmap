"""Compare terminal and averaged camera heads on exactly the same traces."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from loopmap.models.adaptive_stopping import AdaptiveStoppingConfig

from faster_loopmap.ensemble import average_cameras
from faster_loopmap.ensemble.window import WINDOWS, suffix_length

from .pose import PoseScore

STEPS = (1, 3, 5, 6, 7, 8, 12, 16, 24, 32)


def stop_step(signals):
    config = AdaptiveStoppingConfig()
    if config.patience != 1 or len(signals) != config.max_steps - 1:
        raise ValueError("Unexpected stopping configuration or trace length")
    hits = np.flatnonzero(signals < config.cutoff)
    return int(hits[0] + 2) if hits.size else config.max_steps


@torch.inference_mode()
def score_trace(trace):
    size = tuple(int(x) for x in trace["hw"])
    encoded = torch.from_numpy(trace["encoded"])
    stop = stop_step(trace["signals"].reshape(-1))
    if len(encoded) != 32 or not torch.isfinite(encoded).all():
        raise ValueError("Incomplete trace")
    score = PoseScore(trace["c2w"], trace["hops"])
    scores = {}
    for k in sorted(set(STEPS) | {stop}):
        cache = {}
        for policy in ("last", *WINDOWS):
            n = 1
            if k > 3 and policy != "last":
                n = suffix_length(encoded[2:k], size, policy)
            if n not in cache:
                c2w, _ = average_cameras(encoded[k - n : k], size)
                cache[n] = dict(steps=k, used=n, **score(c2w.numpy()))
            if k in STEPS:
                scores[f"{policy}-{k}"] = cache[n]
            if k == stop:
                scores[f"{policy}-adaptive"] = cache[n]
    return scores


def summarize(rows):
    if not rows:
        return None
    summary = {}
    for key in rows[0]["scores"]:
        method, k = key.split("-")
        scores = [r["scores"][key] for r in rows]
        avg = {name: fmean(s[name] for s in scores) for name in scores[0]}
        for label, base in (
            ("last", "last-" + k),
            ("default", "last-adaptive"),
            ("eight", "last-8"),
        ):
            deltas = np.array(
                [
                    r["scores"][key]["auc5"] - r["scores"][base]["auc5"]
                    for r in rows
                ]
            )
            avg[label + "_comparison"] = {
                "delta_auc5": float(deltas.mean()),
                "min": float(deltas.min()),
                "max": float(deltas.max()),
                "wins": int((deltas > 1e-5).sum()),
                "losses": int((deltas < -1e-5).sum()),
            }
        summary[key] = avg
    return {"count": len(rows), "scores": summary}


def summarize_groups(rows):
    return {
        "all": summarize(rows),
        "easy": summarize([x for x in rows if x["radius"] <= 2]),
        "hard": summarize([x for x in rows if x["radius"] >= 7]),
        "long": summarize([x for x in rows if x["views"] >= 64]),
        "long_hard": summarize(
            [x for x in rows if x["radius"] >= 7 and x["views"] >= 64]
        ),
        "hard_berlin": summarize(
            [x for x in rows if x["radius"] >= 7 and x["city"] == "berlin"]
        ),
        "hard_nyc": summarize(
            [x for x in rows if x["radius"] >= 7 and x["city"] == "nyc"]
        ),
    }


def analyze(root, partial=False):
    rows, unique = [], {}
    for city in ("berlin", "nyc"):
        files = sorted((root / city).glob("*.npz"))
        if not partial and [p.stem for p in files] != [
            f"{i:03}" for i in range(140)
        ]:
            raise ValueError(f"Incomplete {city} sweep")
        for path in files:
            with np.load(path, allow_pickle=False) as trace:
                key = (city, tuple(trace["indices"].tolist()))
                row = dict(
                    city=city,
                    sample=int(path.stem),
                    radius=int(trace["radius"]),
                    views=int(trace["views"]),
                )
                if key not in unique:
                    row["scores"] = score_trace(trace)
                    unique[key] = row
                else:
                    row["scores"] = unique[key]["scores"]
                rows.append(row)
    if not rows:
        raise ValueError("No traces found")
    print(len(rows), "profile/order entries,", len(unique), "unique")
    print(
        "Unique sets by radius:", Counter(x["radius"] for x in unique.values())
    )
    return {
        "unique": summarize_groups(list(unique.values())),
        "profile_weighted": summarize_groups(rows),
        "per_set": list(unique.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    result = analyze(args.root, args.partial)
    args.output.write_text(json.dumps(result, allow_nan=False) + "\n")
