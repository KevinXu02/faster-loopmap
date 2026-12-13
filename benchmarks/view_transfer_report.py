"""Aggregate attention coverage across equally weighted scenes."""

import argparse
import json
from pathlib import Path
from statistics import fmean, median, quantiles

FIELDS = ("diverse", "diverse_with_self", "nearest")
OUTDOOR = {"sv_nature", "sv_street", "sv_waterfront"}


def key(row):
    return row["dataset"], row["scene"], row["views"]


def summarize(rows):
    result = {"n": len(rows)}
    for field in FIELDS:
        result[field] = fmean(r[field] for r in rows)
    for control in FIELDS[:2]:
        gains = [r["nearest"] - r[control] for r in rows]
        q1, _, q3 = quantiles(gains, method="inclusive")
        result["gain_over_" + control] = dict(
            mean=fmean(gains),
            median=median(gains),
            q1=q1,
            q3=q3,
            wins=sum(g > 0 for g in gains),
            ties=gains.count(0),
        )
    return result


def compute(files, heads):
    inputs = {
        key(r): r["rgb_sha256"]
        for r in heads["samples"]
        if r["dataset"] != "eth3d" and r["views"] in (64, 96)
    }
    if len(inputs) != 166 or len({k[:2] for k in inputs}) != 83:
        raise ValueError("Expected the same 83 scenes at 64 and 96 views")
    rows = []
    for file in files:
        r = json.loads(file.read_text())
        if inputs.pop(key(r), None) != r["rgb_sha256"]:
            raise ValueError(f"Unmatched or duplicate input in {file}")
        m = r["measurements"]
        if len(m) != 4 or any(len(p) != 5 for p in m):
            raise ValueError(f"Expected four passes of five layers in {file}")
        values = [v for p in m for v in p]
        if any(len(v) != 3 or not all(0 <= x <= 1 for x in v) for v in values):
            raise ValueError(f"Invalid coverage in {file}")
        if len(r["anchors"]) != 4 or any(
            len(a) != 25
            or len(set(a)) != 25
            or min(a) < 0
            or max(a) >= r["views"]
            for a in r["anchors"]
        ):
            raise ValueError(f"Invalid view indices in {file}")
        row = {k: r[k] for k in ("dataset", "scene", "views", "rgb_sha256")}
        for i, field in enumerate(FIELDS):
            row[field] = 100 * fmean(v[i] for v in values)
        rows.append(row)
    if inputs:
        raise ValueError(f"Missing {len(inputs)} paired inputs")
    rows.sort(key=key)
    by_views = {}
    for n in (64, 96):
        subset = [r for r in rows if r["views"] == n]
        outdoor = [r for r in subset if r["dataset"] in OUTDOOR]
        if len(outdoor) != 36:
            raise ValueError("Expected 36 outdoor clips")
        by_views[str(n)] = dict(
            matched_83=summarize(subset),
            outdoor_36=summarize(outdoor),
            datasets={
                ds: summarize([r for r in subset if r["dataset"] == ds])
                for ds in sorted({r["dataset"] for r in subset})
            },
        )
    return dict(
        protocol=dict(
            units=(
                "Percent of sampled patch queries' attention on all keys of "
                "the 25 selected views. Paired differences in percentage "
                "points."
            ),
            sampling=(
                "2 queries per view, 16 heads, 4 dense passes, 5 layers. "
                "Equal weight per scene."
            ),
            layers=[11, 12, 13, 15, 16],
            descriptors=(
                "Cosine similarity of mean patch keys at block zero on each "
                "pass."
            ),
            diverse="Farthest-first selection beginning with view zero.",
            diverse_with_self=(
                "Replace last anchor with query view when absent."
            ),
            nearest="Query view plus its 24 nearest neighbors.",
        ),
        by_views=by_views,
        samples=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compute(
        args.source.glob("*.json"), json.loads(args.heads.read_text())
    )
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
