"""Derive the timing control and the small accuracy table from audited files."""

import json
from pathlib import Path

ROOT = Path(__file__).parent
RESULTS = ROOT.parent / "results"


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text())


def export():
    speed = read("oneshot-startup")
    accuracy = read("oneshot")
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
    for label in ("transfer", "hard"):
        group = accuracy[label]
        dense, fast = (group["policies"][k] for k in ("adaptive", "oneshot"))
        for ds, metrics in fast["datasets"].items():
            ref = dense["datasets"][ds]
            t = fast["timing"][ds]
            table.append(
                dict(
                    ds=ds,
                    n=t["count"],
                    views=group["views"],
                    speed=t["speedup"],
                    auc=metrics["pose_auc_5"] - ref["pose_auc_5"],
                    depth=100
                    * (metrics["z_depth_abs_rel"] - ref["z_depth_abs_rel"]),
                )
            )
    data = dict(cases=cases, table=table, total=accuracy["total"])
    (ROOT / "article-data.js").write_text(
        "const MEASURED = "
        + json.dumps(data, indent=2, allow_nan=False)
        + ";\n"
    )


if __name__ == "__main__":
    export()
