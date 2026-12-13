"""Check the English summary against the same report as the full dashboard."""

import json
from pathlib import Path

import pytest

from web.article import quality_table

ROOT = Path(__file__).resolve().parents[1]


def test_blog_table():
    report = json.loads((ROOT / "results/full.json").read_text())
    content = (ROOT / "web/article-data.js").read_text()
    published = json.loads(
        content.removeprefix("const MEASURED = ").strip().removesuffix(";")
    )["full"]
    assert set(published) == {"full", "long", "16", "24", "32", "50", "100"}
    assert published == quality_table(report)
    assert published["full"]["all"]["count"] == 3840
    assert published["long"]["all"]["count"] == 2400
    for key, rows in published.items():
        block = (
            report
            if key == "full"
            else report["long"]
            if key == "long"
            else report["by_view"][key]
        )
        for ds, row in rows.items():
            if ds == "all":
                r = block.get("totals", block)
            else:
                r = (block.get("by_dataset") or block["datasets"])[ds]
            assert row["timed"] == r["timed_sets"]
            assert row["speedup"] == pytest.approx(
                r["methods"]["adaptive"]["seconds"]
                / r["methods"]["oneshot"]["seconds"]
            )
            for label, model in (("loopmap", "adaptive"), ("ours", "oneshot")):
                ref = r["methods"][model]
                assert row[label] == pytest.approx(
                    [
                        ref["pose_auc_5"],
                        100 * ref["z_depth_abs_rel"],
                        100 * ref["pointmaps_abs_rel"],
                    ]
                )
            assert row["delta"] == pytest.approx(
                [
                    a - b
                    for a, b in zip(row["ours"], row["loopmap"], strict=True)
                ]
            )
    with pytest.raises(ValueError):
        quality_table({**report, "reference_checked": False})
