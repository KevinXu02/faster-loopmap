"""Check all four untimed dashboard policies against the 64-view audit."""

import json
from pathlib import Path
from statistics import fmean

import pytest

from web.export import paired

ROOT = Path(__file__).resolve().parents[1]
AUDIT = json.loads((ROOT / "results/gate-transfer.json").read_text())
PAYLOAD = json.loads(
    (ROOT / "web/data.js")
    .read_text()
    .removeprefix("const BENCH = ")
    .strip()
    .removesuffix(";")
)
ROWS = [r for r in PAYLOAD["rows"] if r["study"] == "paired"]
METHODS = {"adaptive", "adaptive-gate-last", "adaptive-gate", "oneshot"}
METRICS = {
    "a5": ("pose_auc_5", 1),
    "ate": ("pose_ate_rmse", 100),
    "ray": ("ray_dirs_err_deg", 1),
    "depth": ("z_depth_abs_rel", 100),
    "di": ("z_depth_inlier_thres_103", 100),
    "point": ("pointmaps_abs_rel", 100),
    "pi": ("pointmaps_inlier_thres_103", 100),
    "k": ("passes", 1),
}


def test_paired_export_coverage():
    assert len(ROWS) == (35 + 2) * 4
    assert len({(r["ds"], r["scene"], r["m"]) for r in ROWS}) == len(ROWS)
    for row, generated in zip(ROWS, paired(AUDIT), strict=True):
        assert row["v"] == 64
        assert row["m"] in METHODS
        assert {"t", "x", "timed"}.isdisjoint(row)
        assert row == pytest.approx(generated, abs=1e-7)


@pytest.mark.parametrize(
    "key,label,count",
    [
        ("scannetppv2", "ScanNet++ v2", 30),
        ("tav2_wb", "TartanAir v2 WB", 5),
    ],
)
def test_paired_metrics_and_exits(key, label, count):
    group = AUDIT["datasets"][key]
    for method in METHODS:
        cells = {
            r["scene"]: r for r in ROWS if r["ds"] == label and r["m"] == method
        }
        summary = cells.pop("")
        assert summary["n"] == len(cells) == count
        for entry in group["scenes"]:
            row = cells[entry["scene"]]
            raw = entry["methods"][method]
            assert row["n"] == 1
            assert row["gate"] == int(raw["exit_reason"] == "camera")
            for short, (metric, factor) in METRICS.items():
                assert row[short] == pytest.approx(
                    raw[metric] * factor, abs=1e-7
                )
        source = group["methods"][method]
        assert summary["gate"] == source["exit_counts"].get("camera", 0)
        assert summary["gate"] == sum(r["gate"] for r in cells.values())
        for short, (metric, factor) in METRICS.items():
            expected = source[metric] * factor
            assert summary[short] == pytest.approx(expected, abs=1e-7)
            assert fmean(r[short] for r in cells.values()) == pytest.approx(
                expected, abs=1e-7
            )
