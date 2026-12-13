"""Keep the curve tied to the same matched pairs across all outputs."""

import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import pytest

from benchmarks.scale import VIEWS, cohort, jobs
from benchmarks.scale_report import check, point, report

ROOT = Path(__file__).resolve().parents[1]


def test_matching_plan():
    schedule = list(jobs())
    assert len(schedule) == 245
    assert len(set(cohort())) == 35
    assert set((k, n) for k, n, _ in schedule) == {
        (name, v) for name in cohort() for v in VIEWS
    }
    assert Counter(n for _, n, _ in schedule) == {n: 35 for n in VIEWS}
    for n in VIEWS:
        assert sum(first for _, v, first in schedule if v == n) in (17, 18)


def test_ratio_of_means_and_mean_ratio():
    # A short and a long call must not contribute equally to total runtime.
    def pair(a, b):
        def timing(t):
            return dict(
                first_s=t,
                total_s=t + 1,
                passes=5,
                quality={"auc3_pct": 90, "depth_abs_rel": 0.01},
            )

        return {"methods": {"adaptive": timing(a), "fused": timing(b)}}

    summary = point(32, [pair(1, 2), pair(9, 3)])
    assert summary["speedup"] == pytest.approx(2)
    assert summary["total_speedup"] == pytest.approx(12 / 7)
    assert summary["mean_ratio"] == pytest.approx(1.75)
    assert summary["wins"] == 1


def test_measured_curve():
    def load(key):
        return json.loads((ROOT / "results" / (key + ".json")).read_text())

    rows = load("scale-pairs")
    summary = load("scale")
    webpage = json.loads(
        (ROOT / "web/scale-data.js")
        .read_text()
        .removeprefix("const SCALING = ")
        .strip()
        .removesuffix(";")
    )
    assert summary == webpage == report(rows)
    assert len(rows) == len({r["rgb_sha256"] for r in rows}) == 245
    lookup = {(r["scene"], r["views"]): r for r in rows}
    for scene, n, first in jobs():
        r = lookup[scene, n]
        check(
            r,
            scene,
            n,
            first,
            [336, 512] if scene.startswith("scannetppv2") else [512, 512],
        )
    for point_data in summary["points"]:
        v = point_data["views"]
        methods = [r["methods"] for r in rows if r["views"] == v]
        for field, key in (
            ("first_s", "speedup"),
            ("total_s", "total_speedup"),
        ):
            b = fmean(r["adaptive"][field] for r in methods)
            a = fmean(r["fused"][field] for r in methods)
            assert point_data[key] == pytest.approx(b / a)
    for ds, count in (("scannetppv2", 30), ("tav2_wb", 5)):
        assert all(
            p["scenes"] == count for p in summary["datasets"][ds]["points"]
        )
    for prefix in ("", "total_"):
        base, faster = (
            sum(p[prefix + name] * p["scenes"] for p in summary["points"])
            for name in ("baseline_s", "faster_s")
        )
        assert summary["all_pairs"][prefix + "speedup"] == pytest.approx(
            base / faster
        )
    curve = load("teaser")["curve"]["points"]
    assert len(curve) == len(VIEWS)
    for shown, actual in zip(curve, summary["points"], strict=True):
        for key in ("views", "scenes", "speedup", "total_speedup"):
            assert shown[key] == actual[key]
        for key, value in shown.items():
            assert value == actual[key]


def test_corrupt_pair_rejected():
    pair = json.loads((ROOT / "results/scale-pairs.json").read_text())[0]
    meta = (
        pair["scene"],
        pair["views"],
        pair["order"][0] == "adaptive",
        pair["methods"]["adaptive"]["resolution"],
    )
    check(pair, *meta)
    pair["methods"]["fused"]["events"][0][1] = False
    with pytest.raises(ValueError, match="Triton"):
        check(pair, *meta)
    pair["methods"]["fused"]["events"][0][1] = True
    pair["methods"]["adaptive"]["total_s"] += 1.0
    with pytest.raises(ValueError, match="Inconsistent timer"):
        check(pair, *meta)
