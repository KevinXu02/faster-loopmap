"""Check the full MapAnything dashboard against its audited report."""

import json
from pathlib import Path

import pytest

from web.export import full

ROOT = Path(__file__).resolve().parents[1]
VIEWS = [2, 4, 8, 16, 24, 32, 50, 100]
DATASETS = {
    "eth3d": "ETH3D",
    "scannetppv2": "ScanNet++ v2",
    "tav2_wb": "TartanAir v2 WB",
}
FIELDS = {
    "a5": ("pose_auc_5", 1),
    "ate": ("pose_ate_rmse", 100),
    "ray": ("ray_dirs_err_deg", 1),
    "depth": ("z_depth_abs_rel", 100),
    "di": ("z_depth_inlier_thres_103", 100),
    "point": ("pointmaps_abs_rel", 100),
    "pi": ("pointmaps_inlier_thres_103", 100),
    "k": ("passes", 1),
}


def test_full_pool_projection():
    """Small in-memory fixture, including a scene with no warm timing."""

    def summary(n, timed):
        methods = {}
        for i, name in enumerate(("adaptive", "oneshot")):
            methods[name] = dict(
                **{field: 0.25 for field, _ in FIELDS.values()},
                exit_counts={"camera": i},
                mean_seconds=(2 - i) if timed else None,
            )
        return dict(
            count=n,
            timed_sets=timed,
            sets_with_repeats=2,
            repeated_inputs=1,
            methods=methods,
        )

    def pool(n):
        return {
            "eth3d": dict(
                **summary(n, n - 1),
                scenes=[dict(scene="test", **summary(n, 0))],
            )
        }

    report = dict(
        views=VIEWS,
        cap=32,
        sets_per_scene=10,
        by_dataset=pool(80),
        long=dict(by_dataset=pool(50)),
        by_view={str(n): dict(datasets=pool(10)) for n in VIEWS},
    )
    rows = list(full(report))
    assert len(rows) == 7 * 2 * 2
    assert {r["v"] for r in rows} == {"all", "long", 16, 24, 32, 50, 100}
    for r in rows:
        assert r["n"] == {"all": 80, "long": 50}.get(r["v"], 10)
        assert r["gate"] == int(r["m"] == "oneshot")
        assert r["depth"] == 25 and r["ray"] == 0.25
        assert r["sets_with_repeats"] == 2 and r["repeated_inputs"] == 1
        if r["scene"]:
            assert r["timed"] == 0 and r["t"] is None
        else:
            assert r["t"] == (2 if r["m"] == "adaptive" else 1)
    with pytest.raises(ValueError, match="complete"):
        list(full({**report, "views": VIEWS[3:]}))


def test_published_full_dashboard():
    payload = json.loads(
        (ROOT / "web/data.js")
        .read_text()
        .removeprefix("const BENCH = ")
        .strip()
        .removesuffix(";")
    )
    rows = [r for r in payload["rows"] if r["study"] == "full"]
    path = ROOT / "results/full.json"
    if not path.exists():
        assert not rows
        pytest.skip("Full MapAnything report not yet generated")
    report = json.loads(path.read_text())
    assert report["views"] == VIEWS
    assert report["totals"]["count"] == 3840
    assert report["long"]["totals"]["count"] == 2400
    assert len(rows) == 7 * (48 + 3) * 2
    data = {(r["v"], r["ds"], r["scene"], r["m"]): r for r in rows}
    assert len(data) == len(rows)
    for view in ("all", "long", *VIEWS[3:]):
        if view in ("all", "long"):
            pool = report if view == "all" else report["long"]
            total, datasets = pool["totals"], pool["by_dataset"]
        else:
            total = report["by_view"][str(view)]
            datasets = total["datasets"]
            assert total["count"] == 480
        assert datasets.keys() == DATASETS.keys()
        for dataset, group in datasets.items():
            for entry in (group, *group["scenes"]):
                scene = entry.get("scene", "")
                key = view, DATASETS[dataset], scene
                for name in ("adaptive", "oneshot"):
                    r = data.pop((*key, name))
                    source = entry["methods"][name]
                    assert r["n"] == entry["count"]
                    assert r["timed"] == entry["timed_sets"]
                    for field in ("sets_with_repeats", "repeated_inputs"):
                        assert r[field] == entry[field]
                    assert r["gate"] == source["exit_counts"].get("camera", 0)
                    if r["timed"]:
                        assert r["t"] == pytest.approx(
                            source["seconds"] / r["timed"], abs=1e-7
                        )
                    else:
                        assert r["t"] is None
                    for short, (metric, scale) in FIELDS.items():
                        assert r[short] == pytest.approx(
                            source[metric] * scale, abs=1e-7
                        )
        totals = [r for r in rows if r["v"] == view and not r["scene"]]
        sides = {}
        for method in ("adaptive", "oneshot"):
            side = [r for r in totals if r["m"] == method]
            assert sum(r["n"] for r in side) == total["count"]
            assert sum(r["timed"] for r in side) == total["timed_sets"]
            for field in ("sets_with_repeats", "repeated_inputs"):
                assert sum(r[field] for r in side) == total[field]
            sides[method] = sum(r["t"] * r["timed"] for r in side)
        assert sides["adaptive"] / sides["oneshot"] == pytest.approx(
            total["speedup"], abs=1e-6
        )
    assert not data
