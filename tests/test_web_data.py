"""Cross-check the browser payload against the independently pooled reports."""

import json
from collections import defaultdict
from pathlib import Path

import pytest

from web.export import DATASETS, METRICS

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads(
    (ROOT / "web/data.js")
    .read_text()
    .removeprefix("const BENCH = ")
    .strip()
    .removesuffix(";")
)


def test_website_paper_coverage():
    paper = DATA["paper"]
    assert len({r[0] for r in paper}) == 23
    assert sum(r[3] for r in paper) == 194127
    assert {r[-1] for r in paper} == set(range(26, 50)) - {44}
    assert all(0 <= a <= 100 for r in paper for a in r[4:8])


def test_website_metrics_and_times():
    def report(name):
        return json.loads((ROOT / "results" / (name + ".json")).read_text())

    sparse = report("mapanything")["by_view"]
    gate = report("early-exit")
    lookup = {}
    for views, profiles in sparse.items():
        if int(views) < 16:
            continue
        for method, summary in profiles.items():
            lookup["sparse", int(views), method] = summary
    for n, old, new in [
        (16, "camera-transfer", "transfer"),
        (64, "camera-hard", "hard"),
    ]:
        for study, source in (
            ("camera", report(old)),
            ("gate", gate[new]),
            ("combined", report("ablation")[new]),
            ("oneshot", report("oneshot")[new]),
        ):
            for method, summary in source["policies"].items():
                lookup[study, n, method] = summary
    groups = defaultdict(dict)
    scenes = defaultdict(list)
    for row in DATA["rows"]:
        if row["study"] not in (
            "sparse",
            "camera",
            "gate",
            "combined",
            "oneshot",
        ):
            continue
        key = row["study"], row["v"], row["m"]
        if row["scene"]:
            scenes[key, row["ds"]].append(row)
        else:
            assert row["ds"] not in groups[key]
            groups[key][row["ds"]] = row
    assert groups.keys() == lookup.keys()
    for key, summary in lookup.items():
        data = groups[key]
        assert sum(d["n"] for d in data.values()) == summary["sets"]
        assert sum(d["timed"] for d in data.values()) == summary["timed_sets"]
        assert sum(d["t"] * d["timed"] for d in data.values()) == pytest.approx(
            summary["seconds"], abs=0.00005
        )
        for ds, metrics in summary["datasets"].items():
            row = data[DATASETS[ds]]
            rows = scenes[key, row["ds"]]
            assert sum(x["n"] for x in rows) == row["n"]
            for name, metric in METRICS.items():
                expected = metrics[metric] * (
                    1 if name in ("a5", "ray") else 100
                )
                assert row[name] == pytest.approx(expected, abs=1e-6)
                weighted = sum(x[name] * x["n"] for x in rows) / row["n"]
                assert weighted == pytest.approx(expected, abs=1e-6)
            if "timing" in summary:
                assert row["gate"] == summary["timing"][ds]["exits"]


def test_displayed_view_counts():
    assert all(r["v"] >= 16 for r in DATA["rows"] if isinstance(r["v"], int))
    assert (
        sum(
            r["n"]
            for r in DATA["rows"]
            if r["study"] == "trace"
            and r["v"] == "all"
            and r["m"] == "last-adaptive"
        )
        == 134
    )


def test_oneshot_results():
    payload = json.loads(
        (ROOT / "web/article-data.js")
        .read_text()
        .removeprefix("const MEASURED = ")
        .strip()
        .removesuffix(";")
    )
    report = json.loads((ROOT / "results/gate-transfer.json").read_text())
    assert len(payload["table"]) == 2
    assert len(payload["gates"]) == 35
    assert len(payload["gains"]) == 83
    assert len(payload["overlap"]) == 4
    for row in payload["table"]:
        group = report["datasets"][row["ds"]]["methods"]
        old, new = (group[k] for k in ("adaptive", "oneshot"))
        assert row["views"] == 64
        assert row["before"] == old["passes"]
        assert row["after"] == new["passes"]
        assert row["auc"] == pytest.approx(
            new["pose_auc_5"] - old["pose_auc_5"]
        )
        for short, field in (
            ("depth", "z_depth_abs_rel"),
            ("xyz", "pointmaps_abs_rel"),
        ):
            assert row[short] == pytest.approx(100 * (new[field] - old[field]))
    cases = json.loads((ROOT / "results/oneshot-startup.json").read_text())
    assert len(cases) == len(payload["cases"]) == 6
    for item, r in zip(cases, payload["cases"], strict=True):
        assert item["oneshot"] and item["views"] >= 16
        assert item["cold"]["events"] == [["_norm_rope", False]] * 2
        for trial in [item["resized"], *item["records"]["fused"]]:
            assert trial["events"] == [["_norm_rope", True]] * 2
        assert item["resized"]["views"] != item["views"]
        for key in ("adaptive", "native", "fused"):
            assert r[key] == item["medians"][key]
