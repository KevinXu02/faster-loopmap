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
        for method, summary in profiles.items():
            lookup["sparse", int(views), method] = summary
    for n, old, new in [
        (16, "camera-transfer", "transfer"),
        (64, "camera-hard", "hard"),
    ]:
        for study, source in (("camera", report(old)), ("gate", gate[new])):
            for method, summary in source["policies"].items():
                lookup[study, n, method] = summary
    groups = defaultdict(dict)
    scenes = defaultdict(list)
    for row in DATA["rows"]:
        if row["study"] not in ("sparse", "camera", "gate"):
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
