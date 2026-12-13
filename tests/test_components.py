"""Independent consistency checks for the first-inference article tables."""

import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import pytest

from benchmarks.components import METHODS
from benchmarks.components_report import TABLES, validate

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_text())


def test_full_width_comparisons():
    report = load("components")
    pairs = {x["scene"]: x for x in load("scale-pairs") if x["views"] == 64}
    rows = report["samples"]
    assert len(rows) == len(pairs) == 35
    assert Counter(r["scene"] for r in rows) == Counter(pairs.keys())
    assert set(METHODS) == {m for t in TABLES.values() for m in t}
    assert len(METHODS) == 24
    for r in rows:
        pair = pairs[r["scene"]]
        assert r["rgb_sha256"] == pair["rgb_sha256"]
        assert set(r["methods"]) == set(METHODS)
        for method, m in r["methods"].items():
            raw = dict(
                m,
                scene=r["scene"],
                method=method,
                rgb_sha256=r["rgb_sha256"],
                views=64,
                gpu=report["protocol"]["gpu"],
            )
            validate(raw, method, pair)
        for a, b in [
            ("last", "stable"),
            ("all8", "last8"),
            ("stable8", "last8"),
        ]:
            assert r["methods"][a]["passes"] == r["methods"][b]["passes"]
            assert (
                r["methods"][a]["depth_sha256"]
                == r["methods"][b]["depth_sha256"]
            )
        for source, repeat in (("adaptive", "adaptive"), ("fused", "oneshot")):
            a = pair["methods"][source]["quality"]
            b = r["methods"][repeat]
            assert b["auc3"] == pytest.approx(a["auc3_pct"])
            assert b["depth_pct"] == pytest.approx(100 * a["depth_abs_rel"])
    html = (ROOT / "web/blog.html").read_text()
    payload = json.loads(
        (ROOT / "web/article-data.js")
        .read_text()
        .split(" = ", 1)[1]
        .strip()[:-1]
    )["components"]
    # The 64-view controls remain available in the benchmark data.
    assert html.count("data-comparison") == len(set(TABLES) - {"loop"}) + 1
    chapter = html.split('id="loop"', 1)[1].split("</section>", 1)[0]
    assert "data-comparison" not in chapter
    assert "AUC@5" in chapter
    gallery = load("gallery")
    routes = ("kitti", "lamar")
    for name, key in zip(("KITTI 00", "LaMAR LIN"), routes, strict=True):
        count = gallery[key]["views"]
        assert f"{name} <span>{count:,} photos</span>" in chapter
    body = chapter.split("<tbody>")[1].split("</tbody>")[0]
    body = body.replace("<strong>", "").replace("</strong>", "")
    assert body.count("<tr>") == 4
    for step in (4, 8, 16, 32):
        row = f'<tr><th scope="row">{step}</th>'
        for key in routes:
            trace = gallery[key]["methods"]["loopmap"]["iterations"]
            value = trace[step - 1]
            assert value["iteration"] == step
            row += (
                f"<td>{value['auc5']:.2f}</td><td>{value['seconds']:,.1f}</td>"
            )
        assert row + "</tr>" in body
    for section, methods in TABLES.items():
        assert f'id="{section}"' in html
        assert payload["tables"][section] == list(methods)
    for ds, n in [("all", 35), ("scannetppv2", 30), ("tav2_wb", 5)]:
        group = [
            r for r in rows if ds == "all" or r["scene"].startswith(ds + "-")
        ]
        assert len(group) == payload["groups"][ds]["n"] == n
        for method in METHODS:
            actual = payload["groups"][ds]["methods"][method]
            assert actual == report["groups"][ds]["methods"][method]
            for field in ("first_s", "passes", "auc3", "depth_pct"):
                assert actual[field] == pytest.approx(
                    fmean(r["methods"][method][field] for r in group)
                )


def test_reject_cache_miss_and_incorrect_inputs():
    pair = next(x for x in load("scale-pairs") if x["views"] == 64)
    m = dict(
        method="head",
        gpu="NVIDIA H200",
        scene=pair["scene"],
        rgb_sha256=pair["rgb_sha256"],
        views=64,
        first_s=3,
        auc3=80,
        depth_pct=5,
        passes=4,
        events=[["_norm_rope", False]],
    )
    with pytest.raises(ValueError, match="cache"):
        validate(m, "head", pair)
    m.update(events=[["_norm_rope", True]], rgb_sha256="bad")
    with pytest.raises(ValueError, match="Invalid input"):
        validate(m, "head", pair)
