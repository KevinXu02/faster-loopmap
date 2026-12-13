"""Validate attention shares and their matched-scene summaries."""

import json
from collections import Counter
from pathlib import Path
from statistics import fmean, median

import pytest

from benchmarks.view_transfer_report import FIELDS, OUTDOOR, compute, key

ROOT = Path(__file__).resolve().parents[1] / "results"


def load(slug):
    return json.loads((ROOT / f"{slug}.json").read_text())


@pytest.mark.parametrize("n", [64, 96])
def test_matched_coverage(n):
    report = load("view-transfer")
    data = report["samples"]
    keys = {key(r): r["rgb_sha256"] for r in load("head-transfer")["samples"]}
    assert len(data) == len({key(d) for d in data}) == 166
    assert all(r["rgb_sha256"] == keys[key(r)] for r in data)
    rows = [r for r in data if r["views"] == n]
    assert len(rows) == 83
    counts = Counter(r["dataset"] for r in rows)
    assert counts["scannetppv2"] == 30 and counts["tav2_wb"] == 5
    stats = report["by_views"][str(n)]
    groups = [
        (stats["matched_83"], rows),
        (stats["outdoor_36"], [r for r in rows if r["dataset"] in OUTDOOR]),
    ]
    groups.extend(
        (stats["datasets"][ds], [r for r in rows if r["dataset"] == ds])
        for ds in counts
    )
    for observed, subset in groups:
        assert observed["n"] == len(subset)
        for method in FIELDS:
            assert observed[method] == pytest.approx(
                fmean(r[method] for r in subset)
            )
        for control in FIELDS[:2]:
            gains = [r["nearest"] - r[control] for r in subset]
            summary = observed["gain_over_" + control]
            assert summary["mean"] == pytest.approx(fmean(gains))
            assert summary["median"] == pytest.approx(median(gains))
            assert summary["wins"] == sum(g > 0 for g in gains)
    assert stats["matched_83"]["gain_over_diverse"]["wins"] == (
        83 if n == 64 else 82
    )


def test_transfer_rejects_wrong_rgb(tmp_path):
    row = load("view-transfer")["samples"][0]
    row["rgb_sha256"] = "bad"
    f = tmp_path / "mismatch.json"
    f.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Unmatched"):
        compute([f], load("head-transfer"))
