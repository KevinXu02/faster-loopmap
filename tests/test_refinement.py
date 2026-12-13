"""The blog should show paired gains and retain both stopping safeguards."""

import json
from pathlib import Path
from statistics import fmean

import pytest

from benchmarks.late_exit import short_window
from benchmarks.refinement_report import summarize, web_data

ROOT = Path(__file__).resolve().parents[1]


def test_camera_window(monkeypatch):
    import torch

    from faster_loopmap import ensemble

    monkeypatch.setattr(ensemble, "suffix_length", lambda *_: 3)
    cameras = [torch.zeros(1)] * 3
    for step in range(3, 34):
        signals = [0.7] * (step - 1)
        assert short_window(cameras, (), signals) == (5 <= step <= 8)
        assert ensemble.may_exit(cameras, (), signals) == (5 <= step <= 31)
    assert not ensemble.may_exit(cameras, (), [0.81] * 12)
    assert not ensemble.may_exit(cameras, (), [0.5] * 11 + [0.56])
    assert not ensemble.may_exit(cameras[:2], (), [0.5] * 12)


def test_refinement_data():
    report = json.loads((ROOT / "results/iteration-ablation.json").read_text())
    js = (ROOT / "web/refinement-data.js").read_text()
    assert json.loads(js.split(" = ", 1)[1].strip()[:-1]) == web_data(
        report["groups"]
    )
    samples = report["samples"]
    assert len({s["rgb_sha256"] for s in samples}) == len(samples) == 35
    for ds, group in report["groups"].items():
        rows = [
            s for s in samples if ds == "all" or s["scene"].startswith(ds + "-")
        ]
        assert summarize(rows) == group
        for policy, trace in group["trace"].items():
            for metric, result in trace.items():
                scores = [
                    [v[metric] for v in row["trace"][policy]] for row in rows
                ]
                for i in range(8):
                    assert result["mean"][i] == pytest.approx(
                        fmean(r[i] for r in scores)
                    )
                    if i:
                        assert result["improved"][i] == sum(
                            (
                                r[i] > r[i - 1]
                                if metric == "auc3"
                                else r[i] < r[i - 1]
                            )
                            for r in scores
                        )


def test_native_late_exit():
    report = json.loads((ROOT / "results/late-exit.json").read_text())
    assert all(report["checked"].values())
    changed = []
    for dataset in report["datasets"].values():
        for row in dataset["scenes"]:
            a, b = (row["methods"][m] for m in ("oneshot", "extended"))
            if a["passes"] == b["passes"]:
                assert a == b
            else:
                assert b["exit_reason"] == "camera"
                assert 10 <= b["passes"] < a["passes"]
                assert b["decision_residual"] <= 0.8
                changed.append(b["passes"])
    assert sorted(changed) == [11, 14, 17, 21, 23]
