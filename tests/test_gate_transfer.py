"""Coverage, pairing and report checks for the 64-view WAI evaluations."""

import hashlib
from pathlib import Path
from statistics import fmean

import pytest

from benchmarks import gate_transfer as gate
from benchmarks.report import METRICS, load

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_release_inputs_and_shards():
    report = load(RESULTS / "gate-transfer.json")
    assert report["views"] == 64 and report["max_steps"] == 32
    assert report["sets_per_scene"] == 1 and report["seed_offset"] == 0
    assert all(report["checked"].values())
    groups = report["datasets"]
    assert {d: g["count"] for d, g in groups.items()} == {
        "scannetppv2": 30,
        "tav2_wb": 5,
    }
    samples = {
        f"{d}/{s['scene']}": s["rgb_sha256"]
        for d in gate.DATASETS
        for s in groups[d]["scenes"]
    }
    keys = gate.cohort()
    shards = [keys[i :: gate.SHARDS] for i in range(gate.SHARDS)]
    assert sorted(s for shard in shards for s in shard) == sorted(samples)
    assert len(set(samples.values())) == report["count"] == 35
    ordered = "".join(samples.values()).encode()
    assert hashlib.sha256(ordered).hexdigest() == report["ordered_rgb_sha256"]
    # The latency curve instead subsamples each scene's 100-view draw.
    timings = {
        row["scene"]: row["rgb_sha256"]
        for row in load(RESULTS / "scale-pairs.json")
        if row["views"] == 64
    }
    assert len(timings) == len(samples)
    for scene, digest in samples.items():
        assert timings[scene.replace("/", "-")] != digest


@pytest.mark.parametrize("dataset", gate.DATASETS)
def test_release_scores_and_stops(dataset):
    group = load(RESULTS / "gate-transfer.json")["datasets"][dataset]
    scenes = group["scenes"]
    assert gate.by_dataset(scenes) == group
    deltas = []
    for scene in scenes:
        assert scene["unique_views"] == 64
        rows = scene["methods"]
        assert set(rows) == set(gate.METHODS)
        for row in rows.values():
            assert 1 <= row["executed_steps"] == row["passes"] <= 32
        last, stable = rows[gate.LAST], rows[gate.STABLE]
        assert last["averaged_cameras"] == 1
        for key in ("passes", "exit_reason", "stopped"):
            assert last[key] == stable[key]
        assert last["passes"] <= rows[gate.BASE]["passes"]
        deltas.append(stable["pose_auc_5"] - last["pose_auc_5"])
    for method in gate.METHODS:
        for metric in (*METRICS, "passes"):
            mean = fmean(s["methods"][method][metric] for s in scenes)
            assert group["methods"][method][metric] == pytest.approx(mean)
    paired = group["paired"]["stable_minus_last"]
    assert paired["delta_auc5"] == pytest.approx(fmean(deltas))
    assert paired["wins"] == sum(d > 1e-5 for d in deltas)
    assert paired["losses"] == sum(d < -1e-5 for d in deltas)
    assert paired["ties"] == sum(abs(d) <= 1e-5 for d in deltas)


@pytest.mark.parametrize(
    "method,key,message",
    [
        ("oneshot", "rgb", "RGB mismatch"),
        (gate.STABLE, "depth", "changed raw depth"),
        (gate.BASE, "depth", "Same-stop depth mismatch"),
    ],
)
def test_reject_changed_tensors(monkeypatch, method, key, message):
    row = dict(
        dataset="ScanNetPP",
        scene="sample",
        images=["a"],
        size_hw=[1, 1],
        unique_views=1,
        passes=4,
        stopped=True,
        signals=[1.0, 0.5, 0.2],
        exit_reason="latent",
        averaged_cameras=1,
    )

    def fake_load(path):
        if path.name == "run.json":
            return dict(seed_offset=0)
        digests = dict(rgb="input", depth="prediction")
        if path.parent.name == method:
            digests[key] = "changed"
        return dict(gate_transfer_sha256="code", hashes=[digests])

    monkeypatch.setattr(gate, "load", fake_load)
    monkeypatch.setattr(gate, "read_run", lambda *args: ({}, [row], {}))
    monkeypatch.setattr(gate, "paired_records", lambda *args: [{}])
    with pytest.raises(ValueError, match=message):
        gate.read_shard(Path("."), 0)
