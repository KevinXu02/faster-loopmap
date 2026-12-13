"""Exercise paired WAI accounting on a small synthetic directory tree."""

import hashlib
import json
from collections import defaultdict
from statistics import fmean

import pytest

from benchmarks import full_report as report

NAMES = {"eth3d": "ETH3D", "scannetppv2": "ScanNetPP"}
SCENES = ["eth3d/a", "eth3d/b", "scannetppv2/c"]
SIZES = (2, 16)


def write(path, value):
    path.write_text(json.dumps(value))


def record(ds, scene, n, seed, method):
    # In two views, different seeds may select the exact same ordered pair.
    group = 0 if n == 2 else seed
    ids = [f"{scene}/{group}/{i}" for i in range(n)]
    ours = method == "oneshot"
    row = dict(
        dataset=NAMES[ds],
        scene=scene,
        images=ids,
        size_hw=[4, 8] if ds == "eth3d" else [8, 8],
        unique_views=n,
        rgb_sha256=hashlib.sha256(report.encoded(ids)).hexdigest(),
        passes=6 if ours else 4,
        stopped=True,
        loop_seconds=1.0 if ours else 2.0,
        signals=[0.8, 0.6, 0.4, 0.3, 0.1] if ours else [0.8, 0.6, 0.1],
    )
    if ours:
        row.update(exit_reason="camera", averaged_cameras=3)
    if scene != "a" and seed == 0:
        row["loop_seconds"] = 50.0
    return row


@pytest.mark.parametrize("decision", [5, 9, 30, 31])
def test_camera_exit_reserves_last_dense_iteration(decision):
    row = record("eth3d", "a", 16, 0, "oneshot")
    row.update(passes=decision + 1, signals=[0.4] * (decision - 1) + [0.1])
    assert report.check_iteration(row, "oneshot", "test") == "camera"


@pytest.mark.parametrize(
    ("decision", "previous", "current"),
    [(4, 0.5, 0.4), (32, 0.5, 0.4), (9, 0.9, 0.81), (31, 0.3, 0.34)],
)
def test_camera_exit_rejects_invalid_window_or_residual(
    decision, previous, current
):
    row = record("eth3d", "a", 16, 0, "oneshot")
    signals = [0.4] * (decision - 3) + [previous, current, 0.1]
    row.update(passes=decision + 1, signals=signals)
    with pytest.raises(ValueError, match="Impossible camera stop"):
        report.check_iteration(row, "oneshot", "test")


def build(root, n, method, selected):
    path = root / report.sweep.run_name(n, method, 0)
    raw = path / "raw"
    raw.mkdir(parents=True)
    groups = defaultdict(list)
    for name in selected:
        ds, scene = name.split("/")
        groups[ds].append(scene)
    meta = dict(
        mode="loopmap",
        views=n,
        method=method,
        scenes=groups,
        sets_per_scene=10,
        max_steps=4 if method == "dense" else 32,
        adaptive=True,
        device="CPU fixture",
        torch="fixture",
        **report.pinned(),
        **report.source_hashes(),
    )
    if method != "dense":
        meta["seed_offset"] = 0
    write(path / "run.json", meta)
    summary = {}
    lines = []
    for ds, names in groups.items():
        scores = {s: {k: [] for k in report.METRICS} for s in [*names, "other"]}
        for seed in range(10):
            # The loader and raw results need not follow metadata order.
            for s in reversed(names):
                lines.append(json.dumps(record(ds, s, n, seed, method)))
                auc = {"a": 4, "b": 8, "c": 28}[s] + n + seed
                if method == "oneshot":
                    auc += seed - 3
                for k in report.METRICS:
                    scores[s][k].append(auc if k == "pose_auc_5" else 0.5)
        summary[ds] = {
            k: fmean(x for s in names for x in scores[s][k])
            for k in report.METRICS
        }
        write(raw / f"{ds}_per_scene_results.json", scores)
        write(raw / f"{ds}_avg_across_all_scenes.json", summary[ds])
    summary["Average"] = {
        k: fmean(summary[ds][k] for ds in groups) for k in report.METRICS
    }
    write(raw / "per_dataset_results.json", summary)
    write(path / "results.json", summary)
    (path / "sets.jsonl").write_text("\n".join(lines))
    return path


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(report.sweep, "scenes", lambda: SCENES)
    monkeypatch.setattr(report.full_sweep, "jobs", lambda: [(16, 0, SCENES)])
    return {m: build(tmp_path, 16, m, SCENES) for m in ("adaptive", "oneshot")}


def test_full_contract_with_reordered_scenes_and_legacy_inputs(
    tmp_path, monkeypatch
):
    root, prior = tmp_path / "new", tmp_path / "old"
    monkeypatch.setattr(report.sweep, "scenes", lambda: SCENES)
    monkeypatch.setattr(
        report.sweep, "jobs", lambda: [(n, "dense", 0, SCENES) for n in SIZES]
    )
    monkeypatch.setattr(
        report.full_sweep, "jobs", lambda: [(n, 0, SCENES) for n in SIZES]
    )
    for n in SIZES:
        build(prior, n, "dense", SCENES)
        for m in ("adaptive", "oneshot"):
            build(root, n, m, SCENES)
    result = report.compare(root, prior, SIZES)
    assert result["reference_checked"]
    assert len(result["samples"]) == result["totals"]["count"] == 60
    assert result["totals"]["timed_sets"] == result["totals"]["wins"] == 56
    assert result["totals"]["paired"]["seconds"]["wins"] == 56
    assert result["totals"]["repeated_inputs"] == 27
    assert result["totals"]["sets_with_repeats"] == 0
    assert result["totals"]["speedup"] == 2.0
    assert result["totals"]["methods"]["adaptive"]["mean_seconds"] == 2
    # ETH3D and ScanNet++ contribute equal weight despite different sizes.
    assert result["totals"]["methods"]["adaptive"]["pose_auc_5"] == 30.5
    assert result["long"]["totals"]["count"] == 30
    assert result["long"]["totals"]["repeated_inputs"] == 0
    assert result["long"]["totals"]["methods"]["adaptive"]["pose_auc_5"] == 37.5
    assert result["long"]["by_dataset"]["eth3d"]["count"] == 20
    data = result["by_view"][16]["datasets"]["eth3d"]
    a, b = data["scenes"]
    assert (a["scene"], b["scene"]) == ("a", "b")
    assert (a["timed_sets"], b["timed_sets"]) == (10, 9)
    assert a["methods"]["adaptive"]["pose_auc_5"] == 24.5
    assert b["methods"]["oneshot"]["exit_counts"] == {"camera": 10}
    assert b["methods"]["oneshot"]["passes"] == 6
    assert data["delta"]["pose_auc_5"] == 1.5
    paired = a["paired"]["pose_auc_5"]
    assert (paired["wins"], paired["ties"], paired["losses"]) == (6, 1, 3)
    assert paired["worst"]["seed_offset"] == 0
    assert paired["best"]["delta"] == 6
    row = result["samples"][0]
    assert set(report.METRICS) <= row["methods"]["adaptive"].keys()
    assert row["delta"]["pose_auc_5"] == -3
    assert row["rgb_sha256"] == result["samples"][1]["rgb_sha256"]
    assert json.loads(report.encoded(result))["views"] == list(SIZES)

    # Reversing the same images on both sides still fails the legacy check.
    for m in ("adaptive", "oneshot"):
        file = root / report.sweep.run_name(16, m, 0) / "sets.jsonl"
        records = [json.loads(line) for line in file.read_text().splitlines()]
        records[0]["images"].reverse()
        file.write_text("\n".join(map(json.dumps, records)))
    with pytest.raises(ValueError, match="Reference input mismatch"):
        report.compare(root, prior, SIZES)


@pytest.mark.parametrize(
    ("method", "field", "invalid"),
    [
        ("adaptive", "seed_offset", 1),
        ("adaptive", "ensemble_sha256", "0" * 64),
        ("oneshot", "stack_sha256", "0" * 64),
        ("oneshot", "code_sha256", "0" * 64),
        ("oneshot", "checkpoint_sha256", "0" * 64),
        ("oneshot", "benchmark_sha256", "0" * 64),
        ("oneshot", "device", "different machine"),
        ("oneshot", "sets_per_scene", 9),
    ],
)
def test_bad_metadata(runs, tmp_path, method, field, invalid):
    path = runs[method] / "run.json"
    write(path, {**report.load(path), field: invalid})
    with pytest.raises(ValueError):
        report.compare(tmp_path, sizes=[16])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"rgb_sha256": "a" * 64}, "Unmatched RGB"),
        ({"rgb_sha256": "invalid"}, "Invalid RGB"),
        ({"images": list(map(str, range(16)))}, "Unmatched image"),
        ({"signals": [0.5]}, "iteration history"),
        ({"scene": "a"}, "Missing or extra input"),
        ({"exit_reason": "cap"}, "stopping decision"),
    ],
)
def test_bad_set(runs, tmp_path, change, message):
    path = runs["oneshot"] / "sets.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0].update(change)
    path.write_text("\n".join(map(json.dumps, records)))
    with pytest.raises(ValueError, match=message):
        report.compare(tmp_path, sizes=[16])


def test_upstream_extra_scene_and_inconsistent_mean(runs, tmp_path):
    path = runs["adaptive"] / "raw/eth3d_per_scene_results.json"
    raw = report.load(path)
    raw["other"]["pose_auc_5"].append(1.0)
    write(path, raw)
    with pytest.raises(ValueError, match="Unexpected raw scene"):
        report.compare(tmp_path, sizes=[16])
    raw["other"]["pose_auc_5"].clear()
    raw["a"]["pose_auc_5"][0] += 1
    write(path, raw)
    with pytest.raises(ValueError, match="Inconsistent pose_auc_5"):
        report.compare(tmp_path, sizes=[16])


def test_no_timing_for_single_cold_set(runs):
    expected = {**report.pinned(), **report.source_hashes()}
    sides = {
        m: report.read_side(path, 16, SCENES, m, expected)
        for m, path in runs.items()
    }
    first = next(report.pairs(sides, 16, 0, None))
    assert first["speedup"] is None
    cold = report.summary([first])
    assert cold["timed_sets"] == 0 and cold["speedup"] is None
    assert cold["paired"]["seconds"] is None
    assert cold["methods"]["oneshot"]["mean_seconds"] is None


def test_reject_duplicate_scene_shard(runs, tmp_path):
    extra = tmp_path / "016/adaptive/01"
    extra.mkdir()
    (extra / "run.json").write_bytes(
        (runs["adaptive"] / "run.json").read_bytes()
    )
    with pytest.raises(ValueError, match="extra shard"):
        report.compare(tmp_path, sizes=[16])


def test_overall_summary_roundoff_and_shard_hash(runs, tmp_path):
    path = runs["oneshot"]
    before = report.shard_hash(path)
    raw = path / "raw/per_dataset_results.json"
    data = report.load(raw)
    data["Average"]["z_depth_abs_rel"] += 1e-10
    write(raw, data)
    result = report.compare(tmp_path, sizes=[16])
    assert before != result["shards"][1]["sha256"] == report.shard_hash(path)
    data["Average"]["z_depth_abs_rel"] += 0.01
    write(raw, data)
    with pytest.raises(ValueError, match="Inconsistent overall"):
        report.compare(tmp_path, sizes=[16])
