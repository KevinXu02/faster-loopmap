"""Keep photo provenance, timing, and scores in sync with the gallery."""

import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.teaser.gallery_report import METHODS, SCENES, load, read_asset
from benchmarks.teaser.verify_photos import MANIFEST, verify

ROOT = Path(__file__).resolve().parents[1]


def test_original_photos():
    manifest = load(MANIFEST)
    assert {key: len(seq) for key, seq in manifest.items()} == SCENES
    unique = set()
    for frames in manifest.values():
        assert len({r["source"] for r in frames}) == len(frames)
        for i, row in enumerate(frames):
            assert row["index"] == i
            digest = bytes.fromhex(row["sha256"])
            assert len(digest) == 32 and digest not in unique
            unique.add(digest)
    assert len(unique) == 1920


def test_changed_photos_or_reversed_order_are_rejected():
    files = {"x/images/0000.JPG": b"one", "x/images/0001.JPG": b"two"}
    frames = [
        dict(index=i, source=f"{i}.JPG", sha256=hashlib.sha256(v).hexdigest())
        for i, v in enumerate(files.values())
    ]
    rows = [dict(r, file=f"images/{i:04d}.JPG") for i, r in enumerate(frames)]
    files["x/frames.json"] = json.dumps(rows).encode()
    verify(files.__getitem__, "x", frames)
    files["x/images/0001.JPG"] = b"other"
    with pytest.raises(ValueError, match="Image bytes"):
        verify(files.__getitem__, "x", frames)
    files["x/frames.json"] = json.dumps(rows[::-1]).encode()
    with pytest.raises(ValueError, match="Frame order"):
        verify(files.__getitem__, "x", frames)


@pytest.mark.parametrize("name", SCENES)
def test_published_states(name):
    asset = ROOT / f"web/cloud-{name}.js"
    data = read_asset(asset)
    result = load(ROOT / "results/gallery.json")[name]
    assert data["id"] == name
    assert data["views"] == result["views"] == SCENES[name]
    assert (
        result["asset_sha256"] == hashlib.sha256(asset.read_bytes()).hexdigest()
    )
    assert data["n"] == result["display_points"] > 0
    if name == "berlin":
        assert result["sky"] is None
    else:
        assert data["skySHA256"] == result["sky"]["sha256"]
        assert 0 < result["sky"]["fraction"] < 1
    final = []
    for method in METHODS:
        iterations = result["methods"][method]["iterations"]
        assert len(iterations) == 32
        pairs = zip(iterations, data["methods"][method], strict=True)
        previous = 0
        for index, (step, state) in enumerate(pairs, 1):
            assert step["iteration"] == index
            assert step["seconds"] == state["seconds"] > previous
            previous = step["seconds"]
            scores = state["scores"]
            assert step["auc5"] == scores.get(
                "viewer_auc5_pct", scores.get("auc5")
            )
            assert 0 <= step["auc5"] <= 100
            if name == "berlin":
                assert step["depth_pct"] == 100 * scores["depth_abs_rel"]
            else:
                assert step["ate_m"] == scores["ate_m"]
            if name == "kitti":
                assert step["depth_pct"] == scores["depth_pct"]
        final.append(iterations[-1])
    base, ours = final
    assert result["speedup"] == pytest.approx(base["seconds"] / ours["seconds"])
    assert result["delta"] == pytest.approx(
        {k: ours[k] - v for k, v in base.items()}
    )
