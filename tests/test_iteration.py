"""Audit the pass-by-pass film without rendering or running a model."""

import json
import math
import struct
from bisect import bisect_right
from itertools import pairwise
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
METHODS = {"loopmap": "adaptive", "faster": "fused"}
ERRORS = {"rotation_median_deg", "translation_median_deg", "depth_abs_rel"}
# Input views, playback rate, early exit reason and cameras averaged.
SHOTS = {
    "nyc_living_room": (64, 2, "camera", 1),
    "study": (96, 3, "camera", 18),
    "ai_031_008": (64, 1, "latent", 3),
}


def load(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


@pytest.mark.parametrize("name", SHOTS)
def test_recorded_predictions(name):
    views, _, reason, cameras = SHOTS[name]
    shot = next(s for s in load("teaser")["scenes"] if s["scene"] == name)
    assert shot["views"] == views
    assert set(shot["methods"]) == set(METHODS)
    quality = load("oneshot-quality")[f"{name}-{views}"]
    cases = {(r["scene"], r["views"]): r for r in load("oneshot-startup")}
    case = cases[name, views]
    assert case["oneshot"] and case["source_views"] == views
    for method, key in METHODS.items():
        trace = shot["methods"][method]
        assert trace["scene"] == name and trace["method"] == method
        assert trace["input_sha256"] == case["input_sha256"]
        assert trace["signals_match"] is True
        assert trace["exit_reason"] == (reason if key == "fused" else None)
        assert trace["averaged_cameras"] == (cameras if key == "fused" else 1)
        digest = trace["sha256"]
        assert digest == trace["replay_sha256"] == trace["reference_sha256"]
        assert digest == quality[key]["sha256"]
        trials = case["records"][key]
        assert len(trials) == 3
        expected = [["_norm_rope", True]] * 2 if key == "fused" else []
        for trial in trials:
            assert trial["method"] == key and trial["sha256"] == digest
            assert trial["events"] == trace["events"] == expected
            assert trial["gpu"] == trace["gpu"] == "NVIDIA H200"
            assert trial["views"] == trace["views"] == views
            assert trial["resolution"] == trace["resolution_hw"]
            assert trial["passes"] == trace["passes"]

        scores = trace["scores"]
        assert len(scores) == trace["passes"]
        for row in scores:
            assert set(row) == ERRORS
            assert all(math.isfinite(v) and v >= 0 for v in row.values())
        assert scores[-1] == {k: quality[key][k] for k in ERRORS}


def test_both_clocks_show_every_pass():
    film = load("teaser")
    fps = film["fps"]
    assert fps == 24
    assert [s["scene"] for s in film["scenes"]] == list(SHOTS)
    for shot in film["scenes"]:
        rate = shot["playback"]
        assert rate == SHOTS[shot["scene"]][1]
        times = {m: t["first_s"] for m, t in shot["methods"].items()}
        assert shot["speedup"] == pytest.approx(
            times["loopmap"] / times["faster"]
        )
        assert (
            shot["frames"]
            == math.ceil(max(times.values()) * fps / rate) + 3 * fps
        )
        for trace in shot["methods"].values():
            seconds = trace["seconds"]
            assert 0 < len(seconds) == trace["passes"] <= 32
            assert seconds[-1] == trace["first_s"]
            assert all(math.isfinite(s) and s > 0 for s in seconds)
            assert all(a < b for a, b in pairwise(seconds))
            # The two methods share a clock. Before each timestamp viewers
            # see the last completed pass, starting with the input images.
            visible = [
                bisect_right(seconds, i * rate / fps)
                for i in range(shot["frames"])
            ]
            assert set(visible) == set(range(trace["passes"] + 1))
            assert visible[-3 * fps] == trace["passes"]


def test_video_duration_matches_recordings():
    film = load("teaser")
    assert film["outro_frames"] == 7 * film["fps"]
    frames = sum(s["frames"] for s in film["scenes"]) + film["outro_frames"]
    frames += film.get("drive", {}).get("frames", 0)
    # The fast-start MP4 has one constant-rate video track. Read its media
    # header and decoding time table without a codec or ffmpeg installation.
    with (ROOT / "web/teaser.mp4").open("rb") as video:
        header = video.read(65536)
    assert header.index(b"moov") < header.index(b"mdat")
    assert header.index(b"vide") < header.index(b"mdat")
    scale, duration = struct.unpack_from(
        ">II", header, header.index(b"mdhd") + 16
    )
    entries, samples, ticks = struct.unpack_from(
        ">III", header, header.index(b"stts") + 8
    )
    assert entries == 1 and samples == frames
    assert scale == film["fps"] * ticks and duration == frames * ticks

    # The browser can start decoding within one second of any seek target.
    offset = header.index(b"stss")
    count = struct.unpack_from(">I", header, offset + 8)[0]
    keys = struct.unpack_from(f">{count}I", header, offset + 12)
    assert keys[0] == 1
    assert all(
        0 < b - a <= film["fps"] for a, b in pairwise((*keys, frames + 1))
    )


def test_player_chapters_match_the_edit():
    film = load("teaser")
    payload = (ROOT / "web/article-data.js").read_text()
    article = json.loads(
        payload.removeprefix("const MEASURED = ").strip().removesuffix(";")
    )
    frames = [film["drive"]["frames"], *(s["frames"] for s in film["scenes"])]
    starts = article["chapters"]
    assert len(starts) == 5 and starts[0] == 0
    for (before, after), count in zip(pairwise(starts), frames, strict=True):
        assert (after - before) * film["fps"] == pytest.approx(count)
