"""Check that the timed film and the interactive player show the same run."""

import json
import math
from bisect import bisect_right
from itertools import pairwise
from pathlib import Path

import pytest

from web.drive import compact

ROOT = Path(__file__).resolve().parents[1]


def test_kitti_export_and_clocks():
    route = json.loads((ROOT / "results/kitti.json").read_text())
    film = json.loads((ROOT / "results/teaser.json").read_text())
    shot = film["drive"]
    js = (ROOT / "web/route-data.js").read_text()
    assert json.loads(
        js.removeprefix("const ROUTE = ").removesuffix(";\n")
    ) == compact(route)
    assert shot["scene"] == route["scene"] == "KITTI 00"
    assert shot["views"] == route["views"] == 1024
    assert route["resolution_hw"] == [160, 512]
    assert route["frame_ids"] == [round(i * 4540 / 1023) for i in range(1024)]
    assert route["reference_pixels"] == 18_434_946
    assert len(route["reference"]) == 1024

    fps = film["fps"]
    start, stop = shot["pause_frames"]
    assert stop - start == 2 * fps
    clock = shot["seconds"]
    a, b = (clock[key][-1] for key in ("loopmap", "faster"))
    assert shot["speedup"] == pytest.approx(a / b)
    rate = shot["playback"]
    ticks = [i * rate / fps for i in range(math.ceil(max(a, b) * fps / rate))]
    ticks[start:start] = [ticks[start]] * (stop - start)
    ticks.extend([max(a, b)] * (3 * fps))
    assert len(ticks) == shot["frames"]

    for name, row in route["methods"].items():
        assert row["rgb_sha256"] == route["rgb_sha256"]
        assert row["sha256"] == row["replay_sha256"] and row["signals_match"]
        assert row["gpu"] == "NVIDIA H200"
        assert row["events"] == (
            [["_norm_rope", True]] * 2 if name == "faster" else []
        )
        assert row["passes"] == row["cap"] == 32
        assert row["averaged_cameras"] == 1
        assert len(row["signals"]) + 1 == len(row["seconds"]) == row["passes"]
        assert row["seconds"] == clock[name]
        assert all(a < b for a, b in pairwise(clock[name]))
        visible = [bisect_right(clock[name], t) for t in ticks]
        assert set(visible) == set(range(row["passes"] + 1))
        assert set(visible[start:stop]) == {1}
        for score in row["scores"]:
            assert 0 <= score["auc5"] <= 100
            assert 0 <= score["ate_m"] < math.inf
            assert 0 <= score["depth_pct"] < math.inf
        assert row["scores"][0]["ate_m"] > 10 * row["scores"][2]["ate_m"]
