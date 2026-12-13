"""Render the pass selector at a fixed viewpoint using the film replays."""

import argparse
import json
from pathlib import Path

from PIL import Image

from .iteration_view import CUTS, Room
from .paths import SHOTS
from .titles import METHODS, PANEL_H, PANEL_W

COLS = 4
TILES = 16


def render(source, root, dest):
    dest.mkdir(exist_ok=True, parents=True)
    measurements = json.loads((root / "metrics.json").read_text())
    shots = {shot.name: shot for shot in SHOTS}
    for index, scene in enumerate(measurements["scenes"]):
        name = scene["scene"]
        shot, cut = shots[name], CUTS[name]
        room = Room(shot, source / name, cut)
        for method in METHODS:
            directory = root / name / method
            trace = json.loads((directory / "trace.json").read_text())
            record = scene["methods"][method]
            if trace != {k: v for k, v in record.items() if k != "scores"}:
                raise ValueError("Mismatched pass replay")
            for start in range(0, record["passes"], TILES):
                count = min(TILES, record["passes"] - start)
                rows = (count + COLS - 1) // COLS
                page = Image.new("RGB", (PANEL_W * COLS, PANEL_H * rows))
                for i in range(count):
                    cloud = room.cloud(directory / f"{start + i + 1:02d}.npz")
                    panel = room.view(cloud, method, cut.yaw, cut.elevation)
                    page.paste(
                        panel, ((i % COLS) * PANEL_W, (i // COLS) * PANEL_H)
                    )
                    del cloud
                target = dest / f"passes-{index}-{method}-{start // TILES}.webp"
                page.save(target, quality=88, method=4)
                print(target, count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "root", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    args = p.parse_args()
    render(args.source, args.root, args.output)
