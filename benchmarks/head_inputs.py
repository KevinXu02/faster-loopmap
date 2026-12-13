"""Prepare additional scene-level probes from SpatialVID-HQ and ETH3D."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

GROUPS = {
    "Interior": "sv_interior",
    "Urban;Street Scene": "sv_street",
    "Natural Landscape": "sv_nature",
    "Waterfront": "sv_waterfront",
}


def plan(spatial, eth):
    groups = {name: [] for name in GROUPS.values()}
    with (spatial / "data/train/SpatialVID_HQ_metadata.csv").open() as stream:
        for i, r in enumerate(csv.DictReader(stream)):
            if (
                i % 25
                or r["resolution"] != "1280x720"
                or int(r["num frames"]) < 192
            ):
                continue
            if (
                not 0 <= float(r["dynamicRatio"]) <= 0.02
                or float(r["moveDist"]) < 0.5
            ):
                continue
            label = r["sceneType"]
            name = GROUPS.get(label) or GROUPS.get(label.split(";")[0])
            if name:
                groups[name].append(
                    dict(
                        dataset=name,
                        scene=str(i),
                        label=label,
                        file=r["video path"],
                    )
                )
    rng = random.Random(424)
    videos = []
    for name, choices in groups.items():
        print(name, len(choices), flush=True)
        videos.extend(rng.sample(choices, 12))
    if len({v["file"] for v in videos}) != 48:
        raise ValueError("Duplicate clips")
    scenes = [
        dict(dataset="eth3d", scene=p.name)
        for p in sorted(eth.iterdir())
        if p.is_dir() and len(list((p / "images").glob("*.png"))) >= 16
    ]
    if len(scenes) != 11:
        raise ValueError(f"Expected eleven ETH3D scenes, found {scenes}")
    return scenes + videos


def frames(path):
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 96:
            raise ValueError(f"Short clip {path} with {total} frames")
        ids = set(np.rint(np.linspace(0, total - 1, 96)).astype(int))
        images = []
        for i in range(total):
            if not capture.grab():
                raise ValueError(f"Truncated clip {path} at frame {i}")
            if i not in ids:
                continue
            ok, bgr = capture.retrieve()
            if not ok or bgr.shape != (720, 1280, 3):
                raise ValueError("Invalid frame")
            im = Image.fromarray(bgr[:, :, ::-1])
            images.append(
                np.asarray(im.resize((512, 288), Image.Resampling.BICUBIC))
            )
        return np.stack(images)
    finally:
        capture.release()


def photos(folder):
    files = sorted(folder.glob("*.png"))
    images = []
    for f in files:
        with Image.open(f) as im:
            # ETH3D mixes portrait and landscape views in some captures.
            # Keep every photograph and rotate portrait frames to a common grid.
            if im.width < im.height:
                im = im.transpose(Image.Transpose.ROTATE_90)
            images.append(
                np.asarray(
                    im.convert("RGB").resize(
                        (512, 336), Image.Resampling.BICUBIC
                    )
                )
            )
    return np.stack(images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("spatial", "eth", "manifest", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.plan:
        rows = plan(args.spatial, args.eth)
        args.manifest.write_text(json.dumps(rows, indent=2) + "\n")
        return
    if not 0 <= args.index < args.shards:
        parser.error("Invalid shard")
    args.output.mkdir(parents=True, exist_ok=True)
    for row in json.loads(args.manifest.read_text())[args.index :: args.shards]:
        path = args.output / (row["dataset"] + "-" + row["scene"] + ".npz")
        if path.exists():
            continue
        rgb = (
            frames(args.spatial / row["file"])
            if "file" in row
            else photos(args.eth / row["scene"] / "images")
        )
        data = np.ascontiguousarray(rgb.transpose(0, 3, 1, 2))
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez(f, images=data)
        path.with_suffix(".tmp").replace(path)
        print(path, data.shape, flush=True)


if __name__ == "__main__":
    main()
