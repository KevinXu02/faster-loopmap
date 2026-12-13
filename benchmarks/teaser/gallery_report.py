"""Check published paired viewer states against their timed, scored replays."""

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SCENES = {"kitti": 1024, "lamar": 512, "spires": 256, "berlin": 128}
METHODS = ("loopmap", "faster")


def load(path):
    return json.loads(path.read_text())


def read_asset(asset):
    content = asset.read_text().strip()
    return json.loads(content.split("})(", 1)[1].removesuffix(");"))


def scene_report(scene, runs, web):
    asset = web / f"cloud-{scene}.js"
    data = read_asset(asset)
    if data["views"] != SCENES[scene] or data["id"] != scene:
        raise ValueError("Wrong scene")
    if scene == "kitti":
        root = runs / "kitti/viewer"
        drive = load(runs / "kitti/trace/loopmap/timed.json")
        digest = drive["rgb_sha256"]
        scores = load(Path("results/kitti.json"))["methods"]
        scores = {
            m: [
                dict(r, scale=scale)
                for r, scale in zip(
                    scores[m]["scores"], scores[m]["scales"], strict=True
                )
            ]
            for m in METHODS
        }
    else:
        root = runs / f"{scene}-viewer"
        scores = load(root / "scores.json")
        digest = load(root / "loopmap/trace.json")["input_sha256"]
    pixels = np.frombuffer(base64.b64decode(data["pixels"]), "<u4")
    shape = data["views"], data["h"], data["w"]
    if (
        len(np.unique(pixels)) != len(pixels)
        or len(pixels) != data["n"]
        or pixels.max() >= math.prod(shape)
    ):
        raise ValueError("Invalid display pixels")
    sky = None
    if scene != "berlin":
        mask = np.load(root / "sky.npy", mmap_mode="r")
        if (
            mask.shape != shape
            or mask.dtype != np.bool_
            or data["skySHA256"] != hashlib.sha256(mask).hexdigest()
            or mask.reshape(-1)[pixels].any()
        ):
            raise ValueError("Invalid sky filter")
        sky = dict(sha256=data["skySHA256"], fraction=float(mask.mean()))
    methods = {}
    for name in METHODS:
        trace = load(root / name / "trace.json")
        states = data["methods"][name]
        if (
            trace.get("input_sha256", trace.get("rgb_sha256")) != digest
            or trace["passes"] != len(states)
            or trace["seconds"] != [s["seconds"] for s in states]
            or scores[name] != [s["scores"] for s in states]
        ):
            raise ValueError(f"Trace differs from {asset}")
        iterations = []
        prev = 0
        for i, state in enumerate(states, 1):
            t, row = state["seconds"], state["scores"]
            if t <= prev or not math.isfinite(t):
                raise ValueError("Invalid time series")
            prev = t
            sample = dict(
                iteration=i,
                seconds=t,
                auc5=row.get("viewer_auc5_pct", row.get("auc5")),
            )
            if "ate_m" in row:
                sample["ate_m"] = row["ate_m"]
            if "depth_abs_rel" in row:
                sample["depth_pct"] = 100 * row["depth_abs_rel"]
            if "depth_pct" in row:
                sample["depth_pct"] = row["depth_pct"]
            iterations.append(sample)
        methods[name] = {
            "iterations": iterations,
            "final_output_sha256": trace["sha256"],
        }
    base, ours = [methods[m]["iterations"][-1] for m in METHODS]
    return dict(
        views=data["views"],
        resolution_hw=[data["h"], data["w"]],
        input_sha256=digest,
        display_points=data["n"],
        sky=sky,
        asset_sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),
        methods=methods,
        speedup=base["seconds"] / ours["seconds"],
        delta={k: ours[k] - v for k, v in base.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--web", type=Path, default=Path("web"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/gallery.json")
    )
    args = parser.parse_args()
    results = {s: scene_report(s, args.runs, args.web) for s in SCENES}
    args.output.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    for name, row in results.items():
        print(name, row["speedup"], row["delta"])
