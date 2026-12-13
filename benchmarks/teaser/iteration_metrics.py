"""Score every observed reconstruction with the original film references.

Use --root for the SMERF captures or processed Hypersim data, --reference for
the original film directory and --output for the directory of pass traces.
Depth AbsRel remains a fraction. Convert it to percent only when displaying it.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..hypersim import TEST, load_scene
from ..metrics import score
from ..rooms import load_smerf
from .trace import checksum


def references(root, folder, meta):
    name = meta["scene"]
    loader = load_scene if name in TEST else load_smerf
    scene = loader(root, name, meta["views"])
    images = scene.pop("images").numpy()
    if checksum([images]) != meta["images_sha256"]:
        raise ValueError(f"Changed RGB order or content for {name}")
    with np.load(folder / "reference.npz") as original:
        for key in ("K", "c2w"):
            np.testing.assert_allclose(
                scene[key], original[key], rtol=1e-12, atol=1e-12
            )
        rgb = original["rgb"].transpose(0, 3, 1, 2).astype(np.float32)
        np.testing.assert_array_equal(images, rgb / 255.0)
    return scene


def read_prediction(path, scene):
    with np.load(path) as data:
        values = tuple(data[k] for k in ("poses", "K", "depth"))
    for key, arr in zip(("c2w", "K", "depth"), values, strict=True):
        if arr.shape != scene[key].shape or not np.isfinite(arr).all():
            raise ValueError(f"Invalid {key} in {path}")
    if values[-1].min() <= 0:
        raise ValueError(f"Nonpositive depth in {path}")
    return values


def evaluate(scene, method, directory, original, meta):
    trace = json.loads((directory / "trace.json").read_text())
    old = meta["methods"][method]
    n = trace["passes"]
    if (
        trace["scene"] != meta["scene"]
        or trace["method"] != method
        or trace["input_sha256"] != meta["images_sha256"]
        or trace["views"] != meta["views"]
        or trace["resolution_hw"] != meta["resolution_hw"]
        or set(old["passes"]) != {n}
        or not trace["signals_match"]
        or trace["averaged_cameras"] != old["averaged_cameras"]
    ):
        raise ValueError(f"Trace differs from the original run in {directory}")
    seconds = np.asarray(trace["seconds"])
    if (
        seconds.shape != (n,)
        or not np.isfinite(seconds).all()
        or not np.all(np.diff(seconds, prepend=0.0) > 0)
        or trace["first_s"] != seconds[-1]
    ):
        raise ValueError(f"Invalid pass timestamps in {directory}")
    rows = []
    for step in range(1, n + 1):
        values = read_prediction(directory / f"{step:02d}.npz", scene)
        rows.append(score(scene, *values))
    # Check the actual arrays from both the film and final pass independently
    # of the SHA values recorded by the GPU trace.
    digest = checksum(values)
    if {
        checksum(read_prediction(original / f"{method}.npz", scene)),
        trace["reference_sha256"],
        trace["sha256"],
        trace["replay_sha256"],
    } != {digest}:
        raise ValueError(f"Final prediction mismatch in {directory}")
    for key, value in old["metrics"].items():
        np.testing.assert_allclose(
            rows[-1][key], value, rtol=1e-12, atol=1e-12, err_msg=key
        )
    print(meta["scene"], method, n, digest, rows[-1], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    for key in ("root", "reference", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    original = args.reference / args.scene
    dest = args.output / args.scene
    meta = json.loads((original / "metrics.json").read_text())
    if meta["scene"] != args.scene or meta["variant"] != "reconstruct_oneshot":
        raise ValueError("Expected the original film for --method oneshot")
    scene = references(args.root, original, meta)
    results = {
        method: evaluate(scene, method, dest / method, original, meta)
        for method in ("loopmap", "faster")
    }
    temp = dest / "scores.tmp"
    temp.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    temp.replace(dest / "scores.json")


if __name__ == "__main__":
    main()
