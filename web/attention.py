"""Export display intensities and numeric readouts from dense LoopMap maps."""

import argparse
import base64
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).parent
# Starting tiles for the poster, the toy octopus and the fountain.
START = {"study": (13, 6), "nyc_living_room": (15, 6), "ai_031_008": (9, 10)}


def pack(planes):
    """One lossless PNG, RGB channels encode mean, head 8 and head 5."""
    values = np.rint(planes.clip(0, 1) * 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(values.transpose(1, 2, 0)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def encode(maps, count):
    pair, matrix = maps["pair"], maps["matrix"]
    if pair.shape != (3, count, count) or matrix.shape != (
        3,
        count + 32,
        count + 32,
    ):
        raise ValueError("Invalid photo or matrix dimensions")
    np.testing.assert_allclose(maps["by_view"].sum(-1), 1, atol=2e-5)
    if not np.all(pair.sum(-1) <= maps["by_view"][:, :, 1] + 1e-5):
        raise ValueError("Photo weight disagrees with global normalization")
    for field in (pair, matrix, maps["top_mass"]):
        if not np.all((field >= 0) & (field <= 1.00002)):
            raise ValueError("Invalid probability")
    # Make small values visible. The two panels use different scales.
    # Keep all printed values independent of the 8-bit color encoding.
    peak = pair.max(-1, keepdims=True)
    relative = np.divide(pair, peak, out=np.zeros_like(pair), where=peak > 0)
    return {
        "photo": pack(relative**0.32),
        "matrix": pack(1 + np.log2(matrix.clip(min=2**-18)) / 18),
        "peak": pair.argmax(-1).tolist(),
        "mass": pair.sum(-1).astype(float).round(9).tolist(),
        "top": maps["top_mass"].astype(float).round(7).tolist(),
    }


def export(source, out=ROOT, report=ROOT.parent / "results/attention.json"):
    scenes = {}
    indices = json.loads(
        (ROOT.parent / "benchmarks/attention_views.json").read_text()
    )
    for scene, (x, y) in START.items():
        path = source / scene
        info = json.loads((path / "info.json").read_text())
        del info["source"]
        rgb = np.load(path / "rgb.npy")
        h, w = info["grid_hw"]
        if (
            info["heads"] != ["mean", 8, 5]
            or info["layer"] != 15
            or info["iterations"] != [1, 2, 4, 8]
            or info["indices"] != indices[scene]
            or info["views"] != 16
            or info["block_size"] != 128
            or info["bin_size"] != 16
            or info["special"] != 17
            or info["patch_size"] != 16
            or rgb.shape != (16, h * 16, w * 16, 3)
            or hashlib.sha256(rgb).hexdigest() != info["rgb_uint8_sha256"]
        ):
            raise ValueError(f"Unexpected capture for {scene}")
        prefix = f"attention-{scene}"
        for i in (0, 1):
            Image.fromarray(rgb[i]).save(
                out / f"{prefix}-{i}.webp", lossless=True
            )
        info["start_xy"] = [x, y]
        info["photo_1_mean_top_mass"] = {}
        for step in info["iterations"]:
            with np.load(path / f"{step}-maps.npz") as maps:
                data = encode(maps, h * w)
                info["photo_1_mean_top_mass"][step] = (
                    maps["top_mass"].mean(1, dtype=float).tolist()
                )
            data.update(
                width=w,
                height=h,
                start=y * w + x,
                blocks=math.ceil(w * h * 16 / 128 / 5),
            )
            key = f"{scene}-{step}"
            body = json.dumps(data, separators=(",", ":"), allow_nan=False)
            (out / f"attention-{key}.js").write_text(
                f'window.LoopMapAttention("{key}",{body});\n'
            )
        scenes[scene] = info
    report.write_text(json.dumps(scenes, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    export(parser.parse_args().source)
