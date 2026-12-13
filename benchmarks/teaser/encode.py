"""Attach verified timing results to the matched 3D playback and encode MP4."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from statistics import median

import imageio_ffmpeg
import numpy as np
from PIL import Image

from .paths import SHOTS
from .titles import (
    FPS,
    HEIGHT,
    METHODS,
    PANEL_W,
    PANEL_Y,
    SECONDS,
    WIDTH,
    chapter,
    ending,
    overlay,
    smooth,
    wipe_width,
)


def prediction_digest(path):
    digest = hashlib.sha256()
    with np.load(path) as data:
        for field in ("poses", "K", "depth"):
            digest.update(data[field].tobytes())
    return digest.hexdigest()


def check_first_calls(folder, record, case):
    oneshot = record.get("variant") == "reconstruct_oneshot"
    if oneshot != case.get("oneshot", False):
        raise ValueError("Variant mismatch between timed and rendered runs")
    if case["input_sha256"] != record["images_sha256"]:
        raise ValueError("First call input differs from the rendered views")
    for method, key in zip(METHODS, ("adaptive", "fused"), strict=True):
        rec = record["methods"][method]
        timings = case["records"][key]
        expected = prediction_digest(folder / f"{method}.npz")
        if len(timings) != 3 or not all(
            r["sha256"] == expected
            and r["passes"] == rec["passes"][0]
            and r["gpu"] == record["accelerator"]
            for r in timings
        ):
            raise ValueError(f"Fresh processes disagree with {folder}/{method}")
        if method == "faster" and not all(
            r["events"] and all(hit for _, hit in r["events"]) for r in timings
        ):
            raise ValueError("First call measured with uncached kernels")
        rec["first_seconds"] = [r["first_s"] for r in timings]
        rec["median_s"] = median(rec["first_seconds"])
        if rec["median_s"] != case["medians"][key]["first_s"]:
            raise ValueError("First-call median differs from startup report")


def report(root, timings):
    cases = {}
    if timings:
        cases = {
            (c["scene"], c["views"]): c for c in json.loads(timings.read_text())
        }
    scenes = []
    for shot in SHOTS:
        folder = root / shot.name
        row = json.loads((folder / "metrics.json").read_text())
        row["first_call"] = bool(timings)
        row["warm_speedup"] = row["speedup"]
        for rec in row["methods"].values():
            rec["warm_seconds"] = rec.pop("seconds")
            rec["warm_median_s"] = rec["median_s"]
        if timings:
            check_first_calls(folder, row, cases[(shot.name, row["views"])])
        before, after = (row["methods"][k] for k in METHODS)
        row["speedup"] = before["median_s"] / after["median_s"]
        scenes.append(row)
    totals = {
        m: sum(row["methods"][m]["median_s"] for row in scenes) for m in METHODS
    }
    warm = {
        m: sum(row["methods"][m]["warm_median_s"] for row in scenes)
        for m in METHODS
    }
    return dict(
        timing=(
            "Median first inference across 3 new processes, cached Triton"
            if timings
            else "Median of 4 interleaved warmed inferences"
        ),
        timing_scope="CPU RGB to GPU points after model load. No rendering.",
        first_call=bool(timings),
        scenes=scenes,
        sum_median_seconds=totals,
        speedup=totals["loopmap"] / totals["faster"],
        warm_sum_median_seconds=warm,
        warm_speedup=warm["loopmap"] / warm["faster"],
    )


def load_curve(path):
    """Require all paired samples before captioning the separate benchmark."""
    points = json.loads(path.read_text())["points"]
    if [p["views"] for p in points] != [16, 24, 32, 50, 64, 80, 100]:
        raise ValueError("Incomplete or unordered scale report")
    fields = (
        "speedup",
        "total_speedup",
        "baseline_s",
        "faster_s",
        "total_baseline_s",
        "total_faster_s",
    )
    checked = []
    for p in points:
        if p["scenes"] != 35:
            raise ValueError("Expected 35 paired scenes at each view count")
        if any(not math.isfinite(p[k]) or p[k] <= 0 for k in fields):
            raise ValueError("Expected positive finite times and speedups")
        for prefix in ("", "total_"):
            if not math.isclose(
                p[prefix + "speedup"],
                p[prefix + "baseline_s"] / p[prefix + "faster_s"],
                rel_tol=1e-9,
            ):
                raise ValueError(f"{prefix}speedup disagrees with mean times")
        checked.append({k: p[k] for k in ("views", "scenes", *fields)})
    return dict(points=checked)


def frames(root, summary, preview):
    previous = None
    for index, (shot, record) in enumerate(
        zip(SHOTS, summary["scenes"], strict=True), 1
    ):
        base = chapter(shot, index, record)
        footage = np.load(root / shot.name / "panels.npy", mmap_mode="r")
        if len(footage) != FPS * SECONDS:
            raise ValueError("Unexpected 3D sequence length")
        for i, panels in enumerate(footage):
            if preview and i not in (52, 99, 126, 214):
                continue
            frame = base.copy()
            for j, panel in enumerate(panels):
                frame.paste(
                    Image.fromarray(panel), (j * (WIDTH - PANEL_W), PANEL_Y)
                )
            overlay(frame, record, i / FPS, wipe_width(i / FPS))
            if previous is not None and i < 8:
                frame = Image.blend(previous, frame, smooth((i + 1) / 8))
            if preview:
                frame.save(root / shot.name / f"frame{i}.jpg", quality=92)
            yield frame
        previous = frame
    yield from outro(root, summary, previous, preview)


def outro(root, summary, previous, preview=False):
    axes, lines, final = ending(summary["curve"])
    if preview:
        final.save(root / "summary.jpg", quality=92)
        return
    # Reveal both series together, then hold the labeled chart for 5.4 s.
    for i in range(FPS * 7):
        if i < 8:
            yield Image.blend(previous, axes, smooth((i + 1) / 8))
        elif i < 32:
            frame = axes.copy()
            width = round(WIDTH * smooth((i - 7) / FPS))
            frame.paste(lines.crop((0, 0, width, HEIGHT)), (0, 0))
            yield frame
        elif i < 38:
            yield Image.blend(lines, final, smooth((i - 31) / 6))
        else:
            yield final


def encode(root, summary, stream=None, poster_index=52):
    output = root / "teaser.mp4"
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "6",
        # Limit the decoding needed after a seek to at most one second.
        "-g",
        str(FPS),
        "-preset",
        "medium",
        "-crf",
        "18" if "drive" in summary else "17",
        "-maxrate",
        "4250k" if stream is not None else "5600k",
        "-bufsize",
        "7000k",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-y",
        str(output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        if stream is None:
            stream = frames(root, summary, False)
        for i, frame in enumerate(stream):
            if i == poster_index:
                frame.save(root / "poster.jpg", quality=93)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg encoding failed")
    (root / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--timings", type=Path)
    parser.add_argument(
        "--curve",
        type=Path,
        default=Path("results/scale.json"),
        help="Paired first-call and total-time speedups by input view count",
    )
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    summary = report(args.root, args.timings)
    summary["curve"] = load_curve(args.curve)
    print("Illustrated scenes only", summary["timing"], summary["speedup"])
    print(summary["curve"]["label"])
    if args.preview:
        for _ in frames(args.root, summary, True):
            pass
    else:
        encode(args.root, summary)
