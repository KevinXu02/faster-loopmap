"""Show each 3D reconstruction when its measured iteration finishes."""

import argparse
import json
import math
from bisect import bisect_right
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .encode import encode, load_curve, outro
from .paths import SHOTS
from .titles import (
    ACCENT,
    BG,
    FG,
    FPS,
    HEIGHT,
    LINE,
    METHODS,
    MUTED,
    PANEL_H,
    PANEL_W,
    PANEL_Y,
    WIDTH,
    smooth,
    text,
)

# The same playback multiplier applies to both clocks in each scene.
PLAYBACK = {"nyc_living_room": 2, "study": 3, "ai_031_008": 1}
COLORS = ("#9fe0ff", ACCENT)
LABELS = ("LoopMap", "Ours")
SCORES = ("rotation_median_deg", "translation_median_deg", "depth_abs_rel")


def frame_state(seconds, elapsed):
    return bisect_right(seconds, elapsed), min(elapsed, seconds[-1])


def timeline(trace, rate):
    longest = max(t["first_s"] for t in trace.values())
    count = math.ceil(longest * FPS / rate) + 3 * FPS
    frames = [i * rate / FPS for i in range(count)]
    for item in trace.values():
        seconds = item["seconds"]
        passes = item["passes"]
        if (
            len(seconds) != passes
            or item["first_s"] != seconds[-1]
            or not np.isfinite(seconds).all()
            or np.any(np.diff(seconds, prepend=0.0) <= 0)
            or {frame_state(seconds, t)[0] for t in frames}
            != set(range(passes + 1))
        ):
            raise ValueError("Playback would misrepresent or omit an iteration")
    return frames


def report(root, source, curve):
    scenes = []
    for name, rate in PLAYBACK.items():
        path = root / name
        meta = json.loads((source / name / "metrics.json").read_text())
        scores = json.loads((path / "scores.json").read_text())
        methods = {}
        for m in METHODS:
            trace = json.loads((path / m / "trace.json").read_text())
            if (
                trace["method"] != m
                or trace["scene"] != name
                or trace["views"] != meta["views"]
                or trace["resolution_hw"] != meta["resolution_hw"]
                or trace["gpu"] != meta["accelerator"]
                or {trace["passes"]} != set(meta["methods"][m]["passes"])
                or trace["input_sha256"] != meta["images_sha256"]
                or not trace["signals_match"]
                or trace["passes"] != len(scores[m])
                or len(
                    {
                        trace[k]
                        for k in ("sha256", "reference_sha256", "replay_sha256")
                    }
                )
                != 1
            ):
                raise ValueError(f"Bad replay {name}/{m}")
            for key in SCORES:
                if (
                    abs(scores[m][-1][key] - meta["methods"][m]["metrics"][key])
                    > 1e-8
                ):
                    raise ValueError("Different final geometry")
            trace["scores"] = [
                {key: r[key] for key in SCORES} for r in scores[m]
            ]
            methods[m] = trace
        size = len(timeline(methods, rate))
        scenes.append(
            dict(
                scene=name,
                views=meta["views"],
                reference=meta["reference"],
                methods=methods,
                playback=rate,
                frames=size,
                speedup=methods["loopmap"]["first_s"]
                / methods["faster"]["first_s"],
            )
        )
    return dict(
        fps=FPS, scenes=scenes, curve=load_curve(curve), outro_frames=7 * FPS
    )


def face(draw, x, y, seconds, color):
    # Seconds hand for fractions and a larger sweep for whole seconds.
    for radius, period, width in ((27, 60, 3), (17, 1, 2)):
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            outline="#45515d",
            width=width,
        )
        draw.arc(
            (x - radius, y - radius, x + radius, y + radius),
            -90,
            360 * (seconds % period) / period - 90,
            color,
            width,
        )
    draw.line((x - 6, y - 34, x + 6, y - 34), color, 4)
    draw.line((x, y - 34, x, y - 28), color, 3)
    a = 2 * math.pi * seconds / 60
    draw.line((x, y, x + 22 * math.sin(a), y - 22 * math.cos(a)), color, 3)
    draw.ellipse((x - 3, y - 3, x + 3, y + 3), color)


def hud(shot, record, t, panels):
    frame = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(frame)
    methods = record["methods"]
    slow = max(r["first_s"] for r in methods.values())
    text(draw, 32, 57, shot.title, 40, "bold")
    text(draw, 800, 54, f"{record['views']} views", 26, "regular", MUTED, "ms")
    text(
        draw,
        1566,
        55,
        f"{record['speedup']:.2f}× speedup"
        if t >= slow
        else (
            "Real time"
            if record["playback"] == 1
            else f"{record['playback']}× playback"
        ),
        32,
        "bold",
        ACCENT if t >= slow else FG,
        "rs",
    )
    draw.line((32, 82, 1568, 82), LINE, 2)
    draw.line((799, 99, 799, 870), LINE, 2)
    for i, m in enumerate(METHODS):
        data = methods[m]
        k, seconds = frame_state(data["seconds"], t)
        x = i * (WIDTH - PANEL_W)
        color = COLORS[i]
        done = k == data["passes"]
        frame.paste(panels[i], (x, PANEL_Y))
        text(draw, x + 32, 132, LABELS[i], 34, "bold", color)
        status = (
            "Input views" if not k else f"Iteration {k} of {data['passes']}"
        )
        if done:
            status += "   /   Done"
        text(
            draw, x + 766, 130, status, 27, "bold", color if done else FG, "rs"
        )
        # Marks are positioned by elapsed seconds, including the final decode.
        y = 712
        span = PANEL_W - 64
        draw.line((x + 32, y, x + 32 + span, y), LINE, 4)
        edge = x + 32 + round(span * seconds / slow)
        if edge > x + 32:
            draw.line((x + 32, y, edge, y), color, 4)
        for time in data["seconds"][:k]:
            xx = x + 32 + round(span * time / slow)
            draw.line((xx, y - 5, xx, y + 5), color, 2)
        draw.ellipse((edge - 5, y - 5, edge + 5, y + 5), color)
        clock_color = "#ff9085" if data["first_s"] == slow else ACCENT
        face(draw, x + 61, 802, seconds, clock_color)
        text(draw, x + 105, 817, f"{seconds:05.2f}", 50, "mono", clock_color)
        text(draw, x + 267, 817, "s", 31, "bold", clock_color)
        scores = data["scores"][k - 1] if k else {}
        for dx, key, label in zip(
            (378, 539, 702),
            SCORES,
            ("Rotation error", "Travel error", "Depth error"),
            strict=True,
        ):
            value = "–"
            if k:
                value = (
                    f"{scores[key] * 100:.3f}%"
                    if key == "depth_abs_rel"
                    else f"{scores[key]:.3f}°"
                )
            text(draw, x + dx, 765, label, 22, "regular", FG, "ms")
            text(
                draw, x + dx, 852, "Lower is better", 19, "regular", MUTED, "ms"
            )
            text(draw, x + dx, 812, value, 34, "bold", color, "ms")
    return frame


def inputs(rgb):
    canvas = Image.new("RGB", (PANEL_W, PANEL_H), "#131921")
    for j, idx in enumerate(
        np.rint(np.linspace(0, len(rgb) - 1, 12)).astype(int)
    ):
        tile = ImageOps.fit(
            Image.fromarray(rgb[idx]),
            (187, 156),
            method=Image.Resampling.LANCZOS,
        )
        canvas.paste(tile, (16 + 193 * (j % 4), 29 + 163 * (j // 4)))
    return canvas


def generate(root, source, summary, drive=None):
    from .iteration_view import CUTS, Room

    if drive is not None:
        from .route import frames

        yield from frames(drive)

    shots = {s.name: s for s in SHOTS}
    for record in summary["scenes"]:
        name = record["scene"]
        shot = shots[name]
        cut = CUTS[name]
        room = Room(shot, source / name, cut)
        initial = inputs(room.ref["rgb"])
        stamps = timeline(record["methods"], record["playback"])
        clouds = {}
        print("Rendering", name, len(stamps), "frames", flush=True)
        for index, t in enumerate(stamps):
            # Hold the camera for the first updates, then use the same slow
            # orbit on both sides, including after one reconstruction stops.
            f = smooth((index / len(stamps) - 0.17) / 0.83)
            yaw = cut.yaw * (1 - 0.84 * f)
            tilt = cut.elevation + 0.045 * f
            panels = []
            for m in METHODS:
                k, _ = frame_state(record["methods"][m]["seconds"], t)
                if not k:
                    panels.append(initial)
                    continue
                if m not in clouds or clouds[m][0] != k:
                    clouds[m] = (
                        k,
                        room.cloud(root / name / m / f"{k:02d}.npz"),
                    )
                panels.append(room.view(clouds[m][1], m, yaw, tilt))
            frame = hud(shot, record, t, panels)
            if index in (
                0,
                round(0.23 * len(stamps)),
                len(stamps) // 2,
                len(stamps) - 1,
            ):
                frame.save(root / name / f"movie-{index:04d}.jpg", quality=95)
            yield frame
    yield from outro(root, summary, frame)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--curve", type=Path, default=Path("results/scale.json")
    )
    parser.add_argument("--drive", type=Path)
    args = parser.parse_args()
    summary = report(args.root, args.source, args.curve)
    drive = None
    poster_index = 62
    if args.drive:
        from .route import _schedule

        drive = json.loads(args.drive.read_text())
        ticks, rate, hold = _schedule(drive)
        poster_index = hold.start + 1
        a, b = (drive["methods"][m]["seconds"][-1] for m in METHODS)
        summary["drive"] = dict(
            frames=len(ticks),
            playback=rate,
            pause_frames=[hold.start, hold.stop],
            views=drive["views"],
            speedup=a / b,
            scene=drive["scene"],
            seconds={m: drive["methods"][m]["seconds"] for m in METHODS},
        )
    encode(
        args.root,
        summary,
        generate(args.root, args.source, summary, drive),
        poster_index=poster_index,
    )
    print(
        "Frames",
        sum(r["frames"] for r in summary["scenes"])
        + summary["outro_frames"]
        + summary.get("drive", {}).get("frames", 0),
    )
