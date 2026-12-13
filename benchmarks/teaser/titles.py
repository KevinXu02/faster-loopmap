"""Film titles, timed charts and measured summary, in output pixels."""

from functools import lru_cache
from math import ceil, floor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1600, 900
PANEL_W, PANEL_H = 798, 540
FPS, SECONDS = 24, 9
PANEL_Y = 154
BG = "#10151b"
FG = "#f5f6f4"
MUTED = "#a6b2c1"
LINE = "#33404c"
ACCENT = "#beff82"
DEPTH_COLORS = (
    (255, 242, 164),
    (242, 162, 76),
    (222, 75, 85),
    (163, 49, 126),
    (91, 42, 137),
    (29, 32, 90),
    (7, 12, 36),
)
METHODS = ("loopmap", "faster")
LABELS = ("LoopMap", "Faster LoopMap")


@lru_cache
def font(size, face="regular"):
    fonts = Path("/usr/share/fonts")
    if face == "mono":
        path = fonts / "dejavu/DejaVuSansMono.ttf"
    else:
        weight = "Bold" if face == "bold" else "Regular"
        path = fonts / f"urw-base35/NimbusSans-{weight}.otf"
    if not path.exists():
        path = "DejaVuSans-Bold.ttf" if face == "bold" else "DejaVuSans.ttf"
    return ImageFont.truetype(str(path), size)


def text(draw, x, y, value, size, face="regular", color=FG, anchor="ls"):
    draw.text((x, y), value, fill=color, font=font(size, face), anchor=anchor)


def smooth(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def chapter(shot, index, record):
    frame = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(frame)
    text(draw, 34, 58, f"0{index} / 03", 21, "mono", MUTED)
    text(draw, 168, 61, shot.title, 43, "bold")
    text(
        draw,
        800,
        58,
        f"{shot.source}   /   {record['views']} views",
        24,
        color=MUTED,
        anchor="ms",
    )
    ratio = record["speedup"]
    text(
        draw,
        1566,
        62,
        f"{ratio:.2f}× speedup"
        if ratio >= 1
        else f"{(1 / ratio - 1):.0%} more time",
        43,
        "bold",
        ACCENT if ratio >= 1 else "#ffc88e",
        "rs",
    )
    draw.line((34, 88, 1566, 88), LINE, width=2)
    for i, (method, label) in enumerate(zip(METHODS, LABELS, strict=True)):
        rec = record["methods"][method]
        m = rec["metrics"]
        x0 = i * (WIDTH - PANEL_W)
        color = ACCENT if i else FG
        draw.ellipse((x0 + 36, 114, x0 + 50, 128), fill=color)
        text(draw, x0 + 64, 132, label, 30, "bold", color)
        text(
            draw,
            x0 + 763,
            130,
            f"{rec['passes'][0]} passes",
            21,
            "mono",
            MUTED,
            "rs",
        )
        entries = [
            (
                35,
                "First call" if record["first_call"] else "Warm call",
                f"{rec['median_s']:.2f} s",
            ),
            (215, "Rotation", f"{m['rotation_median_deg']:.3f}°"),
            (390, "Translation dir.", f"{m['translation_median_deg']:.3f}°"),
            (596, "Depth AbsRel", f"{100 * m['depth_abs_rel']:.3f}%"),
        ]
        for x, title, number in entries:
            text(draw, x0 + x, 750, title, 22, color=MUTED)
            text(
                draw, x0 + x, 795, number, 37, "bold", color if x == 35 else FG
            )
        draw.line((x0 + 35, 814, x0 + 763, 814), LINE, width=6)
    depth = (
        "sparse COLMAP tracks" if shot.source == "SMERF" else "dense reference"
    )
    text(
        draw,
        34,
        866,
        "Camera errors are medians over view pairs.",
        21,
        color=MUTED,
    )
    text(
        draw, 800, 866, f"Depth error on {depth}", 21, color=MUTED, anchor="ms"
    )
    text(
        draw,
        1566,
        866,
        "H200   /   cached Triton   /   median of 3 processes"
        if record["first_call"]
        else "H200   /   median of 4 warmed runs",
        21,
        color=MUTED,
        anchor="rs",
    )
    return frame


def overlay(frame, record, elapsed, wipe):
    draw = ImageDraw.Draw(frame)
    longest = max(m["median_s"] for m in record["methods"].values())
    for i, method in enumerate(METHODS):
        x = i * (WIDTH - PANEL_W)
        t = record["methods"][method]["median_s"] / longest
        end = x + 35 + round(728 * min(t, elapsed / 2.0))
        draw.line((x + 35, 814, end, 814), ACCENT if i else FG, width=6)
        if 0 < wipe < PANEL_W:
            draw.line(
                (x + wipe, PANEL_Y, x + wipe, PANEL_Y + PANEL_H - 1),
                FG,
                width=2,
            )
        if wipe > 291:
            y = PANEL_Y + PANEL_H - 53
            draw.rounded_rectangle(
                (x + 20, y, x + 290, y + 36), radius=6, fill=BG
            )
            text(draw, x + 33, y + 26, "Depth  /  near", 19, color=FG)
            for index, color in enumerate(DEPTH_COLORS):
                left = x + 156 + index * 12
                draw.rectangle((left, y + 12, left + 11, y + 25), fill=color)
            text(draw, x + 251, y + 26, "far", 19, color=FG)


SERIES = (
    ("speedup", ACCENT, "First inference after model load"),
    ("total_speedup", "#75cbff", "Including imports and model loading"),
)


def _marker(draw, x, y, key, color):
    box = (x - 10, y - 10, x + 10, y + 10)
    shape = draw.ellipse if key == "speedup" else draw.rectangle
    shape(box, fill=color, outline=BG, width=3)


def _ticks(points):
    values = [p[key] for p in points for key, *_ in SERIES]
    low, high = min(1.0, *values), max(1.0, *values)
    step = next(
        s
        for s in (
            0.1,
            0.2,
            0.25,
            0.5,
            1,
            2,
            2.5,
            5,
            10,
            max(20, ceil(high / 5)),
        )
        if 5 * s >= high - low
    )
    start = min(-1, floor((low - 1) / step))
    end = max(1, ceil((high - 1) / step))
    return [max(0.0, 1 + i * step) for i in range(start, end + 1)]


def ending(curve):
    """Return three stages so the encoder can animate the measured lines."""
    points = curve["points"]
    axes = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(axes)
    text(draw, 54, 76, "Speedup by number of views", 52, "bold")
    text(draw, 1546, 69, curve["label"], 24, "mono", ACCENT, "rs")
    text(draw, 56, 126, curve["sample"], 29, color=MUTED)
    draw.line((54, 154, 1546, 154), LINE, width=2)
    for x, (key, color, title) in zip((148, 843), SERIES, strict=True):
        draw.line((x - 30, 198, x + 30, 198), color, width=5)
        _marker(draw, x, 198, key, color)
        text(draw, x + 49, 208, title, 30, "bold", color)

    # Linear spacing preserves the uneven sampling between 16 and 100 views.
    left, right, top, bottom = 150, 1480, 269, 650
    ticks = _ticks(points)

    def height(value):
        fraction = (value - ticks[0]) / (ticks[-1] - ticks[0])
        return round(bottom - fraction * (bottom - top))

    xs = []
    lo, hi = points[0]["views"], points[-1]["views"]
    for p in points:
        x = round(left + (p["views"] - lo) * (right - left) / (hi - lo))
        xs.append(x)
        draw.line((x, top, x, bottom), "#252f39", width=1)
        text(draw, x, 735, str(p["views"]), 28, "bold", FG, "ms")
    text(draw, 815, 778, "Input views", 26, color=MUTED, anchor="ms")
    for tick in ticks:
        y = height(tick)
        is_base = tick == 1
        line = "#7a8794" if is_base else LINE
        draw.line(
            (left - 22, y, right + 27, y), line, width=3 if is_base else 1
        )
        text(
            draw,
            105,
            y + 9,
            f"{tick:g}×",
            24,
            "mono",
            FG if is_base else MUTED,
            "rs",
        )

    draw.line((54, 803, 1546, 803), LINE, width=2)
    text(draw, 54, 859, "Mean LoopMap time ÷ mean Faster LoopMap time", 24)
    text(
        draw,
        1546,
        859,
        "Same H200 per pair   /   fresh processes   /   cached Triton",
        23,
        color=MUTED,
        anchor="rs",
    )

    lines = axes.copy()
    draw = ImageDraw.Draw(lines)
    for key, color, _ in SERIES:
        xy = [(x, height(p[key])) for x, p in zip(xs, points, strict=True)]
        draw.line(xy, color, width=6, joint="curve")
        for x, y in xy:
            _marker(draw, x, y, key, color)
    labeled = lines.copy()
    draw = ImageDraw.Draw(labeled)
    for x, p in zip(xs, points, strict=True):
        order = sorted(SERIES, key=lambda s: p[s[0]], reverse=True)
        for offset, (key, color, _) in zip((-21, 39), order, strict=True):
            y = height(p[key]) + offset
            draw.text(
                (x, y),
                f"{p[key]:.2f}×",
                fill=color,
                font=font(26, "bold"),
                anchor="ms",
                stroke_width=4,
                stroke_fill=BG,
            )
    return axes, lines, labeled


def wipe_width(t):
    return round(PANEL_W * (smooth((t - 3.4) / 1.2) - smooth((t - 6.0) / 1.1)))
