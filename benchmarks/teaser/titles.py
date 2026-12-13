"""Film titles, timed charts and measured summary, in output pixels."""

from functools import lru_cache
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


def ending(summary):
    frame = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(frame)
    text(draw, 800, 143, "FASTER LOOPMAP", 28, "mono", ACCENT, "ms")
    text(
        draw,
        800,
        264,
        "Three examples · one H200 per run",
        60,
        "bold",
        FG,
        "ms",
    )
    text(
        draw, 800, 454, f"{summary['speedup']:.2f}×", 164, "bold", ACCENT, "ms"
    )
    text(
        draw,
        800,
        525,
        "speedup on first inference"
        if summary["first_call"]
        else "speedup on warm inference",
        34,
        color=FG,
        anchor="ms",
    )
    times = summary["sum_median_seconds"]
    for i, (method, label) in enumerate(zip(METHODS, LABELS, strict=True)):
        y = 629 + i * 75
        text(draw, 236, y, label, 30, "bold", ACCENT if i else FG)
        draw.line((551, y - 10, 1168, y - 10), LINE, width=14)
        end = 551 + round(617 * times[method] / max(times.values()))
        draw.line((551, y - 10, end, y - 10), ACCENT if i else FG, width=14)
        text(
            draw,
            1364,
            y,
            f"{times[method]:.2f} s",
            31,
            "bold",
            ACCENT if i else FG,
            "rs",
        )
    text(
        draw,
        800,
        811,
        "First inference after model load   /   cached Triton   /   32-pass cap"
        if summary["first_call"]
        else "Sum of warmed median inference times   /   32-pass cap per scene",
        24,
        color=MUTED,
        anchor="ms",
    )
    if summary["first_call"]:
        text(
            draw,
            800,
            757,
            f"After warm-up the speedup is {summary['warm_speedup']:.2f}×.",
            24,
            color=FG,
            anchor="ms",
        )
    return frame


def wipe_width(t):
    return round(PANEL_W * (smooth((t - 3.4) / 1.2) - smooth((t - 6.0) / 1.1)))
