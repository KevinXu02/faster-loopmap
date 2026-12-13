"""Play two KITTI 00 trajectories on one measured, compressed timeline."""

import math
from bisect import bisect_left, bisect_right

import numpy as np
from PIL import Image, ImageDraw

from .titles import (
    ACCENT,
    BG,
    FG,
    FPS,
    HEIGHT,
    LINE,
    METHODS,
    MUTED,
    WIDTH,
    text,
)

COLORS = ("#9fe0ff", ACCENT)
NAMES = ("LoopMap", "Ours")
REF = "#788594"
GRID = "#1e2832"
HALF = WIDTH // 2
TOP, BOTTOM = 152, 636
ZOOM = 5


def _schedule(record):
    """Hold the same instant on both clocks for the first comparison."""
    timing = [record["methods"][m]["seconds"] for m in METHODS]
    for method, times in zip(METHODS, timing, strict=True):
        row = record["methods"][method]
        if (
            not times
            or not np.isfinite(times).all()
            or np.any(np.diff(times, prepend=0.0) <= 0)
            or any(
                not 0 <= score["auc5"] <= 100
                or not 0 <= score["ate_m"] < math.inf
                or not 0 <= score["depth_pct"] < math.inf
                for score in row["scores"]
            )
            or not (
                row["passes"]
                == len(times)
                == len(row["scores"])
                == len(row["tracks"])
            )
        ):
            raise ValueError(f"Invalid KITTI iteration trace for {method}")
    slow = max(t[-1] for t in timing)
    # A constant integer playback rate for the moving portion, targeting
    # 19 seconds. The last timestamp already includes the final decode.
    rate = max(1, round(slow / 19))
    for speed in range(rate, 0, -1):
        ticks = [i * speed / FPS for i in range(math.ceil(slow * FPS / speed))]
        ticks.extend([slow] * (3 * FPS))
        if all(
            {bisect_right(row, t) for t in ticks} == set(range(len(row) + 1))
            for row in timing
        ):
            break
    else:
        raise ValueError("Unable to show every recorded iteration")
    start = bisect_left(ticks, max(t[0] for t in timing))
    if any(bisect_right(t, ticks[start]) > 1 for t in timing):
        start = bisect_left(ticks, min(t[0] for t in timing))
    pause = range(start, start + 2 * FPS)
    ticks[start:start] = [ticks[start]] * len(pause)
    return ticks, speed, pause


def duration(record):
    """Total frame count, including the shared pause and final hold."""
    return len(_schedule(record)[0])


def _geometry(record):
    """Fixed metric bounds for every frame on both sides of the film."""
    reference = np.asarray(record["reference"], dtype=float)
    tracks = [
        np.asarray(record["methods"][m]["tracks"], dtype=float) for m in METHODS
    ]
    if (
        reference.shape != (record["views"], 2)
        or not np.isfinite(reference).all()
        or any(
            paths.shape[1:] != reference.shape or not np.isfinite(paths).all()
            for paths in tracks
        )
    ):
        raise ValueError("Expected matched, finite [x, z] routes")
    all_xy = np.concatenate([reference[None], *tracks])
    low = all_xy.min(axis=(0, 1))
    high = all_xy.max(axis=(0, 1))
    scale = min(514 / (high[0] - low[0]), 440 / (high[1] - low[1]))
    center = (high + low) / 2
    # Keep the same road bend under inspection throughout, even if the
    # early prediction misses it entirely. Only reference data sets the crop.
    corner = reference[(reference[:, 0] - reference[:, 1]).argmax()]
    return reference, tracks, center, scale, corner


def _plot(size, center, scale, reference, track, color, *, zoom=False):
    """Use one metric transform for both paths."""
    ss = 3
    w, h = size
    image = Image.new("RGB", (ss * w, ss * h), BG)
    draw = ImageDraw.Draw(image)
    origin = np.array([w, h]) * 0.5
    factors = np.array([scale, -scale])

    def to_pixel(points):
        return np.rint(ss * (origin + (points - center) * factors)).astype(int)

    for axis, length in enumerate(size):
        step = 10 if zoom else 100
        spacing = scale * step
        start = (origin[axis] - center[axis] * factors[axis]) % spacing
        for mark in np.arange(start, length, spacing):
            i = round(mark * ss)
            line = (i, 0, i, ss * h) if not axis else (0, i, ss * w, i)
            draw.line(line, GRID, ss)

    def path(points, fill, width):
        pixels = to_pixel(points)
        draw.line(pixels.flatten().tolist(), fill, width * ss, joint="curve")

    path(reference, REF, 9 if zoom else 8)
    if track is not None:
        path(track, color, 4)
    return image.resize(size, Image.Resampling.LANCZOS)


def _map(reference, track, center, scale, corner, color, score):
    panel = Image.new("RGB", (HALF, BOTTOM - TOP), BG)
    draw = ImageDraw.Draw(panel)
    extent = (544, 472)
    left, top = 18, 4
    base = _plot(extent, center, scale, reference, track, color)
    panel.paste(base, (left, top))

    # The detail view reveals residual drift in later iterations.
    size = 184
    x, y = 582, 77
    at = np.array([left, top]) + np.array(extent) / 2
    cx, cy = np.rint(at + (corner - center) * [scale, -scale]).astype(int)
    radius = round(size / (2 * ZOOM))
    draw.line(
        (cx + radius, cy, x + size / 2, cy, x + size / 2, y + size), LINE, 2
    )
    draw.rectangle(
        (cx - radius, cy - radius, cx + radius, cy + radius),
        outline=FG,
        width=2,
    )
    detail = _plot(
        (size, size), corner, ZOOM * scale, reference, track, color, zoom=True
    )
    panel.paste(detail, (x, y))
    draw.rectangle((x, y, x + size, y + size), outline=MUTED, width=2)
    mid = x + size // 2
    text(draw, mid, y - 18, f"{ZOOM}× detail", 23, "bold", FG, "ms")
    draw.rectangle((x, 290, x + size, 393), fill=BG)
    text(draw, mid, 321, "Full route error", 23, "regular", MUTED, "ms")
    error = "–" if score is None else f"{score['ate_m']:.2f} m"
    text(draw, mid, 366, error, 35, "bold", FG, "ms")
    w = round(100 * scale)
    draw.line((35, 448, 35 + w, 448), MUTED, 2)
    for a in (35, 35 + w):
        draw.line((a, 443, a, 453), MUTED, 2)
    text(draw, 35 + w / 2, 435, "100 m", 18, "regular", MUTED, "ms")
    return panel


def _clock(draw, x, elapsed, color):
    cx, cy, r = x + 71, 779, 32
    bounds = (cx - r, cy - r, cx + r, cy + r)
    draw.ellipse(bounds, outline=LINE, width=4)
    a = (elapsed % 60) * 6
    draw.arc(bounds, -90, a - 90, color, 4)
    draw.line((cx - 7, cy - 41, cx + 7, cy - 41), color, 4)
    draw.line((cx, cy - 42, cx, cy - 33), color, 3)
    angle = math.radians(a)
    draw.line(
        (cx, cy, cx + 25 * math.sin(angle), cy - 25 * math.cos(angle)), color, 3
    )
    draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), color)
    minutes, rest = divmod(round(elapsed * 100), 6000)
    digits = f"{minutes:02d}:{rest // 100:02d}.{rest % 100:02d}"
    text(draw, x + 118, 799, digits, 55, "mono", color)


def _panel(image, draw, index, row, k, t, slow, panel):
    x = HALF * index
    color = COLORS[index]
    done = k == row["passes"]
    elapsed = min(t, row["seconds"][-1])
    image.paste(panel, (x, TOP))
    text(draw, x + 32, 133, NAMES[index], 36, "bold", color)
    status = f"Iteration {k} of {row['passes']}" if k else "Starting"
    if done:
        status += "   /   Done"
    text(draw, x + 766, 131, status, 27, "bold", color if done else FG, "rs")
    y, length = 671, HALF - 68
    draw.line((x + 34, y, x + 34 + length, y), LINE, 5)
    edge = x + 34 + round(length * elapsed / slow)
    draw.line((x + 34, y, edge, y), color, 5)
    for time in row["seconds"][:k]:
        xx = x + 34 + round(length * time / slow)
        draw.line((xx, y - 6, xx, y + 6), color, 2)
    draw.ellipse((edge - 6, y - 6, edge + 6, y + 6), color)
    clock_color = "#ff9085" if row["seconds"][-1] == slow else ACCENT
    _clock(draw, x, elapsed, clock_color)
    text(draw, x + 212, 848, "Minutes and seconds", 21, "regular", MUTED, "ms")
    scores = row["scores"][k - 1] if k else {}
    for dx, key, name, suffix, arrow, hint in (
        (493, "auc5", "Camera score", "", "↑", "Higher is better"),
        (681, "depth_pct", "Depth error", "%", "↓", "Lower is better"),
    ):
        value = f"{scores[key]:.2f}{suffix}" if k else "–"
        text(draw, x + dx - 12, 738, name, 24, "bold", FG, "ms")
        right = 80 if key == "auc5" else 66
        text(draw, x + dx + right, 739, arrow, 29, "mono", color, "ms")
        text(draw, x + dx, 801, value, 45, "bold", color, "ms")
        text(draw, x + dx, 848, hint, 21, "regular", MUTED, "ms")


def frames(record):
    """Update the route only when an iteration finishes."""
    ticks, speed, pause = _schedule(record)
    ref, tracks, center, scale, corner = _geometry(record)
    rows = [record["methods"][m] for m in METHODS]
    before, after = (row["seconds"][-1] for row in rows)
    slow = max(before, after)
    maps = [None, None]
    previous = [-1, -1]
    for i, t in enumerate(ticks):
        image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        draw = ImageDraw.Draw(image)
        text(draw, 32, 57, record["scene"], 39, "bold")
        text(draw, 223, 55, f"{record['views']:,} views", 27, "regular", MUTED)
        draw.line((549, 44, 607, 44), REF, 8)
        text(draw, 622, 54, "Reference", 26)
        draw.line((800, 44, 829, 44), COLORS[0], 5)
        draw.line((829, 44, 858, 44), COLORS[1], 5)
        text(draw, 873, 54, "Prediction", 26)
        if t >= slow:
            notice = f"{before / after:.2f}× speedup"
        elif i in pause:
            notice = "Paused after iteration 1"
        else:
            notice = f"{speed}× playback" if speed > 1 else "Real time"
        text(
            draw,
            1566,
            55,
            notice,
            31,
            "bold",
            ACCENT if t >= slow else FG,
            "rs",
        )
        draw.line((32, 82, 1568, 82), LINE, 2)
        for j, row in enumerate(rows):
            k = bisect_right(row["seconds"], t)
            if previous[j] != k:
                track = tracks[j][k - 1] if k else None
                score = row["scores"][k - 1] if k else None
                maps[j] = _map(
                    ref, track, center, scale, corner, COLORS[j], score
                )
                previous[j] = k
            _panel(image, draw, j, row, k, t, slow, maps[j])
        draw.line((799, 99, 799, 870), LINE, 2)
        yield image
