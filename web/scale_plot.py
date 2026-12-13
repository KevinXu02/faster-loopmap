"""Render the README's single first-inference curve from the H200 timings."""

import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def render(rows):
    def x(n):
        return 95 + 800 * (n - 16) / 84

    half_steps = math.ceil(2 * (max(r["speedup"] for r in rows) + 0.1))

    def y(gain):
        return round(329 - 520 * gain / half_steps, 2)

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 408" '
        'font-family="Arial,sans-serif" font-size="17" fill="#243451">',
        "<title>First reconstruction after loading the model</title>",
        '<rect width="960" height="408" fill="white" rx="10"/>',
        '<text x="36" y="38" font-weight="bold" font-size="23">'
        "Speedup over LoopMap</text>",
        '<text x="898" y="37" text-anchor="end">First inference</text>',
    ]
    for i in range(half_steps + 1):
        k = i / 2
        stroke = (
            'stroke="#63728b" stroke-dasharray="7 6" stroke-width="1.5"'
            if k == 1
            else 'stroke="#dce2eb"'
        )
        parts.append(f'<path d="M83 {y(k)}H920" {stroke}/>')
        parts.append(
            f'<text x="72" y="{y(k) + 6}" text-anchor="end">{k:g}×</text>'
        )
    points = " ".join(
        f"{x(r['views']):.1f},{y(r['speedup']):.1f}" for r in rows
    )
    parts.append(
        f'<polyline points="{points}" fill="none" stroke="#2157d5" '
        'stroke-linejoin="round" stroke-width="4"/>'
    )
    for row in rows:
        n, k = row["views"], row["speedup"]
        parts.extend(
            [
                f'<g transform="translate({x(n):.1f},0)" text-anchor="middle">',
                f'<circle cy="{y(k):.1f}" r="6" fill="#2157d5"/>',
                f'<text y="{y(k) - 15:.1f}" font-weight="bold" fill="#2157d5" '
                f'stroke="white" stroke-width="4" paint-order="stroke">'
                f"{k:.2f}×</text>",
                f'<text y="358">{n}</text></g>',
            ]
        )
    parts.append(
        '<text x="490" y="390" text-anchor="middle">Input views</text>'
    )
    return "\n".join([*parts, "</svg>", ""])


if __name__ == "__main__":
    data = json.loads((RESULTS / "scale.json").read_text())
    (RESULTS / "scale.svg").write_text(render(data["points"]))
