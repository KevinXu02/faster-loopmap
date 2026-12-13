"""Create the 3D footage once. Reuse the pixels for alternate timing labels."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import avg_pool2d

from .cloud import Cloud, tensor
from .paths import SHOTS
from .titles import (
    DEPTH_COLORS,
    FPS,
    METHODS,
    PANEL_H,
    PANEL_W,
    SECONDS,
    wipe_width,
)


def panel(cloud, camera, shot, wipe, palette):
    # Render at twice the delivered size to suppress point aliasing.
    rgb, z = cloud.render(*camera, 2 * PANEL_W, 2 * PANEL_H)
    if wipe:
        # Both panels share the same log z range, fixed for the whole shot.
        u = ((z / shot.radius).clamp_min(0.25).log2() + 2) / 3
        colors = palette[(u.clamp(0, 1) * 255).round().long()]
        colors = torch.where((z > 0).unsqueeze(-1), colors, 0)
        rgb[:, :, : 2 * wipe] = colors[:, : 2 * wipe].permute(2, 0, 1)
    return avg_pool2d(rgb, 2).permute(1, 2, 0).round().clamp(0, 255).byte()


def render(root):
    colors = np.array(DEPTH_COLORS)
    palette = tensor(
        np.stack(
            [
                np.interp(
                    np.linspace(0, len(colors) - 1, 256),
                    np.arange(len(colors)),
                    c,
                )
                for c in colors.T
            ],
            axis=1,
        )
    )
    for shot in SHOTS:
        folder = root / shot.name
        with np.load(folder / "reference.npz") as ref:
            reference = dict(ref)
        clouds = [
            Cloud(
                folder / f"{m}.npz",
                reference,
                np.array(shot.middle),
                shot.radius,
            )
            for m in METHODS
        ]
        count = FPS * SECONDS
        pixels = np.empty((count, 2, PANEL_H, PANEL_W, 3), dtype=np.uint8)
        for i in range(count):
            elapsed = i / FPS
            camera = shot.camera(i / (count - 1))
            wipe = wipe_width(elapsed)
            pixels[i] = (
                torch.stack(
                    [panel(c, camera, shot, wipe, palette) for c in clouds]
                )
                .cpu()
                .numpy()
            )
        np.save(folder / "panels.npy", pixels)
        print(shot.name, count, "frames")
        del clouds, pixels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    render(parser.parse_args().root)
