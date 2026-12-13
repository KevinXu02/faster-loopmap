"""Render all decoded passes from a shared, gravity-aligned viewpoint."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from .cloud import Cloud, align, tensor
from .paths import SHOTS, unit
from .titles import PANEL_H, PANEL_W


@dataclass(frozen=True)
class Cut:
    # Local XYZ in reference units, centered on the reference camera centroid.
    lower: tuple
    upper: tuple
    angle: float
    yaw: float
    elevation: float
    width: float


CUTS = {
    "study": Cut(
        (-2.35, -1.43, -1.19), (3.3, 2.37, 1.35), 0.076, 0.28, 0.51, 8.1
    ),
    "nyc_living_room": Cut(
        (-1.88, -1.48, -1.01), (2.15, 2.06, 1.16), 0.181, -0.45, 0.50, 6.53
    ),
    "ai_031_008": Cut(
        (-5.46, -1.40, -1.36), (3.34, 4.60, 1.44), 0.0, -0.36, 0.67, 12.0
    ),
}


def basis(shot, cut):
    up = -unit(np.asarray(shot.down))
    right = unit(np.array([1.0, 0.0, 0.0]) - up * up[0])
    forward = np.cross(up, right)
    c, s = np.cos(cut.angle), np.sin(cut.angle)
    return np.stack([right, forward, up], axis=1) @ np.array(
        [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    )


def samples(positions, count):
    # The indices are fixed for the entire comparison, including early passes.
    idx = [np.linalg.norm(positions, axis=1).argmin()]
    dist = np.full(len(positions), np.inf)
    for _ in range(1, count):
        dist = np.minimum(
            dist, np.linalg.norm(positions - positions[idx[-1]], axis=1)
        )
        idx.append(dist.argmax())
    return idx


class Room:
    def __init__(self, shot, directory, cut):
        self.shot = shot
        self.cut = cut
        with np.load(directory / "reference.npz") as f:
            self.ref = dict(f)
        self.basis = basis(shot, cut)
        self.lower, self.upper = np.asarray(cut.lower), np.asarray(cut.upper)
        self.center = 0.5 * (self.lower + self.upper)
        centers = self.ref["c2w"][:, :3, 3]
        self.origin = centers.mean(0)
        positions = (centers - self.origin) @ self.basis
        inside = np.flatnonzero(
            ((positions > self.lower) & (positions < self.upper)).all(1)
        )
        self.ids = inside[samples(positions[inside], 8)]

    def cloud(self, path):
        cloud = Cloud(path, self.ref, self.origin, self.shot.radius)
        pts = (cloud.points[:, :3] - tensor(self.origin)) @ tensor(self.basis)
        valid = ((pts > tensor(self.lower)) & (pts < tensor(self.upper))).all(1)
        pts = pts[valid]
        # Reject isolated returns using the same scale and minimum occupancy
        # throughout a scene. Only the camera used to inspect it can move.
        cells = ((pts - tensor(self.lower)) * (420 / self.cut.width)).long()
        keys = cells[:, 0] + 384 * (cells[:, 1] + 384 * cells[:, 2])
        weights = torch.zeros(384**3, device="cuda", dtype=torch.int32)
        weights.scatter_add_(0, keys, torch.ones_like(keys, dtype=torch.int32))
        mask = weights[keys] >= 3
        cloud.points = cloud.points[valid][mask].contiguous()
        cloud.points[:, :3] = pts[mask] - tensor(self.center)
        cloud.points[:, 3] = 1.0
        cloud.rgb = cloud.rgb[valid][mask].contiguous()
        with np.load(path) as f:
            pose, _ = align(f["poses"], self.ref["c2w"])
            k = f["K"][self.ids]
        centers = (
            pose[self.ids, :3, 3] - self.origin
        ) @ self.basis - self.center
        h, w = self.ref["rgb"].shape[1:3]
        corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]])
        rays = (
            self.basis.T @ pose[self.ids, :3, :3] @ np.linalg.inv(k) @ corners.T
        ).transpose(0, 2, 1)
        cloud.cameras = np.concatenate(
            [
                centers[:, None],
                centers[:, None] + 0.021 * self.cut.width * rays,
            ],
            1,
        )
        return cloud

    def view(self, cloud, method, yaw, elevation):
        cut = self.cut
        eye = unit(
            np.array(
                [
                    -np.sin(yaw) * np.cos(elevation),
                    -np.cos(yaw) * np.cos(elevation),
                    np.sin(elevation),
                ]
            )
        )
        forward = -eye
        right = unit(np.cross(forward, [0.0, 0.0, 1.0]))
        down = np.cross(forward, right)
        r = np.stack([right, down, forward], axis=1)
        dist = cut.width * 1.65
        center = eye * dist
        fov = np.degrees(2 * np.arctan(0.5 * cut.width / dist))
        w, h = PANEL_W * 2, PANEL_H * 2
        rgb, z = cloud.render(r, center, fov, w, h)
        rgb = torch.where(
            z[None] > 0, rgb, tensor([19.0, 25.0, 33.0])[:, None, None]
        )
        rgb = F.avg_pool2d(rgb, 2).permute(1, 2, 0).round().clamp(0, 255).byte()
        view = Image.fromarray(rgb.cpu().numpy())
        overlay = Image.new("RGBA", (w, h))
        pen = ImageDraw.Draw(overlay)
        ink = (
            (183, 241, 255, 216)
            if method == "loopmap"
            else (198, 255, 141, 220)
        )
        q = (cloud.cameras - center) @ r
        pixels = (
            (q[:, :, :2] / q[:, :, 2:] * w * dist / cut.width + [w / 2, h / 2])
            .round()
            .astype(int)
        )
        for cam in pixels:
            c, *v = map(tuple, cam.tolist())
            lines = [v + [v[0]], *[[c, p] for p in v]]
            for color, width in [((8, 18, 34, 148), 5), (ink, 2)]:
                for line in lines:
                    pen.line(line, color, width, joint="curve")
            x, y = c
            pen.ellipse((x - 5, y - 5, x + 5, y + 5), ink, (5, 17, 23, 200), 2)
        overlay = overlay.resize(view.size, Image.Resampling.LANCZOS)
        view.paste(overlay, mask=overlay.getchannel("A"))
        return view


def preview(source, dest):
    page = Image.new("RGB", (PANEL_W * 2, PANEL_H * 3))
    for row, shot in enumerate(SHOTS):
        folder = source / shot.name
        cut = CUTS[shot.name]
        room = Room(shot, folder, cut)
        for column, yaw in enumerate((cut.yaw, cut.yaw * 0.35)):
            cloud = room.cloud(folder / "loopmap.npz")
            frame = room.view(cloud, "loopmap", yaw, cut.elevation)
            page.paste(frame, (column * PANEL_W, row * PANEL_H))
        print(shot.name, len(cloud.points), flush=True)
    page.save(dest, quality=95)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--preview", type=Path)
    a = p.parse_args()
    if a.preview:
        preview(a.source, a.preview)
