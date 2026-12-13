"""Camera paths in the three input datasets’ reference coordinates."""

from dataclasses import dataclass

import numpy as np


def unit(v):
    return v / np.linalg.norm(v)


@dataclass(frozen=True)
class Shot:
    name: str
    title: str
    source: str
    start: tuple
    middle: tuple
    end: tuple
    target: tuple
    down: tuple
    radius: float
    fov: float

    def camera(self, t):
        # Quadratic dolly path with eased endpoints.
        t = t * (0.45 + 0.55 * t * (3 - 2 * t))
        c = (
            np.array(self.start) * (1 - t) ** 2
            + np.array(self.middle) * 2 * (1 - t) * t
            + np.array(self.end) * t**2
        )
        forward = unit(self.target - c)
        right = unit(np.cross(self.down, forward))
        down = np.cross(forward, right)
        return np.stack([right, down, forward], axis=1), c, self.fov


SHOTS = (
    Shot(
        "study",
        "Berlin study",
        "SMERF",
        (-3.63, 0.82, 2.15),
        (-2.87, 0.30, 2.64),
        (-2.10, 0.47, 2.39),
        (-3.04, 0.89, 4.45),
        (0.145, 0.987, -0.063),
        2.2,
        81.0,
    ),
    Shot(
        "ai_031_008",
        "Fountain court",
        "Hypersim",
        (-1.08, -5.18, 1.4),
        (-1.78, -4.78, 1.24),
        (-2.88, -4.16, 1.22),
        (-2.04, -0.21, 0.70),
        (0.0, 0.0, -1.0),
        4.9,
        56.0,
    ),
    Shot(
        "nyc_living_room",
        "New York living room",
        "SMERF",
        (2.62, -0.38, 1.07),
        (3.12, -0.38, 1.57),
        (3.68, -0.38, 1.0),
        (5.08, 0.18, 0.84),
        (0.034, 0.958, 0.284),
        2.02,
        81.0,
    ),
)
