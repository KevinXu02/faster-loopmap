"""The viewer shows real attention, including small cross-image weights."""

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from web.attention import START, encode

ROOT = Path(__file__).resolve().parents[1]


def test_absolute_readout_is_independent_of_intensity():
    n = 32
    pair = np.zeros((3, n, n))
    pair[:, :, 7] = 0.000001
    by_view = np.zeros((3, n, 16))
    by_view[:, :, 1] = 1
    maps = encode(
        dict(
            pair=pair,
            by_view=by_view,
            top_mass=np.ones((3, n)),
            matrix=np.zeros((3, n + 32, n + 32)),
        ),
        n,
    )
    assert maps["mass"][0][4] == 0.000001
    assert maps["peak"][0][4] == 7
    assert unpack(maps["photo"])[4, 7].tolist() == [255] * 3


def unpack(encoded):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded))))


def test_published_captures():
    info = json.loads((ROOT / "results/attention.json").read_text())
    assert set(info) == set(START)
    for scene, row in info.items():
        w, h = row["resolution_hw"][::-1]
        n = row["patches"]
        assert row["views"] == len(set(row["indices"])) == 16
        assert row["layer"] == 15 and row["heads"] == ["mean", 8, 5]
        assert row["iterations"] == [1, 2, 4, 8]
        for i in (0, 1):
            with Image.open(ROOT / f"web/attention-{scene}-{i}.webp") as img:
                assert img.size == (w, h)
        for step in row["iterations"]:
            key = f"{scene}-{step}"
            src = (ROOT / f"web/attention-{key}.js").read_text().strip()
            data = json.loads(
                src.removeprefix(
                    f'window.LoopMapAttention("{key}",'
                ).removesuffix(");")
            )
            assert data["width"] * data["height"] == n
            assert 0 <= data["start"] < n
            assert data["blocks"] == (n // 8 + 4) // 5
            photo = unpack(data["photo"])
            assert photo.shape == (n, n, 3)
            assert unpack(data["matrix"]).shape == (n + 32, n + 32, 3)
            for channel in range(3):
                peak = data["peak"][channel]
                assert (photo[np.arange(n), peak, channel] == 255).all()
            mass = np.asarray(data["mass"])
            assert mass.shape == (3, n)
            assert ((mass >= 0) & (mass <= 1)).all()
            top = np.mean(data["top"], axis=1)
            np.testing.assert_allclose(
                top, row["photo_1_mean_top_mass"][str(step)], atol=1e-7
            )
            assert 0.949 <= top[1] < 0.965 and 0.25 <= top[2] < 0.355
