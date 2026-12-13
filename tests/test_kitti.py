"""Exercise KITTI 00 calibration, pose order and projected sparse depth."""

import numpy as np
import pytest
from PIL import Image

from benchmarks.teaser.kitti import load_scene, sample_ids


def test_kitti_color_camera_and_lidar(tmp_path):
    seq = tmp_path / "sequences/00"
    (seq / "image_2").mkdir(parents=True)
    (seq / "velodyne").mkdir()
    (tmp_path / "poses").mkdir()

    gray = np.tile(np.eye(4), (4, 1, 1))
    gray[:, 0, 3] = np.arange(4)
    gray[2, :2, :2] = [[0, 1], [-1, 0]]
    np.savetxt(tmp_path / "poses/00.txt", gray[:, :3].reshape(4, 12))
    k = np.array([[10, 0, 15.5], [0, 10, 7.5], [0, 0, 1.0]])
    offset = np.array([0.2, 0.3, 0.4])
    p2 = k @ np.column_stack((np.eye(3), offset))
    tr = np.column_stack((np.eye(3), -offset))
    calib = seq / "calib.txt"
    calib.write_text("P2: " + " ".join(map(str, p2.ravel())) + "\n")
    for i in range(4):
        path = seq / "image_2" / f"{i:06d}.png"
        Image.new("RGB", (32, 16), (i, 2, 3)).save(path)

    assert sample_ids(tmp_path, 2) == [0, 3]
    ids = [2, 3, 1]
    assert load_scene(tmp_path, ids, 64)["depth"] is None
    with pytest.raises(ValueError, match="unique"):
        load_scene(tmp_path, [2, 2], 64)

    # The first two returns share a pixel. Others are behind or off screen.
    pts = np.array(
        [[0.5, 0.5, 5, 0], [0.3, 0.3, 3, 0.1], [0, 0, -3, 1], [12, 0, 0.01, 1]],
        dtype="<f4",
    )
    for i in ids:
        pts.tofile(seq / "velodyne" / f"{i:06d}.bin")
    with pytest.raises(ValueError, match="Tr"):
        load_scene(tmp_path, ids, 64)
    with pytest.raises(FileNotFoundError):
        load_scene(tmp_path, [0, 1], 64)
    with calib.open("a") as stream:
        stream.write("Tr: " + " ".join(map(str, tr.ravel())) + "\n")

    scene = load_scene(tmp_path, ids, 64)
    expected = gray.copy()
    expected[:, :3, 3] -= gray[:, :3, :3] @ offset
    np.testing.assert_allclose(
        scene["c2w"], np.linalg.inv(expected[2]) @ expected[ids], atol=1e-10
    )
    np.testing.assert_allclose(
        scene["K"][0], [[20, 0, 31.5], [0, 20, 15.5], [0, 0, 1]]
    )
    assert [int(p.stem) for p in scene["paths"]] == ids
    assert scene["images"].shape == (3, 3, 32, 64)
    assert np.isfinite(scene["depth"]).sum() == 3
    np.testing.assert_allclose(scene["depth"][:, 18, 34], 3)
