"""Geometry, filter, and binary format checks for the 3D comparison."""

import base64
import hashlib
import json
import shutil
import subprocess

import numpy as np
import pytest

from benchmarks.teaser import viewer


@pytest.mark.parametrize("normalized", [False, True])
def test_native_thumbnail_matches_one_input_exactly(tmp_path, normalized):
    from PIL import Image

    pixels = np.arange(10 * 4 * 7 * 3).astype(np.uint8).reshape(10, 4, 7, 3)
    inputs = pixels.astype(np.float32) / 255 if normalized else pixels
    viewer.photo("berlin", inputs, tmp_path)
    with Image.open(tmp_path / "view-berlin.webp") as image:
        np.testing.assert_array_equal(np.asarray(image), pixels[9])


def unpack(packed):
    raw = np.frombuffer(base64.b64decode(packed["z"]), dtype=np.uint8)
    a, b, upper = raw.astype(np.uint16).reshape(-1, 3).T
    code = np.stack((a + 256 * (upper % 16), b + 256 * (upper // 16)), 1)
    z = np.exp(packed["logMin"] + (code.astype(float) - 1) * packed["logStep"])
    return np.where(code, z, 0).reshape(-1)


def test_pair_packing_preserves_drop_mask_and_depth_precision():
    z = np.geomspace(0.1, 90, 200)
    z[1::7] = 0
    packed = viewer.pack_depth(z)
    assert packed["count"] == np.count_nonzero(z)
    assert len(base64.b64decode(packed["z"])) == 300
    np.testing.assert_allclose(unpack(packed), z, rtol=0.00084)
    np.testing.assert_allclose(unpack(viewer.pack_depth(np.ones(8))), 1)
    for invalid in (np.zeros(4), np.ones(3), np.array([1, np.nan])):
        with pytest.raises(ValueError):
            viewer.pack_depth(invalid)


def test_camera_unprojection_includes_skew_and_pixel_center():
    pose = np.eye(4)[None]
    pose[0, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    pose[0, :3, 3] = [2, 5, 8]
    k = np.array([[[6, 1, 3], [0, 4, 2], [0, 0, 1]]])
    frame = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    center = np.array([-1, 1, 2])
    cameras = viewer.rays(pose, k, frame, center)
    xyz = viewer.unproject(
        cameras, np.array([2 * 12 + 3, 6 * 12 + 10]), np.array([2, 4]), 10, 12
    )
    expected = np.array([[0, 0, 2], [4, 4, 4]])
    expected = expected @ pose[0, :3, :3].T + pose[0, :3, 3]
    np.testing.assert_allclose(xyz, (expected - center) @ frame, atol=1e-6)


def test_discontinuity_filter_stays_inside_each_image():
    z = np.ones((2, 5, 5), np.float32)
    z[1] = 20
    z[0, 0, 0] = 2
    depth, mask = viewer.valid_depth(z, np.arange(z.size))
    np.testing.assert_array_equal(depth, z.ravel())
    expected = np.ones_like(z, bool)
    expected[0, :2, :2] = False
    np.testing.assert_array_equal(mask, expected.ravel())


def test_selection_is_symmetric_across_methods():
    a = np.arange(30).reshape(-1, 3).astype(float)
    z = np.ones(10)
    A = (None, np.r_[0, z[1:]], a, 1)
    B = (None, np.r_[z[:-1], 0], a * 1.03, 1)

    def pick(items):
        return viewer.select(items, 10, 8, np.random.default_rng(5), True)

    ids = pick((A, B))
    assert len(np.unique(ids)) == 8
    np.testing.assert_array_equal(ids, pick((B, A)))


def test_fractional_sampling_stride_cannot_repeat_a_pixel():
    rng = np.random.default_rng(420)
    ids = viewer.stratified_pixels(8001, rng, limit=5000)
    assert len(ids) == 5000 and np.all(np.diff(ids) > 0)
    assert ids.min() >= 0 and ids.max() < 8001
    np.testing.assert_array_equal(
        viewer.stratified_pixels(10, rng), np.arange(10)
    )


def test_sky_mask_uses_sparse_sample_offsets_and_validates_shape(tmp_path):
    sky = np.zeros((2, 3, 4), dtype=bool)
    sky[0, 2, 1] = sky[1, 1, 3] = True
    source = tmp_path / "sky.npy"
    pixels = np.array([23, 9, 11, 19, 0])
    np.save(source, sky)
    kept, digest = viewer.sky_candidates(tmp_path, sky.shape, pixels)
    np.testing.assert_array_equal(kept, [0, 2, 4])
    assert digest == hashlib.sha256(sky).hexdigest()
    for bad in (sky.astype(np.uint8), sky.swapaxes(1, 2), np.ones_like(sky)):
        np.save(source, bad)
        with pytest.raises(ValueError, match="sky.npy"):
            viewer.sky_candidates(tmp_path, sky.shape, pixels)


def test_timeline_unprojection_and_terminal_hash(tmp_path):
    # Deliberately unequal iteration counts on a planar reference trajectory.
    rgb = np.arange(4 * 6 * 8 * 3, dtype=np.uint8).reshape(4, 6, 8, 3)
    poses = np.tile(np.eye(4), (4, 1, 1))
    poses[:, :3, 3] = [[0, 0, 0], [4, 0, 0], [0, 0, 4], [4, 0, 4]]
    k = np.tile([[8, 0, 4], [0, 8, 3], [0, 0, 1]], (4, 1, 1))
    np.savez(tmp_path / "reference.npz", rgb=rgb, c2w=poses, K=k)
    images = np.ascontiguousarray(rgb.transpose(0, 3, 1, 2), dtype=np.float32)
    digest = hashlib.sha256(images / 255).hexdigest()
    scores = {}
    for method, count in zip(viewer.METHODS, (2, 3), strict=True):
        folder = tmp_path / method
        folder.mkdir()
        scores[method] = [{"scale": 2.0}] * count
        pred = poses.copy()
        pred[:, :3, 3] *= 0.5
        for i in range(1, count + 1):
            depth = np.full(rgb.shape[:3], i * 0.05, dtype=np.float32)
            np.savez(folder / f"{i:02d}.npz", poses=pred, K=k, depth=depth)
        fingerprint = hashlib.sha256()
        for arr in (pred, k, depth):
            fingerprint.update(arr)
        trace = dict(
            method=method,
            passes=count,
            seconds=list(range(1, count + 1)),
            input_sha256=digest,
            sha256=fingerprint.hexdigest(),
        )
        (folder / "trace.json").write_text(json.dumps(trace))
    (tmp_path / "scores.json").write_text(json.dumps(scores))

    def write():
        viewer.export("fixture", tmp_path, tmp_path, tmp_path, 100)

    write()
    out = tmp_path / "cloud-fixture.js"
    data = json.loads(out.read_text()[len(viewer.DECODER) : -3])
    assert data["n"] == 100
    pixels = np.frombuffer(base64.b64decode(data["pixels"]), dtype="<u4")
    colors = np.frombuffer(base64.b64decode(data["colors"]), np.uint8)
    np.testing.assert_array_equal(
        colors.reshape(-1, 3), rgb.reshape(-1, 3)[pixels]
    )
    z = unpack(data["methods"]["faster"][2])
    np.testing.assert_allclose(z, 0.30)
    assert data["methods"]["loopmap"][1]["seconds"] == 2
    if node := shutil.which("node"):
        script = """
            global.window = {};
            require(process.argv[1]);
            const d = window.LOOP_CLOUDS.fixture;
            const state = d.decode('faster', 2);
            console.log(JSON.stringify([state.count, [...state.xyz]]));
        """
        count, values = json.loads(
            subprocess.check_output([node, "-e", script, out])
        )
        assert count == len(pixels)
        reference = np.frombuffer(base64.b64decode(data["reference"]), "<f4")
        expected = viewer.unproject(
            reference.reshape(-1, 3, 4), pixels, z, 6, 8
        )
        np.testing.assert_allclose(
            np.array(values).reshape(-1, 3), expected, atol=1e-6
        )
    # With enough non-sky samples, filtering must not reduce the budget.
    sky = np.zeros(rgb.shape[:-1], dtype=bool)
    sky[:, :2] = True
    sky[3, 2:4] = True
    np.save(tmp_path / "sky.npy", sky)
    write()
    masked = json.loads(out.read_text()[len(viewer.DECODER) : -3])
    ids = np.frombuffer(base64.b64decode(masked["pixels"]), "<u4")
    assert masked["skySHA256"] == hashlib.sha256(sky).hexdigest()
    assert len(ids) == 100 and not sky.ravel()[ids].any()
    for method in viewer.METHODS:
        assert all(s["count"] == 100 for s in masked["methods"][method])
    np.savez(tmp_path / "faster/03.npz", poses=pred, K=k, depth=depth * 2)
    with pytest.raises(ValueError, match="Terminal output hash"):
        write()
