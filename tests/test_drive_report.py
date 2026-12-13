"""Known geometry and paired recording checks for the KITTI route."""

import hashlib
import json

import numpy as np
import pytest

from benchmarks.teaser import drive_report as drive


def cameras():
    poses = np.tile(np.eye(4), (4, 1, 1))
    poses[:, :3, 3] = [[0, 0, 0], [2, 0, 0], [0, 0, 2], [2, 0, 2]]
    return poses


def test_umeyama_uses_all_three_axes_and_metric_units():
    centers = cameras()[:, :3, 3]
    rotation = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    estimate = centers @ rotation / 4 + [7, 8, 9]
    reference = centers.copy()
    # Errors normal to the route plane cancel in the fit but remain in ATE.
    reference[:, 1] = [3, -3, -3, 3]
    track, scale, ate = drive.align(estimate, reference)
    np.testing.assert_allclose(track, centers, atol=1e-12)
    assert scale == pytest.approx(4)
    assert ate == pytest.approx(3)
    with pytest.raises(ValueError, match="degenerate"):
        drive.align(np.zeros_like(estimate), reference)


def test_auc_uses_signed_translation_in_first_camera_and_continuous_area():
    ref = cameras()[:2]
    prediction = ref.copy()
    angle = np.deg2rad(2.5)
    c, s = np.cos(angle), np.sin(angle)
    prediction[1, :2, :2] = [[c, -s], [s, c]]
    prediction[1, :2, 3] = [c, -s]
    # In camera 0 both errors are 2.5°. In camera 1 the direction misses
    # by 5°, so averaging over both directions would give only 25%.
    gt = drive.relative(ref)
    assert drive.auc5(drive.relative(prediction), gt) == pytest.approx(50)
    prediction[1, :2, 3] *= -1
    assert drive.auc5(drive.relative(prediction), gt) == 0


def test_auc_preserves_viewer_quaternion_precision():
    ref = cameras()[:2]
    prediction = ref.copy()
    # Exercise the 180-degree branch of the matrix conversion. Dividing
    # the resulting quaternions by their norms would erase this difference.
    ref[1, :3, :3] = np.diag([-1, -1, 1])
    angle = np.deg2rad(1.25)
    scale = (4 * np.cos(angle / 2) ** 2 - 1) / 3
    prediction[1, :3, :3] = ref[1, :3, :3] * scale
    assert drive.auc5(
        drive.relative(prediction), drive.relative(ref)
    ) == pytest.approx(75)


@pytest.fixture
def recording(tmp_path):
    poses = cameras()
    images = np.zeros((4, 3, 1, 2), dtype=np.float32)
    np.save(tmp_path / "images.npy", images)
    lidar = np.array([2, 4, 6, 8], dtype=np.float32)
    depth = np.full((4, 1, 2), np.nan)
    depth[:, 0, 1] = lidar
    np.savez(tmp_path / "gt.npz", c2w=poses, ids=np.arange(4), depth=depth)
    estimate = poses.copy()
    estimate[:, :3, 3] /= 2
    for name in drive.METHODS:
        folder = tmp_path / name
        folder.mkdir()
        for k in range(1, 5):
            np.savez(folder / f"{k:02d}.npz", c2w=estimate, depth=lidar / 2)
        record = dict(
            gpu="test",
            rgb_sha256=hashlib.sha256(images).hexdigest(),
            cap=4,
            passes=4,
            signals=[0.5, 0.4, 0.3],
            sha256="ab" * 32,
            averaged=2 if name == "faster" else 1,
        )
        (folder / "replay.json").write_text(json.dumps(record))
        record.update(seconds=[0.1, 0.2, 0.3, 0.4], events=[])
        (folder / "timed.json").write_text(json.dumps(record))
    return tmp_path


def test_final_report_uses_rewritten_terminal_sample_and_one_scale(recording):
    final = recording / "faster/04.npz"
    poses = cameras()
    poses[:, :3, 3] /= 2
    poses[:, 0, 3] *= -1
    np.savez(final, c2w=poses, depth=[1, 2, 3, 6])
    output = recording / "route.json"
    drive.report(recording, output)
    result = json.loads(output.read_text())
    method = result["methods"]["faster"]
    assert method["scores"][2]["auc5"] == pytest.approx(100)
    assert method["scores"][3]["auc5"] < 100
    assert method["scores"][3]["depth_pct"] == pytest.approx(12.5)
    assert method["tracks"][3] == result["reference"]
    assert method["averaged_cameras"] == 2
    assert method["seconds"] == [0.1, 0.2, 0.3, 0.4]
    assert result["methods"]["loopmap"]["scores"][3]["depth_pct"] == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sha256", "ed" * 32),
        ("signals", [0.5, 0.4, 0.31]),
        ("seconds", [0.1, 0.2, 0.2, 0.4]),
        ("rgb_sha256", "ef" * 32),
    ],
)
def test_refuse_unmatched_recordings(recording, field, value):
    path = recording / "loopmap/timed.json"
    record = json.loads(path.read_text())
    record[field] = value
    path.write_text(json.dumps(record))
    output = recording / "route.json"
    with pytest.raises(ValueError):
        drive.report(recording, output)
    assert not output.exists()


def test_preview_scores_only_changed_samples_and_omits_times(
    recording, monkeypatch
):
    folder = recording / "faster"
    (folder / "timed.json").unlink()
    (folder / "replay.json").unlink()
    output = recording / "route.json"
    drive.report(recording, output, preview_only=True)
    updated = folder / "updated.npz"
    np.savez(updated, c2w=cameras(), depth=[2, 4, 6, 16])
    updated.replace(folder / "04.npz")
    score = drive.score
    calls = []

    def observe(path, *args):
        calls.append(path)
        return score(path, *args)

    monkeypatch.setattr(drive, "score", observe)
    drive.report(recording, output, preview_only=True)
    assert not output.exists()
    assert calls == [folder / "04.npz"]
    progress = json.loads((recording / "progress.json").read_text())
    method = progress["methods"]["faster"]
    assert method["passes"] == 4
    assert not method["replay_complete"]
    assert method["scores"][-1]["depth_pct"] == pytest.approx(25)
    assert "seconds" not in method and "tracks" not in method
