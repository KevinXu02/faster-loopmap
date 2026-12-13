"""Score the KITTI 00 recordings produced by benchmarks.teaser.drive.

Pass --preview to update progress.json next to the requested output. A replay
may still replace its latest pass with the averaged cameras. Preview scores
are provisional and never supply timing, tracks or data for the final report.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

METHODS = ("loopmap", "faster")
PROTOCOL = {
    "ate_m": "3D center RMSE in meters after one full Sim(3) fit per pass.",
    "tracks": "Aligned camera centers in the first color camera's x,z plane.",
    "depth_pct": (
        "Local sparse LiDAR AbsRel × 100 over all projected pixels, using "
        "the same scale as ATE. Nearest positive z per pixel."
    ),
    "auc5": (
        "Continuous pose AUC from 0 to 5 degrees in percent. All pairs i<j, "
        "camera j in frame i. Maximum of relative rotation and signed "
        "translation direction errors. Quaternion conversion without "
        "renormalization, checked against the LoopMap KITTI 00 viewer."
    ),
    "timing": (
        "First inference after model load, CPU RGB to synchronized output. "
        "Cumulative CUDA events just before the next pass, then final wall "
        "time in seconds. Separate replay for intermediate predictions."
    ),
    "terminal": (
        "Replay's returned cameras and depth, including any averaging. "
        "Full output hashes and stopping signals checked against timed run."
    ),
}


def align(estimated, reference):
    """Least-squares Umeyama fit with a positive scale and proper rotation."""
    x = estimated - estimated.mean(0)
    y = reference - reference.mean(0)
    u, singular, vt = np.linalg.svd(x.T @ y)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
        singular[-1] *= -1
    energy = np.sum(x**2)
    if energy <= 0 or singular.sum() <= 0:
        raise ValueError("Cannot fit a scale to degenerate camera centers")
    scale = singular.sum() / energy
    aligned = scale * x @ (u @ vt) + reference.mean(0)
    ate = np.sqrt(np.mean(np.sum((aligned - reference) ** 2, axis=1)))
    return aligned, float(scale), float(ate)


def quaternions(rotation):
    """Recover [w, x, y, z] via the largest diagonal of 4 q qᵀ.

    Use the input precision directly. Orthonormalizing these rotations first
    can shift the published KITTI example's AUC by several percentage points.
    """
    a, b, c, d, e, f, g, h, i = rotation.reshape(-1, 9).T
    diag = np.stack(
        (1 + a + e + i, 1 + a - e - i, 1 - a + e - i, 1 - a - e + i),
        axis=1,
    )
    q = np.empty_like(diag)
    largest = diag.argmax(1)
    for k, row in enumerate(
        (
            (diag[:, 0], h - f, c - g, d - b),
            (h - f, diag[:, 1], b + d, c + g),
            (c - g, b + d, diag[:, 2], f + h),
            (d - b, c + g, f + h, diag[:, 3]),
        )
    ):
        mask = largest == k
        for j, value in enumerate(row):
            q[mask, j] = value[mask]
    return q / (2 * np.sqrt(diag.max(1, keepdims=True)))


def relative(poses):
    """One relative pose per unordered pair, expressed in the earlier view."""
    i, j = np.triu_indices(len(poses), k=1)
    r, c = poses[:, :3, :3], poses[:, :3, 3]
    into_i = r[i].transpose(0, 2, 1)
    shift = np.einsum("nij,nj->ni", into_i, c[j] - c[i])
    length = np.linalg.norm(shift, axis=1, keepdims=True)
    return quaternions(into_i @ r[j]), shift / np.maximum(length, 1e-30)


def auc5(estimated, reference):
    q, t = estimated
    q0, t0 = reference
    rotation = 2 * np.arccos(np.abs((q * q0).sum(1)).clip(0, 1))
    direction = np.arccos((t * t0).sum(1).clip(-1, 1))
    error = np.rad2deg(np.maximum(rotation, direction))
    return float(100 * np.maximum(0, 1 - error / 5).mean())


def score(path, truth, pairs, lidar):
    with np.load(path) as data:
        poses = data["c2w"].astype(np.float64)
        depth = data["depth"]
    if poses.shape != truth.shape or not np.isfinite(poses).all():
        raise ValueError(f"Invalid camera array in {path}")
    if (
        depth.shape != lidar.shape
        or not np.isfinite(depth).all()
        or depth.min() <= 0
    ):
        raise ValueError(f"Invalid sparse depth in {path}")
    track, scale, ate = align(poses[:, :3, 3], truth[:, :3, 3])
    ratio = depth.astype(np.float64) * scale / lidar
    scores = dict(
        auc5=auc5(relative(poses), pairs),
        depth_pct=float(100 * np.abs(ratio - 1).mean()),
        ate_m=ate,
    )
    return track, scale, scores


def read(path):
    return json.loads(path.read_text())


def verified(path, digest):
    timed, replay = read(path / "timed.json"), read(path / "replay.json")
    for key in (
        "gpu",
        "rgb_sha256",
        "cap",
        "passes",
        "signals",
        "sha256",
        "averaged",
    ):
        if timed[key] != replay[key]:
            raise ValueError(f"Replay {key} mismatch in {path}")
    if timed["rgb_sha256"] != digest:
        raise ValueError(f"RGB hash mismatch in {path}")
    if len(bytes.fromhex(timed["sha256"])) != 32:
        raise ValueError(f"Invalid output hash in {path}")
    n = timed["passes"]
    seconds = np.asarray(timed["seconds"], dtype=float)
    signals = np.asarray(timed["signals"], dtype=float)
    if (
        not 1 <= n <= timed["cap"]
        or not 1 <= timed["averaged"] <= max(1, n - 2)
        or signals.shape != (n - 1,)
        or not np.isfinite(signals).all()
        or seconds.shape != (n,)
        or not np.isfinite(seconds).all()
        or not np.all(np.diff(seconds, prepend=0.0) > 0)
    ):
        raise ValueError(f"Invalid timing or pass history in {path}")
    expected = {f"{k:02d}.npz" for k in range(1, n + 1)}
    if {f.name for f in path.glob("*.npz")} != expected:
        raise ValueError(f"Missing or unexpected decoded passes in {path}")
    return dict(
        **timed,
        replay_sha256=replay["sha256"],
        signals_match=True,
        averaged_cameras=timed["averaged"],
    )


def stamp(path):
    stat = path.stat()
    return [stat.st_ino, stat.st_mtime_ns, stat.st_size]


def save(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, allow_nan=False) + "\n")
    temp.replace(path)


def preview(root, output, scene):
    """Update only new or replaced samples, including drive's final rewrite."""
    path = output.with_name("progress.json")
    old = read(path) if path.exists() else {}
    version = [stamp(root / "gt.npz"), stamp(Path(__file__))]
    if old.get("version") != version:
        old = {}
    result = dict(
        scene="KITTI 00",
        views=len(scene[0]),
        preview=True,
        version=version,
        methods={},
    )
    for name in METHODS:
        folder = root / name
        done = (folder / "replay.json").exists()
        previous = old.get("methods", {}).get(name, {})
        stamps, scores = [], []
        for i, file in enumerate(sorted(folder.glob("[0-9][0-9].npz"))):
            if file.stem != f"{i + 1:02d}":
                break
            identity = stamp(file)
            if previous.get("stamps", [])[i : i + 1] == [identity]:
                row = previous["scores"][i]
            else:
                _, _, row = score(file, *scene)
                print(name, i + 1, row, flush=True)
            stamps.append(identity)
            scores.append(row)
        result["methods"][name] = dict(
            passes=len(scores),
            replay_complete=done,
            scores=scores,
            stamps=stamps,
        )
    save(path, result)
    return result


def track_xz(centers):
    return centers[:, [0, 2]].round(4).tolist()


def report(root, output, *, preview_only=False):
    with np.load(root / "gt.npz") as data:
        ids = data["ids"]
        truth = data["c2w"].astype(np.float64)
        depth = data["depth"]
    if (
        truth.shape != (len(ids), 4, 4)
        or not np.isfinite(truth).all()
        or len(ids) < 3
        or not np.all(np.diff(ids) > 0)
        or depth.ndim != 3
        or len(depth) != len(ids)
    ):
        raise ValueError("Invalid KITTI reference")
    hw = depth.shape[1:]
    lidar = depth[np.isfinite(depth)]
    del depth
    if not lidar.size or lidar.min() <= 0:
        raise ValueError("Missing or invalid sparse reference")
    scene = (truth, relative(truth), lidar)
    if preview_only:
        return preview(root, output, scene)
    rgb = np.load(root / "images.npy", mmap_mode="r")
    if rgb.shape != (len(ids), 3, *hw) or rgb.dtype != np.float32:
        raise ValueError("RGB and ground truth dimensions disagree")
    digest = hashlib.sha256(rgb).hexdigest()
    methods = {name: verified(root / name, digest) for name in METHODS}
    for key in ("gpu", "cap"):
        if len({m[key] for m in methods.values()}) != 1:
            raise ValueError(f"Unmatched {key}")
    for name, method in methods.items():
        method.update(tracks=[], scores=[], scales=[])
        for k in range(1, method["passes"] + 1):
            # drive.py atomically replaces the final raw sample with the
            # returned reconstruction before it publishes replay.json.
            track, scale, row = score(root / name / f"{k:02d}.npz", *scene)
            method["tracks"].append(track_xz(track))
            method["scales"].append(scale)
            method["scores"].append(row)
            print(name, k, row, flush=True)
    result = dict(
        scene="KITTI 00",
        views=len(ids),
        frame_ids=ids.tolist(),
        reference=track_xz(truth[:, :3, 3]),
        methods=methods,
        protocol=PROTOCOL,
        resolution_hw=list(hw),
        reference_pixels=len(lidar),
        rgb_sha256=digest,
    )
    save(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    report(args.root, args.output, preview_only=args.preview)
