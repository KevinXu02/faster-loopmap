"""Recover the 512 original LIN photos using the published viewer poses.

The raw JPEGs stay byte-identical. Only the model inputs are resized.
The VidMap annotation bundle contains calibrated cameras for the iOS session.
"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

SESSION = "ios_2022-02-10_14.47.24"
DIGEST = "cd0af3e7cc0e78a1fe7cb210540ca6e2e4a601e5b768889e1c941fa5794e97b2"


def match(local, target):
    """Find the unique registered frame for each pose relative to frame 0."""
    relative = np.linalg.inv(local[0]) @ local
    dist, index = cKDTree(relative[:, :3, 3]).query(target[:, :3, 3])
    if len(set(index)) != len(target) or dist.max() > 1e-5:
        raise ValueError("Unmatched reference centers")
    poses = relative[index]
    error = np.abs(poses[:, :3, :3] - target[:, :3, :3]).max()
    if error > 1e-6 or not np.all(np.diff(index) > 0):
        raise ValueError("Mismatched rotation or frame order")
    return index, poses, float(dist.max()), float(error)


def inputs(model, viewer):
    import pycolmap

    scene = json.loads(viewer.read_bytes().split(b"] = ", 1)[1].rstrip(b";\n "))
    gt = scene["layers"][0]
    if gt["label"] != "Ground-truth cameras":
        raise ValueError("Expected the LaMAR reference layer")
    target = np.array(gt["c2w"]).reshape(512, 4, 4)
    rec = pycolmap.Reconstruction(model)
    frames = sorted(
        (im for im in rec.images.values() if im.name.startswith(SESSION + "/")),
        key=lambda im: im.name,
    )
    mats = np.array([im.cam_from_world().inverse().matrix() for im in frames])
    keep = np.flatnonzero(np.any(mats[:, :3, 3] != 0, axis=1))
    local = np.tile(np.eye(4), (len(keep), 1, 1))
    local[:, :3] = mats[keep]
    idx, poses, distance, rotation = match(local, target)
    frames = [frames[i] for i in keep[idx]]
    names = [Path(im.name).name for im in frames]
    intrinsics = np.stack(
        [rec.camera(im.camera_id).calibration_matrix() for im in frames]
    )
    return names, poses, intrinsics, distance, rotation


def extract(args):
    from loopmap.inference import load_image_sequence

    with args.archive.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != DIGEST:
            raise ValueError("Expected the original LIN iOS session archive")
    names, poses, K, distance, rotation = inputs(args.model, args.viewer)
    images = args.raw / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows = []
    paths = []
    with zipfile.ZipFile(args.archive) as source:
        sensors = {}
        for line in source.read(SESSION + "/sensors.txt").decode().splitlines():
            row = [v.strip() for v in line.split(",")]
            if row[2:4] == ["camera", "PINHOLE"]:
                sensors[row[0].removeprefix("cam_phone_")] = list(
                    map(float, row[4:])
                )
        for i, name in enumerate(names):
            member = f"{SESSION}/raw_data/images/{name}"
            data = source.read(member)
            out = images / f"{i:04d}.jpg"
            if not out.exists():
                out.write_bytes(data)
            if out.read_bytes() != data:
                raise ValueError(f"Unrelated existing file {out}")
            w, h, fx, fy, cx, cy = sensors[Path(name).stem]
            with Image.open(out) as image:
                if image.size != (w, h) or (w, h) != (1440, 1920):
                    raise ValueError("Unexpected camera orientation")
            np.testing.assert_allclose(
                K[i], [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], atol=1e-6
            )
            paths.append(out)
            rows.append(
                dict(
                    index=i,
                    file="images/" + out.name,
                    source=member,
                    sha256=hashlib.sha256(data).hexdigest(),
                )
            )
    (args.raw / "frames.json").write_text(json.dumps(rows, indent=2) + "\n")
    np.save(args.raw / "c2w.npy", poses)
    np.save(args.raw / "K.npy", K)
    rgb = np.empty((len(paths), 512, 384, 3), dtype=np.uint8)
    for start in range(0, len(paths), 16):
        x = load_image_sequence(paths[start : start + 16]).images
        rgb[start : start + len(x)] = np.rint(
            x.numpy().transpose(0, 2, 3, 1) * 255
        )
    K[:, :2] *= 512 / 1920
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "reference.npz", rgb=rgb, c2w=poses, K=K)
    metadata = dict(
        scene="lamar",
        session=SESSION,
        archive_sha256=DIGEST,
        views=len(paths),
        resolution_hw=list(rgb.shape[1:3]),
        max_center_error_m=distance,
        max_rotation_entry_error=rotation,
        frames=names,
    )
    (args.output / "input.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(SESSION, len(paths), distance, rotation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("archive", "model", "viewer", "raw", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    extract(parser.parse_args())
