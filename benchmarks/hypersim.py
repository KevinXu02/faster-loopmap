"""Load calibrated test views with rectified optical-axis depths."""

import json

import numpy as np
from loopmap.inference import load_image_sequence
from PIL import Image

TEST = ("ai_001_010", "ai_031_008", "ai_054_005")


def load_scene(root, name, count, long_side=512):
    if name not in TEST:
        raise ValueError(f"Unknown Hypersim scene {name!r}")
    path = root / name / "cam_00"
    meta = json.loads((path / "meta.json").read_text())
    split = "test"
    ids = meta["frame_ids"]
    if meta["format_version"] != 1 or meta["split"] != split:
        raise ValueError(f"Unexpected Hypersim format or split at {path}")
    if not 1 <= count <= len(ids) or ids != sorted(set(ids)):
        raise ValueError(
            f"Bad frame list or count for {name} ({len(ids)} frames)"
        )
    # Check the original C2W transforms before sampling. For example the
    # first processed ai_031_004 rotation has determinant close to 1000.
    cameras = {}
    excluded = []
    for i in ids:
        with np.load(path / f"{i:06d}_cam.npz") as cam:
            pose = cam["pose"].astype(np.float64)
            k = cam["intrinsics"].astype(np.float64)
        r = pose[:3, :3]
        if (
            not np.isfinite(pose).all()
            or not np.isfinite(k).all()
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
            or abs(np.linalg.det(r) - 1) > 1e-5
            or not np.allclose(pose[-1], [0, 0, 0, 1])
        ):
            excluded.append(i)
        else:
            cameras[f"{i:06d}"] = (pose, k)
    ids = [i for i in ids if i not in excluded]
    if count > len(ids):
        raise ValueError(f"{name} has only {len(ids)} valid cameras")
    indices = np.rint(np.linspace(0, len(ids) - 1, count)).astype(int)
    stems = [f"{ids[i]:06d}" for i in indices]
    paths = [str(path / f"{s}_rgb.png") for s in stems]
    seq = load_image_sequence(paths, long_side=long_side)
    poses, intrinsics, depths = [], [], []
    for stem, transform in zip(stems, seq.transforms, strict=True):
        pose, k = cameras[stem]
        poses.append(pose)
        intrinsics.append(transform.source_to_inference @ k)
        z = np.load(path / f"{stem}_depth.npy")
        if z.shape != transform.source_hw or transform.exif_orientation != 1:
            raise ValueError(f"Depth or orientation mismatch at {stem}")
        z = Image.fromarray(z).resize(
            transform.inference_hw[::-1], Image.Resampling.NEAREST
        )
        z = np.array(z, dtype=np.float32)
        z[(z <= 0) | ~np.isfinite(z)] = np.nan
        depths.append(z)
    return dict(
        images=seq.images,
        c2w=np.stack(poses),
        K=np.stack(intrinsics),
        depth=np.stack(depths),
        paths=paths,
        split=split,
        excluded=excluded,
        reference="Hypersim metric z",
    )
