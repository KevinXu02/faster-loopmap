"""Pack matched RGB, predicted camera rays and depths for a local 3D viewer.

Run python -m benchmarks.teaser.viewer --scene study from the project root.
Other full-frame recordings can use --source DIR containing reference.npz,
scores.json and a trace.json and NN.npz per iteration in each method folder.
To remove sky, put a boolean sky.npy in that same source directory. Its
V,H,W axes must match the RGB input. True marks a pixel to exclude from
both clouds at every iteration. Scores and the input photo are unchanged.
"""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np

from .cloud import align
from .iteration_view import CUTS, basis, samples
from .paths import SHOTS, unit

METHODS = ("loopmap", "faster")
LIMIT = 20_000_000
PHOTO = {"berlin": 9, "kitti": 325, "lamar": 410, "spires": 57}
# World up from the corresponding LoopMap reconstruction viewers.
UP = {
    "berlin": [-0.14636, -0.98703, 0.06595],
    "lamar": [0.03198, -0.96726, -0.25178],
    "spires": [0.00498, -0.00327, 0.99998],
}

# All scene files use the same small, synchronous decoder. No fetch, worker
# or compressed-stream polyfill is required to open a comparison over file://.
DECODER = """
(function (data) {
  'use strict';
  function bytes(s) {
    const raw = atob(s), a = new Uint8Array(raw.length);
    for (let i = 0; i < a.length; ++i) a[i] = raw.charCodeAt(i);
    return a;
  }
  const px = new Uint32Array(bytes(data.pixels).buffer);
  const colors = bytes(data.colors), n = data.n, w = data.w, area = w * data.h;
  delete data.pixels;
  delete data.colors;
  data.reference = new Float32Array(bytes(data.reference).buffer);
  data.decode = function (method, index) {
    const state = data.methods[method][index];
    const cameras = new Float32Array(bytes(state.cam).buffer);
    const codes = bytes(state.z), depth = new Float32Array(4096);
    for (let i = 1; i < 4096; ++i)
      depth[i] = Math.exp(state.logMin + (i - 1) * state.logStep);
    const xyz = new Float32Array(3 * n), rgb = new Uint8Array(3 * n);
    let count = 0;
    for (let i = 0; i < n; ++i) {
      const j = (i >> 1) * 3, odd = i & 1;
      const code = codes[j+odd] | (((codes[j+2] >> (4*odd)) & 15) << 8);
      if (!code) continue;
      const d = depth[code], p = px[i], c = 12 * ((p / area) | 0);
      const x = p % w, y = ((p % area) / w) | 0, out = 3 * count++;
      for (let a = 0; a < 3; ++a) {
        const k = c + 4 * a;
        const ray = x*cameras[k] + y*cameras[k+1] + cameras[k+2];
        xyz[out+a] = cameras[k+3] + d*ray;
        rgb[out+a] = colors[3*i+a];
      }
    }
    return {xyz, rgb, cameras, count};
  };
  (window.LOOP_CLOUDS ||= {})[data.id] = data;
})("""


def load(path):
    return json.loads(path.read_text())


def b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr)).decode("ascii")


def photo(scene, rgb, output):
    """Write one unchanged model input in lossless WebP at native size."""
    from PIL import Image

    pixels = rgb[PHOTO[scene]]
    if pixels.dtype != np.uint8:
        raw = np.rint(pixels * 255).astype(np.uint8)
        np.testing.assert_array_equal(raw.astype(np.float32) / 255, pixels)
        pixels = raw
    output.mkdir(parents=True, exist_ok=True)
    dest = output / f"view-{scene}.webp"
    temp = dest.with_suffix(".tmp")
    Image.fromarray(pixels).save(temp, format="WEBP", lossless=True)
    with Image.open(temp) as decoded:
        np.testing.assert_array_equal(np.asarray(decoded), pixels)
    temp.replace(dest)


def rays(poses, k, frame, center):
    """Three rows per camera, each ending in one coordinate of the center."""
    axes = (
        np.zeros((len(poses), 3, 3))
        if k is None
        else frame.T @ poses[:, :3, :3] @ np.linalg.inv(k.astype(float))
    )
    xyz = (poses[:, :3, 3] - center) @ frame
    return np.concatenate([axes, xyz[:, :, None]], axis=2).astype("<f4")


def orientation(scene, poses):
    """Use exactly the film's indoor cut and a common Z-up viewing frame."""
    positions = poses[:, :3, 3]
    if scene in CUTS:
        cut = CUTS[scene]
        frame = basis(next(s for s in SHOTS if s.name == scene), cut)
        lower, upper = np.array(cut.lower), np.array(cut.upper)
        center = positions.mean(0) + frame @ ((lower + upper) / 2)
        half = (upper - lower) / 2
        width, yaw, elevation = cut.width, cut.yaw, cut.elevation
    else:
        if scene == "kitti":
            frame = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        else:
            up = unit(np.array(UP.get(scene, -poses[:, :3, 1].mean(0))))
            right = unit(np.array([1, 0, 0]) - up * up[0])
            frame = np.stack([right, np.cross(up, right), up], axis=1)
            if np.ptp(positions @ frame, axis=0)[1] > np.ptp(positions @ right):
                frame = frame @ [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        local = positions @ frame
        low, high = local.min(0), local.max(0)
        span = np.ptp(local[:, :2], axis=0).max()
        low -= span * 0.18
        high += span * 0.18
        if scene == "berlin":
            # The full apartment. Cut through the walls above camera level.
            low = local.mean(0) + [-6.45, -3.3, -1.36]
            high = local.mean(0) + [6.70, 6.13, 0.56]
        if scene == "kitti":
            low[2] = local[:, 2].min() - 18
            high[2] = local[:, 2].max() + 26
        center = frame @ ((high + low) / 2)
        half = (high - low) / 2
        width = max(half[0] * 2.15, half[1] * 2.75)
        yaw, elevation = 0.0, 1.23
        if scene == "berlin":
            width, yaw, elevation = 15.3, -0.055, 1.14
        if scene == "kitti":
            width, elevation = 880.0, 1.34
        if scene == "spires":
            yaw, elevation = -0.395, 0.93
        if scene == "lamar":
            yaw, elevation = 0.64, 0.925
    inside = np.flatnonzero(
        (np.abs((positions - center) @ frame) < half).all(1)
    )
    ids = inside[
        samples(
            ((positions - center) @ frame)[inside],
            min(len(inside), 8 if scene in CUTS else 18),
        )
    ]
    style = dict(
        lo=(-half).tolist(),
        hi=half.tolist(),
        width=float(width),
        yaw=yaw,
        elevation=elevation,
        ids=ids.tolist(),
        frustum=width * (0.021 if scene in CUTS else 0.014),
    )
    return frame, center, style


def pack_depth(depth):
    """Store two log-depth codes per three bytes. Zero means no point."""
    valid = depth > 0
    logs = np.log(depth[valid].astype(float))
    if (
        len(depth) % 2
        or not len(logs)
        or not np.isfinite(depth).all()
        or depth.min() < 0
    ):
        raise ValueError("Expected an even, nonempty set of finite depths")
    step = max(np.ptp(logs) / 4094, 1e-12)
    codes = np.zeros(len(depth), dtype=np.uint16)
    codes[valid] = 1 + np.rint((logs - logs.min()) / step).astype(np.uint16)
    a, b = codes[::2], codes[1::2]
    packed = np.stack([a, b, (a >> 8) | ((b >> 8) << 4)], 1).astype(np.uint8)
    return dict(
        z=b64(packed),
        logMin=float(logs.min()),
        logStep=float(step),
        count=len(logs),
    )


def valid_depth(depth, pixels):
    """The film's 3×3 10% discontinuity test evaluated at sampled centers."""
    _, h, w = depth.shape
    v, y, x = np.unravel_index(pixels, depth.shape)
    z = depth[v, y, x]
    low, high = z.copy(), z.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx or dy:
                zv = depth[v, (y + dy).clip(0, h - 1), (x + dx).clip(0, w - 1)]
                np.minimum(low, zv, out=low)
                np.maximum(high, zv, out=high)
    return z, (z > 0) & (high - low < 0.10 * z)


def unproject(cameras, pixels, z, h, w):
    ids, y, x = np.unravel_index(pixels, (len(cameras), h, w))
    rays_uv = np.stack([x, y, np.ones_like(x)], 1).astype("f4")
    cam = cameras[ids]
    return cam[:, :, 3] + z[:, None] * np.einsum(
        "nij,nj->ni", cam[:, :, :3], rays_uv
    )


def decode(path, data, selection, layout, terminal=None):
    frame, center, style = layout
    reference, h, w, indices, sampled, scene = data
    pixels = indices[selection]
    with np.load(path) as file:
        poses = file["c2w" if "c2w" in file else "poses"]
        k, depth = file["K"], file["depth"]
        if (
            poses.shape != reference.shape
            or k.shape != (len(reference), 3, 3)
            or not np.isfinite(k).all()
            or np.any(k[:, (0, 1), (0, 1)] <= 0)
        ):
            raise ValueError(f"Invalid cameras in {path}")
        if sampled:
            if depth.shape != indices.shape:
                raise ValueError(f"Wrong number of sampled depths in {path}")
            z = depth[selection]
            valid = file["valid"][selection]
        else:
            if depth.shape != (len(reference), h, w):
                raise ValueError(f"Depth dimensions disagree in {path}")
            if terminal is not None:
                digest = hashlib.sha256()
                for array in (poses, k, depth):
                    digest.update(np.ascontiguousarray(array))
                if digest.hexdigest() != terminal:
                    raise ValueError(f"Terminal output hash mismatch in {path}")
            z, valid = valid_depth(depth, pixels)
    poses, scale = align(poses, reference)
    cameras = rays(poses, k, frame, center)
    z = z * float(scale)
    points = unproject(cameras, pixels, z, h, w)
    valid &= ((points > style["lo"]) & (points < style["hi"])).all(1)
    if scene == "kitti":
        valid &= z < 60
    return cameras, np.where(valid, z, 0), points, scale


def select(finals, width, target, rng, sparse):
    """Allocate the same color samples to both methods and every iteration.

    Use both endpoints symmetrically for coverage. Prefer distinct surface
    cells over repeated observations in highly photographed areas.
    """
    (_, za, a, _), (_, zb, b, _) = finals
    ids = np.flatnonzero((za > 0) | (zb > 0))
    if not len(ids):
        raise ValueError("No visible surfaces in the shared crop")
    p = np.where((za == 0)[:, None], b, a)
    p = np.where(((za > 0) & (zb > 0))[:, None], (a + b) / 2, p)
    cells = np.floor(p[ids] * ((850 if sparse else 490) / width)).astype(int)
    key = cells @ [1, 4096, 4096**2]
    _, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    # Probability proportional to inverse occupancy, with a soft cap for
    # isolated samples. The same seeded draw is used for the two streams.
    cost = np.maximum(counts[inv], 1 if sparse else 4)
    priority = rng.exponential(size=len(ids)) * cost
    n = min(target, len(ids)) // 2 * 2
    return np.sort(ids[np.argpartition(priority, n - 1)[:n]])


def stratified_pixels(total, rng, limit=1_200_000):
    """One pixel per disjoint integer interval in flattened V,H,W order."""
    count = min(limit, total)
    edges = np.arange(count + 1, dtype=np.int64) * total // count
    return edges[:-1] + (rng.random(count) * np.diff(edges)).astype(np.int64)


def sky_candidates(source, shape, indices):
    """Keep original sample offsets so sparse KITTI depths stay registered."""
    path = source / "sky.npy"
    if not path.exists():
        return slice(None), None
    sky = np.load(path, mmap_mode="r", allow_pickle=False)
    if sky.shape != shape or sky.dtype != np.bool_:
        raise ValueError(f"{path} must be a boolean array of shape {shape}")
    keep = np.flatnonzero(~sky.reshape(-1)[indices])
    if len(keep) < 2:
        raise ValueError(f"Too few non-sky samples left by {path}")
    digest = hashlib.sha256(np.ascontiguousarray(sky)).hexdigest()
    print(
        path,
        "excluded",
        len(indices) - len(keep),
        "of",
        len(indices),
        flush=True,
    )
    return keep, digest


def reference_data(scene, source, runs):
    if scene == "kitti":
        with np.load(runs / "kitti/trace/gt.npz") as ref:
            reference, k = ref["c2w"], ref["K"]
        rgb = np.load(runs / "kitti/trace/images.npy", mmap_mode="r")
        digest = hashlib.sha256(rgb).hexdigest()
        rgb = rgb.transpose(0, 2, 3, 1)
        route = load(runs / "kitti/route.json")
        scores = {}
        for m, replay in route["methods"].items():
            trace = load(source / m / "trace.json")
            if (
                replay["seconds"] != trace["seconds"]
                or replay["sha256"] != trace["sha256"]
                or trace["matched_camera_arrays"] != trace["passes"]
            ):
                raise ValueError(f"KITTI replay differs from the film for {m}")
            scores[m] = [
                dict(row, scale=scale)
                for row, scale in zip(
                    replay["scores"], replay["scales"], strict=True
                )
            ]
    else:
        folder = runs / "teaser-oneshot" / scene if scene in CUTS else source
        with np.load(folder / "reference.npz") as ref:
            reference, k, rgb = ref["c2w"], ref.get("K"), ref["rgb"]
        digest = hashlib.sha256()
        for photo in rgb:
            pixels = np.ascontiguousarray(photo.transpose(2, 0, 1), np.float32)
            digest.update(pixels / 255.0)
        digest = digest.hexdigest()
        scores = load(source / "scores.json")
    return reference, k, rgb, digest, scores


def export(scene, source, runs, output, maximum):
    poses, k, rgb, digest, scores = reference_data(scene, source, runs)
    views, h, w, _ = rgb.shape
    if len(poses) != views or views * h * w > 2**32:
        raise ValueError("Unsupported image count or resolution")
    traces = {m: load(source / m / "trace.json") for m in METHODS}
    sampled = (source / METHODS[0] / "indices.npy").exists()
    rng = np.random.default_rng(420)
    if sampled:
        indices = np.load(source / METHODS[0] / "indices.npy")
        np.testing.assert_array_equal(
            indices, np.load(source / METHODS[1] / "indices.npy")
        )
    else:
        indices = stratified_pixels(views * h * w, rng)
    for method, row in traces.items():
        times = row["seconds"]
        if (
            row.get("input_sha256", row.get("rgb_sha256")) != digest
            or len(times) != row["passes"]
            or len(scores[method]) != row["passes"]
            or not np.all(np.diff(times, prepend=0) > 0)
            or row.get("replay_sha256", row["sha256"]) != row["sha256"]
            or (
                sampled
                and hashlib.sha256(indices).hexdigest() != row["indices_sha256"]
            )
        ):
            raise ValueError(
                f"Inconsistent timing or input for {scene}/{method}"
            )
    iterations = sum(t["passes"] for t in traces.values())
    # Base64: 64 bytes per camera, 2 per packed depth, 28/3 per RGB + ID.
    budget = LIMIT - 16_384 - 2048 * iterations - (iterations + 1) * views * 64
    target = min(maximum, int(budget / (iterations * 2 + 28 / 3)))
    if target < 2:
        raise ValueError("Camera data alone exceeds the size limit")
    layout = orientation(scene, poses)
    frame, center, style = layout
    data = poses, h, w, indices, sampled, scene
    # Remove sky before pooling the two final surfaces. Sky must neither
    # occupy a voxel nor affect the sampling probabilities of its neighbours.
    candidates, sky_hash = sky_candidates(source, (views, h, w), indices)
    finals = [
        decode(
            source / m / f"{t['passes']:02d}.npz",
            data,
            candidates,
            layout,
            t["sha256"],
        )
        for m, t in traces.items()
    ]
    selected = select(finals, style["width"], target, rng, sampled)
    del finals
    if sky_hash is not None:
        selected = candidates[selected]
        style["skySHA256"] = sky_hash
    pixels = indices[selected]
    colors = rgb[np.unravel_index(pixels, (views, h, w))]
    if colors.dtype != np.uint8:
        colors = np.rint(colors.clip(0, 1) * 255).astype(np.uint8)
    info = dict(
        id=scene,
        views=views,
        h=h,
        w=w,
        n=len(pixels),
        pixels=b64(pixels.astype("<u4")),
        colors=b64(colors),
        reference=b64(rays(poses, k, frame, center)),
        hasReferenceIntrinsics=k is not None,
        methods={m: [] for m in METHODS},
        **style,
    )
    for m, trace in traces.items():
        for i, seconds in enumerate(trace["seconds"]):
            path = source / m / f"{i + 1:02d}.npz"
            cameras, z, _, scale = decode(path, data, selected, layout)
            score = scores[m][i]
            if not np.isclose(scale, score.get("scale", scale), rtol=1e-6):
                raise ValueError(f"Different alignment scale in {path}")
            state = dict(
                cam=b64(cameras),
                seconds=seconds,
                scores=score,
                **pack_depth(z),
            )
            info["methods"][m].append(state)
            print(scene, m, i + 1, state["count"], flush=True)
    script = (
        DECODER
        + json.dumps(info, separators=(",", ":"), allow_nan=False)
        + ");\n"
    )
    if len(script.encode()) >= 19 * 1024**2:
        raise ValueError("Scene exceeds 19 MiB")
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"cloud-{scene}.js"
    temp = path.with_suffix(".tmp")
    temp.write_text(script)
    temp.replace(path)
    if scene in PHOTO:
        photo(scene, rgb, output)
    print(path, len(script), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("web"))
    parser.add_argument("--points", type=int, default=170000)
    args = parser.parse_args()
    src = args.source
    if not src:
        if args.scene in CUTS:
            src = args.runs / "iteration" / args.scene
        elif args.scene == "kitti":
            src = args.runs / "kitti/viewer"
        else:
            src = args.runs / f"{args.scene}-viewer"
    export(args.scene, src, args.runs, args.output, args.points)
