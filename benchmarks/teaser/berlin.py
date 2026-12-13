"""Capture paired timed runs and replays for the gallery.

Use prepare --data /path/to/berlin --viewer lc-smerf-berlin-128.js to match
the public viewer's ground-truth poses with the undistorted COLMAP capture.
Use time and replay in separate processes per method on the same GPU, then
score. For other scenes, supply --scene and --output with a reference.npz
containing resized uint8 RGB (N, H, W, 3) and OpenCV c2w poses (N, 4, 4)
in meters. Only the RGB frames enter inference.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from loopmap import LoopMapper
from loopmap.inference import load_image_sequence

from ..metrics import score
from ..rooms import sparse_depth
from .iteration_metrics import read_prediction
from .trace import arrays, checksum, replay, save, timed

REV = "4fc4788a7f99037535ffaac411a3e96eca3a95c9"
ASSET = "qualitative/assets/reconstruction/lc-smerf-berlin-128.js"
METHODS = ("loopmap", "faster")
VIEWS = {"berlin": 128, "lamar": 512, "spires": 256}


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def match(model, viewer):
    from scipy.spatial import cKDTree

    # Parse the viewer's assignment as JSON without executing JavaScript.
    scene = json.loads(viewer.split(b"] = ", 1)[1].strip().rstrip(b";"))
    gt = scene["layers"][0]
    if gt["label"] != "Ground-truth cameras":
        raise ValueError("Expected the public Berlin viewer's reference layer")
    target = np.array(gt["c2w"], dtype=float).reshape(128, 4, 4)
    ids = np.array(sorted(model.images.keys()), dtype=np.int64)
    cameras = np.tile(np.eye(4), (len(ids), 1, 1))
    cameras[:, :3] = np.stack(
        [model.image(i).cam_from_world().inverse().matrix() for i in ids]
    )
    distance, idx = cKDTree(cameras[:, :3, 3]).query(target[:, :3, 3])
    if len(set(idx)) != 128 or not np.all(distance < 1e-6):
        raise ValueError("Could not uniquely match all 128 camera centers")
    rotation = np.abs(cameras[idx, :3, :3] - target[:, :3, :3]).max()
    if not rotation < 1e-6:
        raise ValueError("Reference rotations differ from the published poses")
    return ids[idx], cameras[idx], float(distance.max()), float(rotation)


def prepare(args):
    import pycolmap

    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    if (root / "input.json").exists():
        raise FileExistsError(root / "input.json")
    if args.viewer:
        viewer = args.viewer.read_bytes()
    else:
        viewer = subprocess.check_output(
            ["git", "-C", args.repo, "show", f"{REV}:{ASSET}"]
        )
    model = pycolmap.Reconstruction(args.data / "sparse/0")
    ids, c2w, center_error, rotation_error = match(model, viewer)
    frames = [model.image(i) for i in ids]
    seq = load_image_sequence([args.data / "images" / f.name for f in frames])
    if seq.images.shape != (128, 3, 288, 512):
        raise ValueError("Expected the 16:9 Berlin capture at 512 x 288")
    rgb = np.asarray(
        (seq.images.numpy().transpose(0, 2, 3, 1) * 255).round(), np.uint8
    )
    intrinsics, depths = [], []
    for frame, tr in zip(frames, seq.transforms, strict=True):
        cam = frame.camera
        if (
            cam.model_name != "PINHOLE"
            or tr.exif_orientation != 1
            or tr.source_hw != (cam.height, cam.width)
        ):
            raise ValueError(f"Unexpected calibration in {frame.name}")
        k = cam.calibration_matrix().copy()
        k[:2, 2] -= 0.5
        k = tr.source_to_inference @ k
        intrinsics.append(k)
        depths.append(sparse_depth(model, frame, k, tr.inference_hw))
    depth = np.stack(depths)
    if not np.isfinite(depth).any(axis=(1, 2)).all():
        raise ValueError("Missing reference tracks")
    np.savez(
        root / "reference.npz",
        rgb=rgb,
        c2w=c2w,
        K=np.stack(intrinsics),
        ids=ids,
        depth=depth,
    )
    meta = dict(
        scene="berlin",
        views=len(ids),
        resolution_hw=list(seq.images.shape[-2:]),
        viewer_sha256=hashlib.sha256(viewer).hexdigest(),
        input_sha256=checksum([seq.images.numpy()]),
        ids=ids.tolist(),
        images=[f.name for f in frames],
        reference_pixels=int(np.isfinite(depth).sum()),
        max_center_error=center_error,
        max_rotation_error=rotation_error,
    )
    write(root / "input.json", meta)
    print(
        meta["views"],
        meta["resolution_hw"],
        meta["input_sha256"],
        meta["reference_pixels"],
    )


def read(path):
    return json.loads(path.read_text())


def input_rgb(root, scene="berlin"):
    with np.load(root / "reference.npz") as ref:
        raw = ref["rgb"]
        if (
            raw.ndim != 4
            or raw.shape[-1] != 3
            or raw.shape[0] != VIEWS[scene]
            or raw.dtype != np.uint8
            or raw.shape[1] % 16
            or raw.shape[2] % 16
            or ref["c2w"].shape != (len(raw), 4, 4)
        ):
            raise ValueError("Unexpected RGB grid or reference shape")
        rgb = np.ascontiguousarray(raw.transpose(0, 3, 1, 2), np.float32)
    rgb /= 255.0
    digest = checksum([rgb])
    if (
        scene == "berlin"
        and digest != read(root / "input.json")["input_sha256"]
    ):
        raise ValueError("Changed RGB frames")
    return torch.from_numpy(rgb), digest


def check_trace(trace):
    n = trace["passes"]
    seconds = np.asarray(trace["seconds"])
    if (
        not 1 <= n <= 32
        or seconds.shape != (n,)
        or not np.isfinite(seconds).all()
        or not np.all(np.diff(seconds, prepend=0.0) > 0)
        or trace["first_s"] != seconds[-1]
        or len(trace["signals"]) != n - 1
        or not np.isfinite(trace["signals"]).all()
    ):
        raise ValueError("Invalid iteration trace")


def replay_once(args):
    """Allow separate replay workers after both methods have been timed."""
    import fcntl

    folder = args.output / args.method
    with (folder / "replay.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Concurrent replay in progress", args.method, flush=True)
            return
        if not (folder / "trace.json").exists():
            return run(args)
        trace = read(folder / "trace.json")
        source = read(folder / "timed.json")
        check_trace(trace)
        if (
            trace["scene"] != args.scene
            or trace["method"] != args.method
            or not source.items() <= trace.items()
            or trace["sha256"] != trace["replay_sha256"]
            or not trace["signals_match"]
            or any(
                not (folder / f"{k:02d}.npz").is_file()
                for k in range(1, trace["passes"] + 1)
            )
        ):
            raise ValueError(f"Invalid prior replay in {folder}")
        print("Already replayed", args.method, trace["sha256"], flush=True)


@torch.inference_mode()
def run(args):
    from faster_loopmap.stack import reconstruct_oneshot

    root, method = args.output, args.method
    folder = root / method
    folder.mkdir(exist_ok=True)
    timed_file = folder / "timed.json"
    doing_replay = args.action == "replay"
    dest = folder / "trace.json" if doing_replay else timed_file
    if dest.exists():
        raise FileExistsError(dest)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    images, input_hash = input_rgb(root, args.scene)
    mapper = LoopMapper.from_checkpoint(args.checkpoint)
    fast = method == "faster"

    def infer():
        if fast:
            return reconstruct_oneshot(mapper, images, max_steps=32)
        return mapper.loop(images, max_steps=32)

    meta = dict(
        scene=args.scene,
        method=method,
        cap=32,
        views=len(images),
        resolution_hw=list(images.shape[2:]),
        input_sha256=input_hash,
        gpu=torch.cuda.get_device_name(),
        gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
    )
    if doing_replay:
        trace = read(timed_file)
        check_trace(trace)
        replay_gpu = meta.pop("gpu_uuid")
        if not meta.items() <= trace.items():
            raise ValueError(
                "Different input, settings or device during replay"
            )
        result = replay(mapper.model, infer, trace["passes"], folder)
    else:
        result, seconds, events = timed(mapper.model, infer, fast)
        trace = dict(
            **meta,
            seconds=seconds,
            first_s=seconds[-1],
            events=events,
            timing="CPU RGB to synchronized reconstruction after model load",
            markers="CUDA before next iteration, wall time at finish",
            previews="Independent replay, timed final output",
        )

    final = arrays(result.primary)
    record = dict(
        sha256=checksum(final),
        passes=result.executed_steps,
        signals=result.signals,
        stopped=result.stopped,
        averaged_cameras=getattr(result, "averaged_cameras", 1),
        exit_reason=getattr(
            result, "exit_reason", "latent" if result.stopped else "cap"
        ),
    )
    if doing_replay:
        if not record.items() <= trace.items():
            raise ValueError(
                "Replay changed the final prediction or stopping history"
            )
        trace.update(
            replay_sha256=record["sha256"],
            signals_match=True,
            replay_gpu_uuid=replay_gpu,
        )
    else:
        trace.update(record)
        check_trace(trace)
        save(folder, result.executed_steps, final)
    write(dest, trace)
    print(
        args.action,
        method,
        trace["passes"],
        trace["first_s"],
        trace["sha256"],
        flush=True,
    )


def evaluate(root, name="berlin"):
    import fcntl

    from .drive_report import align, auc5, relative

    images, input_hash = input_rgb(root, name)
    n, _, h, w = images.shape
    del images
    with np.load(root / "reference.npz") as ref:
        truth = np.asarray(ref["c2w"], dtype=float)
        scene = {"c2w": truth}
        if name == "berlin":
            scene.update(K=ref["K"], depth=ref["depth"])
    ref_pairs = relative(truth)
    results = {}
    devices = set()
    for method in METHODS:
        folder = root / method
        # Wait for a concurrent replay to publish its validated trace.
        with (folder / "replay.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            trace = read(folder / "trace.json")
        check_trace(trace)
        devices.add(trace["gpu_uuid"])
        if (
            trace["scene"] != name
            or trace["input_sha256"] != input_hash
            or trace["method"] != method
            or not trace["signals_match"]
        ):
            raise ValueError("Mismatched replay")
        rows = []
        for step in range(1, trace["passes"] + 1):
            path = folder / f"{step:02d}.npz"
            if name == "berlin":
                values = read_prediction(path, scene)
                row = score(scene, *values)
            else:
                with np.load(path) as data:
                    values = tuple(data[k] for k in ("poses", "K", "depth"))
                shapes = [(n, 4, 4), (n, 3, 3), (n, h, w)]
                if [v.shape for v in values] != shapes:
                    raise ValueError(
                        f"Incorrect prediction dimensions at {path}"
                    )
                _, scale, ate = align(
                    values[0][:, :3, 3].astype(float), truth[:, :3, 3]
                )
                row = dict(ate_m=ate, scale=scale)
            row["viewer_auc5_pct"] = auc5(
                relative(values[0].astype(float)), ref_pairs
            )
            rows.append(row)
        if {trace["sha256"], trace["replay_sha256"]} != {checksum(values)}:
            raise ValueError("Timed output, replay and final sample differ")
        results[method] = rows
        print(method, rows[-1])
    if len(devices) != 1:
        raise ValueError("Expected two methods on the same GPU")
    write(root / "scores.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["prepare", "time", "replay", "score"]
    )
    parser.add_argument(
        "--output", type=Path, default=Path("runs/berlin-viewer")
    )
    parser.add_argument("--scene", choices=tuple(VIEWS), default="berlin")
    parser.add_argument("--repo", type=Path, default=Path("../loopmap"))
    parser.add_argument("--viewer", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        if args.scene != "berlin" or args.data is None:
            parser.error("Only Berlin uses prepare and requires --data")
        prepare(args)
    elif args.action == "score":
        evaluate(args.output, args.scene)
    else:
        if args.method is None or not args.checkpoint:
            parser.error("Provide --method and --checkpoint")
        if args.action == "replay":
            replay_once(args)
        else:
            run(args)
