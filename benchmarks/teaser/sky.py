"""Build shared display masks using LoopMap's demo sky filter."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from loopmap.utils.sky import (
    non_sky_mask_from_response,
    resolve_sky_model,
    run_skyseg,
)


def prepare(scene, runs, model_path, workers):
    import cv2
    import onnxruntime as ort

    cv2.setNumThreads(1)
    # One ORT thread per image keeps inference within the allocated CPU count.
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    model = resolve_sky_model(model_path)
    with model.open("rb") as f:
        print("Model", hashlib.file_digest(f, "sha256").hexdigest(), flush=True)
    session = ort.InferenceSession(
        str(model), opts, providers=["CPUExecutionProvider"]
    )
    if scene == "kitti":
        target = runs / "kitti/viewer"
        frames = np.load(runs / "kitti/trace/images.npy", mmap_mode="r")
        frames = frames.transpose(0, 2, 3, 1)
    else:
        target = runs / f"{scene}-viewer"
        with np.load(target / "reference.npz") as reference:
            frames = reference["rgb"]

    def mask(frame):
        if frame.dtype != np.uint8:
            frame = np.rint(np.clip(frame, 0, 1) * 255).astype(np.uint8)
        bgr = np.ascontiguousarray(frame[..., ::-1])
        response = run_skyseg(session, bgr)
        return ~non_sky_mask_from_response(response, frame.shape[:2])

    masks = np.empty(frames.shape[:3], dtype=bool)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, sky in enumerate(pool.map(mask, frames)):
            masks[i] = sky
            if (i + 1) % 64 == 0:
                print(scene, i + 1, len(masks), flush=True)
    output = target / "sky.npy"
    temporary = output.with_suffix(".tmp.npy")
    np.save(temporary, masks)
    temporary.replace(output)
    print(output, masks.shape, "sky fraction", masks.mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene", choices=("lamar", "kitti", "spires"), required=True
    )
    parser.add_argument("--runs", default=Path("runs"), type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    prepare(args.scene, args.runs, args.model, args.workers)
