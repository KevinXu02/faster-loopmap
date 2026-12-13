"""Save small, camera-only trajectories for offline policy comparisons.

Always execute 32 dense passes, even if the latent rule fires earlier.
These traces have no depth decoder. Never use their wall times as latency.
"""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from loopmap import LoopMapper
from loopmap.inference import load_image_sequence
from loopmap.models.adaptive_stopping import latent_stopping_signal


@torch.inference_mode()
def trace(mapper, images):
    model = mapper.model
    batch = images.to(mapper.device).unsqueeze(0)
    replay = model.initialize_latent_state(batch)
    poses = []
    signals = []
    state = None
    for _ in range(32):
        outputs, start, next_state = model.refine_latent_once(
            batch, replay, state
        )
        poses.append(model.camera_head(outputs, patch_token_start=start))
        if state is not None:
            signals.append(latent_stopping_signal(state, next_state, start))
        del outputs
        state = next_state
    return dict(
        encoded=torch.cat(poses).cpu().numpy(),
        signals=torch.cat(signals).cpu().numpy(),
    )


def run(args):
    import pycolmap

    source = json.loads(args.manifest.read_text())
    model = pycolmap.Reconstruction(args.capture / "sparse/0")
    frames = sorted(
        (f for f in model.images.values() if f.num_points3D),
        key=lambda f: f.name,
    )
    names = "\n".join(f.name for f in frames)
    if hashlib.sha256(names.encode()).hexdigest() != source["images_sha256"]:
        raise ValueError("Different SMERF capture or COLMAP image names")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    mapper = LoopMapper.from_checkpoint(args.checkpoint)

    @lru_cache(maxsize=2048)
    def load(i):
        f = frames[i]
        inputs = load_image_sequence(
            [args.capture / "images" / f.name], long_side=512
        )
        tr = inputs.transforms[0]
        if tr.exif_orientation != 1 or f.camera.model_name != "PINHOLE":
            raise ValueError(f"Unexpected calibration for {f.name}")
        intr = f.camera.calibration_matrix().copy()
        intr[:2, 2] -= 0.5
        cam = np.eye(4)
        cam[:3] = f.cam_from_world().inverse().matrix()
        return inputs.images[0], cam, tr.source_to_inference @ intr

    # Some profile winners coincide. Evaluate each ordered sequence once.
    groups = {}
    for index, sample in enumerate(source["sets"]):
        groups.setdefault(tuple(sample["indices"]), []).append(index)
    load_per_shard = [0] * args.shards
    for indices, members in sorted(
        groups.items(), key=lambda pair: -len(pair[0])
    ):
        shard = int(np.argmin(load_per_shard))
        load_per_shard[shard] += len(indices) * (len(indices) + 32)
        if shard != args.index:
            continue
        data = [load(i) for i in indices]
        rgb, cameras, intrinsics = zip(*data, strict=True)
        images = torch.stack(rgb)
        result = trace(mapper, images)
        for index in members:
            sample = source["sets"][index]
            path = args.output / f"{index:03}.npz"
            if path.exists():
                raise FileExistsError(path)
            np.savez(
                path,
                **result,
                **sample,
                c2w=cameras,
                K=intrinsics,
                hw=images.shape[-2:],
                capture_sha256=source["images_sha256"],
            )
            print(index, sample["profile"], sample["views"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "manifest", "checkpoint", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()
    if not 0 <= args.index < args.shards:
        p.error("Invalid shard index")
    run(args)
