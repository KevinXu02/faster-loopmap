"""Evaluate LoopMap on MapAnything's released dense N-view benchmark."""

import argparse
import ast
import hashlib
import importlib.util
import json
import time
from collections import Counter
from pathlib import Path

import hydra
import mapanything
import numpy as np
import torch
from loopmap import LoopMapper
from mapanything.datasets import ETH3DWAI, ScanNetPPWAI, TartanAirV2WBWAI
from mapanything.utils.geometry import (
    depthmap_to_camera_frame,
    get_rays_in_camera_frame,
    rotation_matrix_to_quaternion,
)
from natsort import natsorted
from omegaconf import OmegaConf

from faster_loopmap import LoopMapper as Faster
from faster_loopmap.inference import _supported

REPO = Path(mapanything.__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("manifest.json")
DATASETS = {
    "eth3d": ("eth3d_wai", ETH3DWAI, 13),
    "scannetppv2": ("scannetpp_wai", ScanNetPPWAI, 30),
    "tav2_wb": ("tav2_wb_wai", TartanAirV2WBWAI, 5),
}


def split_lists():
    """Reproduce aggregate_scene_names.py ordering on the full release."""
    archives = [
        Path(entry["path"])
        for entry in json.loads(MANIFEST.read_text())["files"]
        if entry["path"].endswith(".zip")
    ]
    result = {}
    for key, (_, _, count) in DATASETS.items():
        scenes = natsorted(p.stem for p in archives if p.parent == Path(key))
        if len(scenes) != count or len(set(scenes)) != count:
            raise ValueError(f"Invalid benchmark manifest for {key}")
        result[key] = scenes
    return result


def configure(root, output, views, workers):
    """Use upstream crop, covisibility and sampling settings for VGGT-Ω."""
    with hydra.initialize_config_dir(
        version_base=None, config_dir=str(REPO / "configs")
    ):
        cfg = hydra.compose(
            config_name="dense_n_view_benchmark",
            overrides=[
                "dataset=benchmark_512_eth3d_snpp_tav2",
                "model=vggt_omega",
            ],
        )
    cfg.output_dir = str(output / "raw")
    cfg.root_data_dir = str(root)
    cfg.mapanything_dataset_metadata_dir = str(output / "metadata")
    cfg.batch_size = 1
    cfg.amp = False  # LoopMap controls autocast inside the model.
    cfg.dataset.num_views = views
    cfg.dataset.num_workers = workers
    return cfg


def make_loader(cfg, key, scenes, selected, repeats, seed_offset=0):
    """Filter the full epoch. Removing scenes would shift the RNG seeds."""
    section, dataset_cls, count = DATASETS[key]
    split_dir = Path(cfg.mapanything_dataset_metadata_dir) / "test"
    split_dir.mkdir(parents=True, exist_ok=True)
    np.save(
        split_dir / f"{key}_scene_list_test.npy",
        np.array(scenes, dtype=str),
        allow_pickle=False,
    )
    opts = OmegaConf.to_container(cfg.dataset[section].test, resolve=True)
    # Upstream dataset_str is a Python expression. Use its typed fields
    # directly so command-line paths never pass through eval.
    del opts["dataset_str"]
    opts["resolution"] = ast.literal_eval(opts.pop("dataset_resolution"))
    # Never silently swap a missing or corrupt scene for another.
    base = dataset_cls(**opts, max_num_retries=0)
    dataset = (10 * count) @ base
    dataset.set_epoch(0)
    indices = [
        i
        for i, idx in enumerate(dataset._idxs_mapping)
        if scenes[idx] in selected
        and seed_offset <= dataset._idxs_seed_offset[i] < seed_offset + repeats
    ]
    if len(indices) != len(selected) * repeats:
        raise ValueError(f"Incomplete {key} sampling plan")
    if cfg.dataset.num_workers:
        # WAI returns many tensors per view. Avoid one open FD per tensor.
        torch.multiprocessing.set_sharing_strategy("file_system")
    return torch.utils.data.DataLoader(
        dataset,
        sampler=indices,
        batch_size=1,
        num_workers=cfg.dataset.num_workers,
        pin_memory=torch.cuda.is_available(),
        prefetch_factor=1 if cfg.dataset.num_workers else None,
    )


def predictions(c2w, intrinsics, depth, points):
    """Convert OpenCV camera-to-world, z depth and world XYZ to WAI format."""
    camera, _ = depthmap_to_camera_frame(depth, intrinsics)
    _, rays = get_rays_in_camera_frame(
        intrinsics, *depth.shape[-2:], normalize_to_unit_sphere=True
    )
    fields = {
        "pts3d": points,
        "pts3d_cam": camera,
        "ray_directions": rays,
        "cam_quats": rotation_matrix_to_quaternion(c2w[:, :3, :3]),
        "cam_trans": c2w[:, :3, 3],
    }
    return [
        {key: value[i : i + 1] for key, value in fields.items()}
        for i in range(len(c2w))
    ]


class Adapter(torch.nn.Module):
    """Feed only RGB to the mapper. The upstream benchmark scores every output."""

    def __init__(self, mapper):
        super().__init__()
        self.mapper = mapper
        self.rows = []

    def forward(self, views):
        if any(
            v["data_norm_type"][0] != "identity" or len(v["img"]) != 1 for v in views
        ):
            raise ValueError("Expected one sequence of unnormalized RGB")
        images = torch.cat([v["img"] for v in views])
        names = [v["instance"][0] for v in views]
        rgb_hash = hashlib.sha256(images.cpu().contiguous().numpy()).hexdigest()
        self.mapper.model._accelerated_session.reset()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        loop = self.mapper.loop(images, max_steps=32)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
        self.rows.append(
            {
                "scene": views[0]["label"][0],
                "rgb_sha256": rgb_hash,
                "images": names,
                "iterations": loop.executed_steps,
                "seconds": seconds,
                "evaluator_peak_gib": peak / 2**30,
                "peak_gib": (
                    peak
                    - before
                    + self.mapper.resident_bytes
                    + images.numel() * images.element_size()
                )
                / 2**30,
            }
        )
        r = loop.primary
        return predictions(r.camera_to_world, r.intrinsics, r.depth, r.points)


def prepare(loader, directory, dataset):
    """Export the 100-view draw used to construct all first-call subsets."""
    for views in loader:
        scene = views[0]["label"][0]
        ids = [v["instance"][0] for v in views]
        if len(set(ids)) != 100 or views[0]["data_norm_type"][0] != "identity":
            raise ValueError("Need a 100-view draw with distinct views and [0,1] RGB")
        rgb = torch.cat([v["img"] for v in views]).numpy()
        packed = (rgb * 255).round().astype(np.uint8)
        filename = directory / f"{dataset}-{scene}.npz"
        with filename.open("xb") as f:
            np.savez(
                f,
                ids=ids,
                images=packed
                if np.array_equal(packed.astype(np.float32) / 255, rgb)
                else rgb,
                c2w=torch.cat([v["camera_pose"] for v in views]).numpy(),
                K=torch.cat([v["camera_intrinsics"] for v in views]).numpy(),
                depth=torch.cat([v["depthmap"][..., 0] for v in views]).numpy(),
            )
        print(filename)


def measure(cfg, dataset, loader, mapper):
    source = REPO / "benchmarking/dense_n_view/benchmark.py"
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != "2cbd21102de80a2af948879fc8a5fc051732db4eac21c4635d45cdf2b81a085e"
    ):
        raise ValueError("Use the MapAnything commit in evaluation/README.md")
    spec = importlib.util.spec_from_file_location("mapanything_dense", source)
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    adapter = Adapter(mapper)
    cfg.dataset.test_dataset = f"{dataset}()"
    benchmark.init_model = lambda *a, **kw: adapter
    benchmark.build_dataset = lambda *a, **kw: loader
    benchmark.benchmark(cfg)
    scores = json.loads(
        (Path(cfg.output_dir) / f"{dataset}_per_scene_results.json").read_text()
    )
    counts = Counter()
    if len(adapter.rows) != len(loader):
        raise ValueError("Upstream scorer skipped inputs")
    for row in adapter.rows:
        scene = row["scene"]
        i = counts[scene]
        counts[scene] += 1
        s = scores[scene]
        row.update(
            offset=i,
            auc5=s["pose_auc_5"][i],
            depth_pct=100 * s["z_depth_abs_rel"][i],
            points_pct=100 * s["pointmaps_abs_rel"][i],
        )
    return adapter.rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "score"))
    p.add_argument("--data-root", required=True, type=Path)
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--scene", help="One scene, default all scenes of this dataset")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument(
        "--views",
        type=int,
        choices=(8, 16, 24, 32, 50, 64, 100),
        default=16,
        help="Score mode only",
    )
    p.add_argument(
        "--draws", type=int, choices=range(1, 11), default=10, help="Score mode only"
    )
    args = p.parse_args()
    if args.action == "score" and args.checkpoint is None:
        p.error("score requires --checkpoint")
    ds = args.dataset
    scenes = split_lists()[ds]
    if args.scene and args.scene not in scenes:
        p.error(f"Unknown scene, expected one of {scenes}")
    if args.action == "prepare" and ds == "eth3d":
        p.error("ETH3D is only used for score")
    selected = [args.scene] if args.scene else scenes
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    def loader(folder, n, repeats):
        cfg = configure(args.data_root.resolve(), folder, n, 0)
        return cfg, make_loader(cfg, ds, scenes, selected, repeats)

    if args.action == "prepare":
        prepare(loader(output, 100, 1)[1], output, ds)
        return

    torch.cuda.init()
    before = torch.cuda.memory_allocated()
    original = LoopMapper.from_checkpoint(args.checkpoint)
    resident_bytes = torch.cuda.memory_allocated() - before
    if not _supported(original.model, original.device):
        raise RuntimeError("Accelerated path unavailable")
    results = {}
    for name, mapper in [("loopmap", original), ("faster", Faster(original.model))]:
        mapper.resident_bytes = resident_bytes
        cfg, batches = loader(output / name, args.views, args.draws)
        results[name] = measure(cfg, ds, batches, mapper)
    pairs = []
    for a, b in zip(results["loopmap"], results["faster"], strict=True):
        keys = ("scene", "offset", "images", "rgb_sha256")
        if any(a[k] != b[k] for k in keys):
            raise ValueError("Different inputs")
        pair = {k: a.pop(k) for k in keys}
        for k in keys:
            b.pop(k)
        pair.update(dataset=ds, views=args.views, loopmap=a, faster=b)
        pairs.append(pair)
    (output / "pairs.json").write_text(json.dumps(pairs, indent=2, allow_nan=False))
    for m in results:
        print(
            m,
            {
                k: float(np.mean([r[m][k] for r in pairs]))
                for k in ("auc5", "depth_pct", "points_pct")
            },
        )


if __name__ == "__main__":
    main()
