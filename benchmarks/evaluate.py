"""Evaluate LoopMap on MapAnything's released dense N-view benchmark."""

import argparse
import ast
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import hydra
import mapanything
import numpy as np
import torch
from loopmap import LoopMapper
from mapanything.datasets import ETH3DWAI, ScanNetPPWAI, TartanAirV2WBWAI
from mapanything.utils.geometry import (
    depthmap_to_camera_frame,
    depthmap_to_world_frame,
    get_rays_in_camera_frame,
    rotation_matrix_to_quaternion,
)
from natsort import natsorted
from omegaconf import OmegaConf

from faster_loopmap import METHODS, reconstruct

REPO = Path(mapanything.__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("mapanything_files.json")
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


class LoopMapAdapter(torch.nn.Module):
    """One reconstruction per set. Only RGB is passed to LoopMap."""

    hash_rgb = False

    def __init__(self, mapper, method, steps, log):
        super().__init__()
        self.mapper = mapper
        self.method = method
        self.steps = steps
        self.log = log

    def forward(self, views):
        if any(
            v["img"].shape[0] != 1 or v["data_norm_type"][0] != "identity"
            for v in views
        ):
            raise ValueError("Expected one RGB [0,1] sequence")
        images = torch.cat([v["img"] for v in views])
        names = [v["instance"][0] for v in views]
        record = {
            "dataset": views[0]["dataset"][0],
            "scene": views[0]["label"][0],
            "images": names,
            "unique_views": len(set(names)),
            "size_hw": list(images.shape[-2:]),
        }
        if self.hash_rgb:
            record["rgb_sha256"] = hashlib.sha256(
                images.detach().cpu().contiguous().numpy()
            ).hexdigest()
        if self.mapper is None:
            # Explicit --check-reference only. Reproject raw reference
            # quantities to check the adapter against the upstream evaluator.
            poses = torch.cat([v["camera_pose"] for v in views])
            intrinsics = torch.cat([v["camera_intrinsics"] for v in views])
            depth = torch.cat([v["depthmap"][..., 0] for v in views])
            depth = depth.to(images.device)
            points, _ = depthmap_to_world_frame(depth, intrinsics, poses)
            output = predictions(poses, intrinsics, depth, points)
        else:
            if images.is_cuda:
                torch.cuda.synchronize()
            start = time.perf_counter()
            loop = reconstruct(
                self.mapper, images, method=self.method, max_steps=self.steps
            )
            if images.is_cuda:
                torch.cuda.synchronize()
            record["loop_seconds"] = time.perf_counter() - start
            record["passes"] = loop.executed_steps
            record["stopped"] = loop.stopped
            record["signals"] = loop.signals
            if hasattr(loop, "exit_reason"):
                record["exit_reason"] = loop.exit_reason
                record["averaged_cameras"] = loop.averaged_cameras
            result = loop.primary
            output = predictions(
                result.camera_to_world,
                result.intrinsics,
                result.depth,
                result.points,
            )
        print(json.dumps(record), file=self.log, flush=True)
        return output


def run(args):
    args.output = args.output.resolve()
    args.data_root = args.data_root.resolve()
    splits = split_lists()
    available = {f"{k}/{s}" for k in splits for s in splits[k]}
    if args.scenes and (missing := set(args.scenes) - available):
        raise ValueError(f"Unknown benchmark scenes {sorted(missing)}")
    chosen = {}
    for key in args.datasets or DATASETS:
        selected = [
            s
            for s in splits[key]
            if not args.scenes or f"{key}/{s}" in args.scenes
        ]
        for scene in selected:
            path = args.data_root / key / scene
            if not (path / "scene_meta.json").is_file() or not any(
                (path / "covisibility/v0").glob("*.npy")
            ):
                raise FileNotFoundError(f"Incomplete WAI scene {path}")
        if selected:
            chosen[key] = selected
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = configure(args.data_root, args.output, args.views, args.workers)
    loaders = {
        key: make_loader(
            cfg, key, splits[key], scenes, args.sets_per_scene, args.seed_offset
        )
        for key, scenes in chosen.items()
    }
    cfg.dataset.test_dataset = "+".join(f"{key}()" for key in loaders)
    source = REPO / "benchmarking/dense_n_view/benchmark.py"
    spec = importlib.util.spec_from_file_location("mapanything_dense", source)
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    meta = {
        "mode": "reference_check" if args.check_reference else "loopmap",
        "dataset_revision": json.loads(MANIFEST.read_text())["revision"],
        "benchmark_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "views": args.views,
        "scenes": chosen,
        "sets_per_scene": args.sets_per_scene,
        "seed_offset": args.seed_offset,
        "code_sha256": hashlib.sha256(
            b"".join(
                p.read_bytes()
                for p in sorted(
                    (
                        Path(__file__).resolve().parents[1] / "faster_loopmap"
                    ).glob("*.py")
                )
                if p.name != "cli.py"
            )
            + Path(__file__).read_bytes()
        ).hexdigest(),
        "torch": torch.__version__,
    }
    mapper = None
    if not args.check_reference:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        mapper = LoopMapper.from_checkpoint(args.checkpoint, device=device)
        with args.checkpoint.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        meta.update(
            checkpoint_sha256=digest,
            method=args.method,
            max_steps=args.steps,
            adaptive=True,
            device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    # Inject only the input loaders and model into a private module instance.
    # All scoring, valid masks and aggregation run in unmodified upstream code.
    with (args.output / "sets.jsonl").open("x") as log:
        adapter = LoopMapAdapter(mapper, args.method, args.steps, log)
        benchmark.init_model = lambda *a, **kw: adapter
        benchmark.build_dataset = lambda name, *a: loaders[
            name.removesuffix("()")
        ]
        benchmark.benchmark(cfg)
    raw = args.output / "raw/per_dataset_results.json"
    results = json.loads(raw.read_text())
    for metrics in results.values():
        # LoopMap has unknown global scale. Preserve raw upstream files for
        # audit but do not present the metric-scale column as a model score.
        metrics.pop("metric_scale_abs_rel")
    name = "reference_check.json" if args.check_reference else "results.json"
    (args.output / name).write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument(
        "--check-reference",
        action="store_true",
        help="Run a reference roundtrip without a model. No model scores.",
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views", type=int, default=2)
    parser.add_argument("--sets-per-scene", type=int, default=10)
    parser.add_argument("--seed-offset", type=int, default=0)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--datasets", nargs="+", choices=list(DATASETS))
    subset.add_argument("--scenes", nargs="+", help="e.g. eth3d/pipes")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--method", choices=METHODS, default="dense")
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    if args.views < 2 or args.steps < 1 or args.workers < 0:
        parser.error("Use >=2 views, >=1 steps, >=0 workers")
    if not 1 <= args.sets_per_scene <= 10:
        parser.error("Use 1 to 10 sets per scene")
    if not 0 <= args.seed_offset <= 10 - args.sets_per_scene:
        parser.error("Requested seed range must fit in a 10-sample epoch")
    if args.check_reference:
        print("REFERENCE CHECK ONLY. No model is being evaluated.", flush=True)
    run(args)


if __name__ == "__main__":
    main()
