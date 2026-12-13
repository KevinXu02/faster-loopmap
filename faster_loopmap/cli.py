"""Reconstruct RGB images or video with a single LoopMap checkpoint."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch
from loopmap import LoopMapper, load_images
from loopmap.cli._arguments import image_paths, patch_multiple, positive_int
from loopmap.cli.infer import video_frames

from . import HEAD, HYBRID, reconstruct
from .ensemble import OUTPUTS, reconstruct_ensemble
from .stack import reconstruct_oneshot, reconstruct_stack

ALIASES = {"head": HEAD, "hybrid": HYBRID}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--method",
        choices=("dense", "camera", "stack", "oneshot", *ALIASES, HEAD, HYBRID),
        default="oneshot",
        help="Default: oneshot with by-head sampling",
    )
    p.add_argument("--long-side", type=patch_multiple, default=512)
    p.add_argument("--video-every", type=positive_int, default=10)
    p.add_argument(
        "--max-steps",
        type=positive_int,
        help="Adaptive upper limit including the dense finish (default 32)",
    )
    p.add_argument(
        "--steps",
        type=positive_int,
        help="Fixed camera ensemble passes (default 8)",
    )
    p.add_argument(
        "--window",
        choices=OUTPUTS,
        help="Use last camera or average all, last 3 or stable cameras",
    )
    p.add_argument(
        "--fused", action="store_true", help="Fuse dense camera mode"
    )
    p.add_argument(
        "--early-exit",
        action="store_true",
        help="Check camera stability in iterations 5–31 of adaptive mode",
    )
    p.add_argument(
        "--no-fuse",
        action="store_true",
        help="Use the same stack without custom Triton kernels",
    )
    args = p.parse_args(argv)
    if not args.checkpoint.is_file():
        p.error(f"Missing checkpoint {args.checkpoint}")
    if args.output.suffix != ".npz" or args.output.exists():
        p.error("Use a new .npz destination")
    method = ALIASES.get(args.method, args.method)
    camera = method == "camera"
    stack = method in ("stack", "oneshot")
    if args.no_fuse and not stack:
        p.error("--no-fuse applies to stack or oneshot only")
    if stack and args.max_steps and args.max_steps < 3:
        p.error("Stack requires at least three iterations")
    if camera and (
        (args.max_steps and args.steps)
        or (args.max_steps or args.steps or 8) < 3
    ):
        p.error("Choose --steps or --max-steps with camera, minimum 3")
    if args.early_exit and (
        not camera or not args.max_steps or args.max_steps <= 5
    ):
        p.error("Use --method camera --max-steps 6 or more for --early-exit")
    window = args.window or ("stable" if args.early_exit else "all")
    if not camera and (args.window or args.steps or args.fused):
        p.error("--steps, --window and --fused apply only to camera")
    if method == HYBRID and args.max_steps == 1:
        p.error("Hybrid requires at least two passes")
    with tempfile.TemporaryDirectory() as tmp:
        paths = (
            image_paths(args.images)
            if args.images.is_dir()
            else video_frames(args.images, args.video_every, Path(tmp))
        )
        images = load_images(paths, long_side=args.long_side)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    mapper = LoopMapper.from_checkpoint(args.checkpoint)
    if stack:
        infer = (
            reconstruct_oneshot if method == "oneshot" else reconstruct_stack
        )
        result = infer(
            mapper,
            images,
            max_steps=args.max_steps or 32,
            fused=not args.no_fuse,
        )
    elif camera:
        result = reconstruct_ensemble(
            mapper,
            images,
            steps=args.max_steps or args.steps or 8,
            adaptive=args.max_steps is not None,
            fused=args.fused,
            window=window,
            early_exit=args.early_exit,
        )
    else:
        result = reconstruct(
            mapper, images, method=method, max_steps=args.max_steps
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(
            stream,
            **result.primary.to_numpy(),
            images=images.numpy(),
            frames=np.array([p.name for p in paths]),
            method=method,
            adaptive=not camera or args.max_steps is not None,
            fused=camera
            and args.fused
            or method in (HEAD, HYBRID)
            or (stack and not args.no_fuse),
            window=window if camera else ("stable" if stack else ""),
            early_exit=args.early_exit or stack,
            exit_reason=getattr(result, "exit_reason", ""),
            averaged_cameras=getattr(result, "averaged_cameras", 1),
            max_steps=args.max_steps or args.steps or (8 if camera else 32),
            stopped=result.stopped,
            signals=np.array(result.signals),
            camera_changes=np.array(
                getattr(result, "camera_changes", None) or []
            ).reshape(-1, 3),
        )
    print(
        f"{len(paths)} views, {result.executed_steps} iterations, {args.output}"
    )


if __name__ == "__main__":
    main()
