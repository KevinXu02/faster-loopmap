"""Reconstruct photos or a video with Faster LoopMap.

Use --steps for a fixed iteration count. By default, the model stops
adaptively and returns cameras, depth and world points in one NPZ file.
"""

from loopmap.cli import infer

from .inference import LoopMapper


def main():
    # Reuse upstream argument validation, video loading and atomic exports.
    # Only the CLI process sees these bindings, including on parser errors.
    mapper, description = infer.LoopMapper, infer.__doc__
    try:
        infer.LoopMapper, infer.__doc__ = LoopMapper, __doc__
        infer.main()
    finally:
        infer.LoopMapper, infer.__doc__ = mapper, description


if __name__ == "__main__":
    main()
