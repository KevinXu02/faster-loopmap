# Faster LoopMap

A single-GPU inference package for [LoopMap](https://github.com/facebookresearch/loopmap). It uses the original weights and returns LoopMap’s cameras, depth maps and 3D points.

[Method and results](https://kevinxu02.github.io/blog/faster-loopmap/) · [Interactive reconstructions](https://kevinxu02.github.io/blog/faster-loopmap/#gallery) · [Original paper](https://arxiv.org/abs/2612.10865)

<p align="center">
  <a href="https://kevinxu02.github.io/blog/faster-loopmap/#scaling"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/speedup_dark.svg">
    <img src="assets/speedup.svg" width="49%" alt="H200 first-call speedup was 2.03× at 16 views and 2.46× at 100 views.">
  </picture></a>
  <a href="https://kevinxu02.github.io/blog/faster-loopmap/#quality"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/quality_dark.svg">
    <img src="assets/quality.svg" width="49%" alt="MapAnything camera AUC@5 changes from 95.27 to 95.32, depth error from 2.76% to 2.64%, and 3D point error from 4.48% to 4.12%.">
  </picture></a>
</p>

## Evaluation

Across 245 paired inputs with 16–100 views, Faster LoopMap achieved a **2.38× overall speedup** on H200. The median per-input speedup was **1.87×**. With both models fixed at 16 iterations, we still measured **1.84×** on RTX PRO 6000.

Values show **LoopMap → Faster LoopMap**. We timed the first reconstruction with weights loaded and Triton kernels cached. Peak memory is the maximum GPU memory allocated by PyTorch in each test.

| Test | Pairs | Mean time ↓ | Speedup ↑ | Peak GiB ↓ |
|---|---:|---:|---:|---:|
| H200 · original benchmark | 245 | 17.82 → 7.49 s | **2.38×** | Unrecorded |
| H200 · public API check | 6 | 34.03 → 15.79 s | **2.16×** | 12.72 → 11.35 |
| RTX PRO 6000 · 64 views, fixed 16 iterations | 35 | 15.89 → 8.62 s | **1.84×** | 9.67 → 8.79 |
| RTX PRO 6000 · 64 views, adaptive | 35 | 25.01 → 10.16 s | **2.46×** | 9.67 → 8.79 |

Across 2,400 MapAnything pairs, mean camera AUC@5 went from **95.27 to 95.32**. Mean depth error fell from 2.76% to 2.64% and 3D point error from 4.48% to 4.12%. Individual inputs can be slower or less accurate.

Run this from the repository root to recompute the tables from the [paired measurements](evaluation/results). It only needs the Python standard library.

```bash
python evaluation/audit.py
```

[Full evaluation README](evaluation/README.md) · [Test your own photos](evaluation/README.md#test-your-own-photos) · [Reproduce the benchmark](evaluation/README.md#reproduce-the-benchmark)

## Install

Use Python 3.10+ and Git. Install [PyTorch](https://pytorch.org/get-started/locally/) for your GPU first. From this checkout, run

```bash
python -m pip install .
```

The accelerated path uses Linux, a BF16-capable NVIDIA GPU (Ampere or newer), PyTorch's built-in FlashAttention and a compatible Triton. We tested Python 3.12, PyTorch 2.11.0+cu128 and Triton 3.6.0. Keep the Triton cache on persistent storage to reuse compiled kernels across processes.

Request access to [facebook/loopmap](https://huggingface.co/facebook/loopmap) and sign in with `hf auth login`. To use a local checkpoint, download `model.safetensors` from the same repository.

## Python

Change the import in the [official quick start](https://github.com/facebookresearch/loopmap/tree/c9000a8307def5920f118fdb3dc70438f164d3f6#quick-start) to `faster_loopmap`.

```python
from pathlib import Path

from faster_loopmap import LoopMapper, load_images

mapper = LoopMapper.from_pretrained("facebook/loopmap", device="cuda")
# Alternatively, use LoopMapper.from_checkpoint("model.safetensors").
images = load_images(sorted(Path("frames").glob("*.jpg")))
loop = mapper.loop(images)
scene = loop.primary
print(loop.executed_steps, scene.camera_to_world.shape, scene.depth.shape)
```

For exactly eight iterations use `mapper.loop(images, max_steps=8, adaptive_stopping=False)`. A limit alone permits early stopping.

The result uses OpenCV camera axes. Camera poses are relative to the first view. Depth and world points share the same unknown scale.

## Command line

```bash
faster-loopmap --checkpoint model.safetensors --images frames/ \
  --output scene.npz --ply scene.ply
```

Use a directory of overlapping photos or a video. Add `--steps 8` for a fixed budget. The command uses the original argument parser and output format. Run `faster-loopmap --help` for all options.

## How it works

The first and last iterations use full attention. In between, 55 cross-view heads retain every patch. The other heads sample about one patch in eight per view and correct the attention weights. Triton fuses several operations around attention and the residual updates.

From iteration 3 the model reads out camera predictions. It checks camera stability in iterations 5–31 alongside LoopMap's latent stopping rule. A stop decision reserves one final full iteration within the budget. The model decodes depth once and averages the latest consecutive camera predictions whose adjacent changes stay below the stability thresholds. This approximation can change predictions.

Acceleration applies to the standard `LoopMapper.loop` call with multiple FP32 images and a budget of at least three iterations. Intermediate decoding, state continuation, custom stopping rules, memory-efficient mode, sequence parallelism and unsupported devices use upstream inference. The low-level `LoopMap` class is unchanged. Run one inference at a time per process.

## License

For noncommercial research under the [FAIR Noncommercial Research License](LICENSE). This project builds on Meta’s [LoopMap implementation](https://github.com/facebookresearch/loopmap/tree/c9000a8307def5920f118fdb3dc70438f164d3f6). Model weights are distributed separately by Meta.
