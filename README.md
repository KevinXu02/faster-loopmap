# Faster LoopMap

> **News · Dec 17, 2026** — Faster LoopMap v0.4 now supports [**Meta’s accelerated LoopMap**](https://github.com/facebookresearch/loopmap/tree/08f4522114d45e253822280084aba8336fad9a29#acceleration--memory-presets). On top of its default Balanced mode, we measured **2.15× speedup at 8–64 views** on MapAnything and [**1.53× at 100–256 views**](evaluation/README.md#long-sequences) on ScanNet++ and TartanAir combined.

Every row compares against **LoopMap Accelerated (Balanced)**, which already uses fused Triton kernels, INT8 weights and ASAP3R for long sequences.

[Blog](https://kevinxu02.github.io/blog/faster-loopmap/) · [3D viewer](https://kevinxu02.github.io/blog/faster-loopmap/#gallery) · [Evaluation](evaluation/README.md) · [LoopMap paper](https://arxiv.org/abs/2612.10865)

| Views | Benchmark | Speedup vs. accelerated LoopMap ↑ | Camera change ↑ | Depth AbsRel change ↓ |
|---|---|---:|---:|---:|
| 8–24 | MapAnything | **1.54×** | +0.03 AUC@5 | +0.001 pp |
| 32–64 | MapAnything | **2.29×** | +0.04 AUC@5 | -0.020 pp |
| 100–256 | ScanNet++ v2 | **1.64×** | +0.45 AUC@3 | -0.001 pp |
| 100–256 | TartanAir v2 WB | **1.22×** | +0.30 AUC@3 | +0.079 pp |

Warm inference on an RTX PRO 6000. Depth changes are in percentage points. The [long-sequence results](evaluation/README.md#long-sequences) use the pre-integration prototype.

<details>
<summary>MapAnything speed and quality vs. accelerated LoopMap</summary>

<p align="center">
  <a href="evaluation/README.md"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/speedup_dark.svg">
    <img src="assets/speedup.svg" width="49%" alt="Speedup over accelerated LoopMap was 1.41× at 8 views and 2.29× at 64 views.">
  </picture></a>
  <a href="evaluation/README.md"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/quality_dark.svg">
    <img src="assets/quality.svg" width="49%" alt="From accelerated LoopMap to Faster LoopMap, MapAnything AUC@5 went from 94.946 to 94.981, depth error from 2.794% to 2.784% and point error from 4.478% to 4.391%.">
  </picture></a>
</p>

</details>

## Install

Install [PyTorch](https://pytorch.org/get-started/locally/) for your GPU, then run this from the checkout with Python 3.10+ and Git.

```bash
python -m pip install .
```

The fast path uses Linux, a BF16-capable NVIDIA GPU (Ampere or newer), FlashAttention and Triton. Installation pins [LoopMap](https://github.com/facebookresearch/loopmap/tree/08f4522114d45e253822280084aba8336fad9a29). Request access to [facebook/loopmap](https://huggingface.co/facebook/loopmap) and sign in with `hf auth login`.

## Python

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

Camera poses often stabilize before the model’s internal features do. From iteration 5, we check camera stability alongside LoopMap’s stopping rule. We align and average stable camera predictions and decode depth once.

- **Dense attention above 24 views.** In middle iterations, 55 focused heads keep every patch. The other heads sample one in eight.
- **[ASAP3R](https://asap3r.github.io/) at 100+ views.** Nine global layers contain focused heads and keep clustering every iteration. The other ten skip clustering and sample patches across the sequence.

Balanced selects the attention mode based on resolution and view count. Other input sizes keep the official attention policy. Individual predictions can change.

<details>
<summary>Compatibility</summary>

Use default settings with multiple FP32 images and at least three iterations. Per-call schedule overrides, nonstandard schedules, intermediate decoding, continuation, sequence parallelism and unsupported devices use upstream inference. Run one sequence at a time per mapper.

We tested Python 3.12, PyTorch 2.11.0+cu128 and Triton 3.6.0. Keep the Triton cache on persistent storage to reuse compiled kernels across processes.

</details>

## License

For noncommercial research under the [FAIR Noncommercial Research License](LICENSE). This project builds on Meta’s [LoopMap implementation](https://github.com/facebookresearch/loopmap/tree/08f4522114d45e253822280084aba8336fad9a29). Model weights are distributed separately by Meta.
