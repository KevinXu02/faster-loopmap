# faster-loopmap

Single-GPU inference and paired benchmarks for [Meta LoopMap](https://github.com/facebookresearch/loopmap).
Uses the original checkpoint and provides optional sparse attention, fused kernels and camera aggregation.
For noncommercial research under the [FAIR license](LICENSE).

## Install

Use a Linux CUDA environment with BF16 support. The measurements used Python 3.12, PyTorch 2.11.0+cu128, Triton and one NVIDIA H200 per process. Install the matching PyTorch build first.

```bash
python -m pip install -e '.[test,smerf]'
python -m pytest -q
```

The package pins upstream LoopMap at [c9000a8](https://github.com/facebookresearch/loopmap/tree/c9000a8307def5920f118fdb3dc70438f164d3f6). Obtain the gated [model.safetensors](https://huggingface.co/facebook/loopmap) separately. No weights or imagery are included.

## Reconstruct

```bash
faster-loopmap --checkpoint model.safetensors --images photos --output room.npz \
  --method camera --steps 8 --window all --fused
faster-loopmap --checkpoint model.safetensors --images photos --output chain.npz \
  --method camera --steps 32 --window stable
faster-loopmap --checkpoint model.safetensors --images photos --output long.npz \
  --method head --max-steps 4
```

Supply an image folder or a video. Video sampling defaults to every tenth frame. Pass `--video-every` to change it. Output must be a new file. The NPZ contains RGB, frame names, intrinsics, camera-to-world matrices in OpenCV axes, optical-axis depth, world points, pass count and inference settings. The first camera defines the world frame and scale is arbitrary.

```python
from pathlib import Path
from loopmap import LoopMapper, load_images
from faster_loopmap import HEAD, reconstruct
from faster_loopmap.ensemble import reconstruct_ensemble

mapper = LoopMapper.from_checkpoint(Path("model.safetensors"))
images = load_images(sorted(Path("photos").glob("*.jpg")), long_side=512)
out = reconstruct_ensemble(mapper, images, steps=8, window="stable").primary
fast = reconstruct(mapper, images, method=HEAD, max_steps=4).primary
```

Use a single eval-mode mapper per worker. The sparse and fused paths temporarily override methods on that mapper. They require standard BF16 LoopMap blocks with 16 heads of width 64. Sequence parallelism, offloading and concurrent calls on a shared mapper are unsupported.

## Methods

| CLI | Inference |
|---|---|
| `dense` | Upstream adaptive inference. Default upper limit of 32 passes. |
| `head` | `resparse.head+fused@pose`. Preserve concentrated heads and special queries. Sample roughly one eighth of patch keys on other heads and correct the mass of sampled keys. |
| `hybrid` | `hybrid+fused/dense+fused@pose.fast`. Use local and pooled context early, protect matching layers, then thin patch keys. Reserve one full-attention pass for the finish. |
| `camera` | Fixed horizon, default 8. From pass 3, collect camera predictions. Only the final pass decodes depth. Use `--fused` for dense Triton kernels. |

Both sparse paths use the upstream latent cutoff and can also stop on camera stability. The head mask was calibrated on the Berlin living room. Treat that room as in-sample. The hybrid stop thresholds are twice as loose and the dense finish counts towards the cap. Kernel fusion changes floating-point reduction order.

Camera predictions use view 0 axes, mean-centered trajectories and RMS scale normalization. The rotation mean is projected onto SO(3), intrinsics are averaged and translations are expressed in final-pass units. Depth is untouched. Points are recomputed using the selected cameras. There is no latent averaging.

- `--window all` uses all camera predictions from pass 3.
- `--window last3` uses up to three trailing predictions.
- `--window stable` uses the longest trailing run with consecutive changes below 0.15° RMS rotation, 0.005 RMS normalized center displacement and 0.005 RMS log focal change. It falls back to the final prediction on an unstable last transition. This changes the averaging window only.

See the [measurements](RESULTS.md) and [reproduction guide](benchmarks/README.md). The experiments use [LoopMap](https://arxiv.org/abs/2612.10865), its original model and the [MapAnything evaluation code](https://github.com/facebookresearch/map-anything). SMERF references are from the [Zip-NeRF and SMERF authors](https://smerf-3d.github.io/#data). This is an independent implementation.
