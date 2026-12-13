# faster-loopmap

Single-GPU inference and paired benchmarks for [Meta LoopMap](https://github.com/facebookresearch/loopmap).
Uses the original checkpoint and provides optional sparse attention, fused kernels and camera aggregation.
For noncommercial research under the [FAIR license](LICENSE).

[Open the private interactive benchmark](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site) or open [web/index.html](web/index.html) from a local checkout. Switch datasets, compare changes against the baseline, inspect the worst scenes and export CSV.

[Read the illustrated guide](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site/blog.html) · [Speed by view count](results/scale.json) · [Fusion and cache trials](results/oneshot-startup.json) · [Full MapAnything benchmark](results/full.json)

## Full MapAnything evaluation

Across 3,840 paired inputs, the camera score changed by +0.010 points, relative depth error by −0.067 percentage points and 3D point error by −0.207 percentage points. Reconstruction ran **2.34× faster** on the 3,710 matched inputs timed after warmup. With 16–100 views the speedup was **2.37×**. The [dataset breakdown](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site/blog.html?v=gallery-all#results) shows where point accuracy fell even as camera accuracy rose. See the [complete dashboard](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site/index.html?v=gallery-all#full) for individual scenes.

## Interactive 3D reconstructions

[Compare by iteration or elapsed time](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site/blog.html?v=gallery-all#gallery) · [Explore attention](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site/blog.html?v=gallery-all#attention) · [Reproduce the four scenes](benchmarks/teaser/GALLERY.md)

We matched [1,920 original photographs](results/gallery-frames.json) to the first four scenes on the [LoopMap project page](https://facebookresearch.github.io/loopmap/#recon-intro). The gallery replays both first inferences on a shared clock. Orbit, pan and zoom both reconstructions together, or switch to the same iteration. [See the four speedups and accuracy changes](RESULTS.md#four-interactive-reconstructions). The separate attention viewer shows measured weights in the unmodified model.

## Watch the loop converge

[Inspect every iteration](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site/blog.html?v=gallery-only#gallery) · [Download the earlier film](web/teaser.mp4) · [Reproduce the drive](benchmarks/teaser/README.md)

We ran both methods on the 1,024 images used in the [LoopMap KITTI 00 demo](https://facebookresearch.github.io/loopmap/#lc-kitti-1024). Switch from iteration 1 to iteration 3 to see the predicted streets line up with the measured route. LoopMap’s route error fell from 80.53 to 3.75 metres. Both methods kept running for all 32 iterations. Our method took 418.98 seconds versus 775.54 for LoopMap (1.85×) on the same H200. [Compare the final accuracy](RESULTS.md#replaying-the-kitti-00-drive).

[Per-method comparisons](results/components.json) cover 24 variants on 35 scenes with 64 views each. The full combination reduced mean first-call time from 20.51 to 9.82 seconds (2.09×). A separate [MapAnything test](benchmarks/GATE.md) checks whether the camera and depth results transfer to a different draw of 64 views.

## First-call speed by view count

[![First-reconstruction speedup over LoopMap for 16 to 100 images on the same 35 scenes](results/scale.svg)](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site/blog.html#scaling)

Mean first-call latency dropped from 7.78 to 4.02 seconds at 32 views, 20.48 to 10.05 at 64 and 42.56 to 18.74 at 100. Across all seven sizes the speedup was **2.16×**. The timer starts with the model loaded.

The same 35 scenes contribute at every size. Each method runs once in a fresh process on the same H200 per pair, with Triton kernels cached on disk. [Explore each dataset](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site/#scale) or [inspect all 245 pairs](results/scale-pairs.json).

## Choosing a configuration

- For **one scene per process**, try `--method oneshot`. Keep Triton's cache on persistent storage. This path avoids cuDNN attention plan setup for many different head layouts. Other cuDNN operations remain available. Try `--no-fuse` for short runs or machines without a reusable Triton cache. The number of views alone does not predict where the fastest method changes.
- For **repeated calls**, `--method stack` uses normal PyTorch attention dispatch. Its dense first and last iterations surround sparse iterations. The original 108-input study, including the camera ablation, used commit [c535fe1](https://github.com/KevinXu02/faster-loopmap/tree/c535fe1). Our final test uses the same 108 ordered inputs. The two paths can return different predictions and stop on different iterations.
- To keep the adaptive budget available while cutting compute, try `--method camera --max-steps 32 --early-exit`. This selects stable averaging by default. On new 16-view samples the speedups were 1.41× on ScanNet++ v2, 1.17× on ETH3D and 1.03× on TartanAir v2 WB.
- For a tight latency budget on long room sequences, use eight iterations and a camera ensemble. The fused version ran 4.80× faster than upstream adaptive on the three 96-view Berlin rooms. Sparse depth AbsRel increased from 1.016% to 1.106%.
- For uncertain geometry, start with `--method camera --max-steps 32 --window stable`. This preserves the original stopping criterion. Leave fusion off when depth is critical. We observed a large depth regression on one OldScandinavia sample even at 32 fused iterations.
- For a four-iteration budget in the original full sweep, `head` delivered 2.47× and `hybrid` 1.89× over the dense baseline across 3,840 paired MapAnything inputs. The respective AUC@5 costs were 0.52 and 0.39 points. See [results and caveats](RESULTS.md).

## Install

Use a Linux CUDA environment with BF16 support. The measurements used Python 3.12, PyTorch 2.11.0+cu128, Triton and one NVIDIA H200 per process. Install the matching PyTorch build first.

```bash
python -m pip install -e '.[test,smerf]'
python -m pytest -q
```

The package pins upstream LoopMap at [c9000a8](https://github.com/facebookresearch/loopmap/tree/c9000a8307def5920f118fdb3dc70438f164d3f6). Obtain the gated [model.safetensors](https://huggingface.co/facebook/loopmap) separately. No weights or raw datasets are included. The article includes a rendered comparison film and a downsampled 3D cutaway.

## Reconstruct

```bash
export TRITON_CACHE_DIR="${HOME}/.triton/cache"
faster-loopmap --checkpoint model.safetensors --images photos --output quick.npz \
  --method oneshot --max-steps 32
faster-loopmap --checkpoint model.safetensors --images photos --output native.npz \
  --method oneshot --no-fuse
faster-loopmap --checkpoint model.safetensors --images photos --output room.npz \
  --method camera --steps 8 --window all --fused
faster-loopmap --checkpoint model.safetensors --images photos --output chain.npz \
  --method camera --max-steps 32 --window stable
faster-loopmap --checkpoint model.safetensors --images photos --output long.npz \
  --method head --max-steps 4
```

Supply an image folder or a video. Video sampling defaults to every tenth frame. Use `--video-every` to change it. Output must be a new file. The NPZ contains RGB, frame names, intrinsics, camera-to-world matrices in OpenCV axes, optical-axis depth, world points, iteration count and inference settings. The first camera defines the world frame and scale is arbitrary.

```python
from pathlib import Path
from loopmap import LoopMapper, load_images
from faster_loopmap import HEAD, reconstruct
from faster_loopmap.ensemble import reconstruct_ensemble

mapper = LoopMapper.from_checkpoint(Path("model.safetensors"))
images = load_images(sorted(Path("photos").glob("*.jpg")), long_side=512)
out = reconstruct_ensemble(
    mapper, images, steps=32, adaptive=True, window="stable"
).primary
fast = reconstruct(mapper, images, method=HEAD, max_steps=4).primary
```

The CLI defaults to `hybrid`. Choose the method explicitly for comparisons. Use a single eval-mode mapper per worker. The sparse and fused paths temporarily override methods on that mapper. They require standard BF16 LoopMap blocks with 16 heads of width 64. Sequence parallelism, offloading and concurrent calls on a shared mapper are unsupported.

## Methods

| CLI | Inference |
|---|---|
| `oneshot` | **Ours**. Combined stack with scoped FlashAttention, memory-efficient and math backends. Avoids cuDNN attention plan creation on the first call. |
| `stack` | Full first iteration, head-aware sparse middle iterations and one full final correction. Uses stable camera averaging and decodes depth once. Both combined paths take `--max-steps` (default 32, minimum 3). Both enable fusion unless `--no-fuse` is set. |
| `dense` | Upstream adaptive inference. Default upper limit of 32 iterations. |
| `head` | `resparse.head+fused@pose`. Preserve concentrated heads and special queries. Sample roughly one eighth of patch keys on other heads and correct the mass of sampled keys. |
| `hybrid` | `hybrid+fused/dense+fused@pose.fast`. Use local and pooled context early, protect matching layers, then thin patch keys. Reserve one full-attention iteration for the finish. |
| `camera` | Use a fixed horizon with `--steps` (default 8) or preserve the latent stopping rule with `--max-steps`. From iteration 3, collect camera predictions. Only the final iteration decodes depth. Use `--fused` for dense Triton kernels. |

The original Head and Hybrid paths use the upstream latent cutoff and can also stop on camera stability. The head mask was calibrated on the Berlin living room. Treat that room as in-sample. The hybrid stop thresholds are twice as loose and the dense finish counts towards the cap. Kernel fusion changes floating-point reduction order.

Camera predictions use view 0 axes, mean-centered trajectories and RMS scale normalization. The rotation mean is projected onto SO(3), intrinsics are averaged and translations are expressed in final-iteration units. Depth is untouched. Points are recomputed using the selected cameras. There is no latent averaging.

- `--window last` returns the upstream final camera and point decoder directly. With early exit, intermediate camera probes stop after iteration 8.
- `--window all` uses all camera predictions from iteration 3.
- `--window last3` uses up to three trailing predictions.
- `--window stable` uses the longest trailing run with consecutive changes below 0.15° RMS rotation, 0.005 RMS normalized center displacement and 0.005 RMS log focal change. It falls back to the final prediction on an unstable last transition. This changes the averaging window only.

If the latent cutoff fires before iteration 3, only the final camera is used. Without `--early-exit`, adaptive camera inference uses the stock stopping criterion. Fused floating-point changes can move the stopping time.

With `--early-exit`, the stock latent rule always has priority. At iterations 5 through 8 only, a second rule can terminate if the last two camera transitions meet all three stability thresholds, the latent residual is at most 0.8 and it has risen by at most 10% since the last iteration. If these conditions fail, the original rule and cap remain in force. The output records `exit_reason` (latent, camera or cap) and `averaged_cameras`. Python callers set `steps=32, adaptive=True, window="stable", early_exit=True`. The extra decision uses only the observed predictions, without reference cameras or intermediate depth decoding.

In the combined paths, a camera or latent exit requests one final dense correction inside the cap. The output includes this iteration. An exit reason describes the decision on the previous iteration. On a sparse-to-dense jump the stable suffix can shrink to one camera. The combined paths use no latent extrapolation, caching of scene features or retraining.

The combined paths operate on one exclusive mapper. Run `--method oneshot` in an exclusive process, since its temporary attention backend context may affect other threads. The Python entry points are `faster_loopmap.stack.reconstruct_oneshot` and `reconstruct_stack`, both accepting `(mapper, images, max_steps=32, fused=True)`.

See the [measurements](RESULTS.md) and [reproduction guide](benchmarks/README.md). The experiments use [LoopMap](https://arxiv.org/abs/2612.10865), its original model and the [MapAnything evaluation code](https://github.com/facebookresearch/map-anything). SMERF references are from the [Zip-NeRF and SMERF authors](https://smerf-3d.github.io/#data). This is an independent implementation.
