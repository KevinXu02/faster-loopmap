# Can more GPU fusion speed up Faster LoopMap?

The [released method](../../faster_loopmap/stack) already fuses query/key normalization with rotary embeddings. Two sources of extra memory traffic remain. Splitting attention heads into groups moves features around, and adding each block's update converts a full array from BF16 to FP32. These experiments keep the same photos, weights, attention heads, stopping rule and camera averaging. The default inference path is unchanged.

## First reconstruction

We recommend trying **`packed-add`** first. It packs the attention inputs by head, combines the sampled attention outputs while restoring the original token layout, and reads BF16 updates directly into the FP32 residual addition. Native LayerNorm stays in place.

| GPU | Photos | Scenes | Current | Packed + residual | Speedup | Faster on |
|---|---:|---:|---:|---:|---:|---:|
| H100 | 64 | 19 | 12.67 s | 11.93 s | 1.062× | 16/19 |
| H100 | 100 | 19 | 23.54 s | 22.34 s | 1.054× | 19/19 |
| A100 | 64 | 6 | 25.11 s | 23.85 s | 1.053× | 6/6 |
| A100 | 100 | 6 | 43.85 s | 42.21 s | 1.039× | 6/6 |

Across all 50 comparisons, the cameras, intrinsics and depth matched the baseline byte for byte. Iteration counts also matched. These observations apply to the tested inputs and software versions.

The [H100 records](../../results/fusion/h100.json) cover 14 ScanNet++ v2 and five TartanAir v2 WB scenes. The [A100 records](../../results/fusion/a100.json) cover a subset of four and two. Each speedup divides mean time for the released Faster LoopMap by mean time for the candidate on the same GPU model and inputs. Small differences can reflect timing noise. Each pair has one timed inference per method.

- **`packed`** isolates [input packing and output merging](packed.py). On the H100 it gave 1.020× at 64 views and 1.009× at 100 views.
- **`add`** isolates the [residual update](residual.py). On the [six-scene H100 subset](../../results/fusion/h100-add.json) the residual change alone gave 1.032× at 64 views and 1.023× at 100. Adding packing gave 1.051× and 1.058× on those same inputs.
- **`deep`** also fuses LayerNorm and the cast before the next matrix multiplication. Its reduction order changes. At 100 views on the H100 it reached 1.074×, but on TartanAir OldScandinavia, AUC@3 fell by 1.27 points and depth AbsRel rose by 0.38 percentage points. Both runs reached 32 iterations.

## FlexAttention

The current implementation uses two attention calls to weight sampled patches correctly alongside camera and register tokens. FlexAttention can fold the same correction into the attention scores with a single softmax.

We tested the Triton backend in PyTorch 2.11.0+cu128. With 64 photos, four iterations and two scenes, mean first-call time increased from [4.19 to 18.77 seconds on H100](../../results/fusion/h100-flex.json) and from [6.89 to 14.05 seconds on A100](../../results/fusion/a100-flex.json). This includes the time PyTorch spent preparing the compiled function in each new process.

Compilation alone does not explain the difference. [After warmup](../../results/fusion/attention.json), the current two-call implementation won in all 60 operator comparisons across A100, H100 and H200. These measurements cover five tensor shapes, several tile choices and two processes per configuration. They isolate attention after gathering keys and values. Different masks or shapes may change the result.

## Try one reconstruction

Use a source checkout with the [inference environment](../../README.md#install). The experimental backends temporarily replace process-wide Python functions. Use a dedicated process with one BF16 CUDA mapper and no concurrent requests. The packing kernels assume LoopMap’s 16 heads of width 64 and its fused query/key layout.

```python
from pathlib import Path

from loopmap import LoopMapper, load_images
from benchmarks.fusion import reconstruct

mapper = LoopMapper.from_checkpoint("model.safetensors")
images = load_images(sorted(Path("photos").glob("*.jpg")))
result = reconstruct(mapper, images, method="packed-add", max_steps=32)
print(result.executed_steps, result.primary.camera_to_world.shape)
```

## Reproduce the measurements

Prepare the [100-view inputs](../README.md#first-call-speed-by-view-count) and set `CKPT` to the local checkpoint. Start a fresh output directory whenever the hardware, code or checkpoint changes. For the A100 subset use indices `0 2 11 24 31 34`. Run one index at a time on a given GPU.

```bash
export TRITON_CACHE_DIR="$HOME/.triton/cache"
export TORCHINDUCTOR_COMPILE_THREADS=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=runs/fusion/h100
indices=(0 2 6 7 9 11 12 15 17 19 21 24 26 29 30 31 32 33 34)
methods=(current packed packed-add deep)
for views in 64 100
do
  for i in "${indices[@]}"
  do
    python -m benchmarks.fusion.run --input runs/scale-inputs --output "$out" \
      --index "$i" --views "$views" --checkpoint "$CKPT" --steps 32 \
      --methods "${methods[@]}"
  done
done
python -m benchmarks.fusion.report "$out/k32-v64" "$out/k32-v100" \
  --methods "${methods[@]}" --scenes "${#indices[@]}" --output "$out/results.json"
```

Use a separate directory for each comparison. The [residual ablation](../../results/fusion/h100-add.json) uses the six subset indices on H100 and `--methods current add packed-add`. The FlexAttention experiment uses indices 2 and 34, `--views 64 --steps 4 --methods current packed flex`. Report only `k4-v64` for that experiment. The operator benchmark runs with `python -m benchmarks.fusion.micro`. Repeat in a second process, then try `--tile 128 64` on A100 and H100 and `--tile 128 128 --prescale` on H100.

The driver shuffles methods and launches each in a new Python process. Timing starts with RGB on the CPU and the model loaded. It ends after cameras, depth and 3D points are ready and CUDA is synchronized. An initial miss in a custom Triton kernel seeds the persistent cache and triggers a fresh process. All reported custom kernel requests hit that cache. PyTorch compilation for FlexAttention is timed separately from this cache check and remains in the first-call result.

[Local metrics](../metrics.py) use both directions of each camera pair for AUC@3 and one camera-derived scale per scene for depth AbsRel. These are diagnostic subsets of the view-count sweep. The results do not change the [full MapAnything evaluation](../../results/full.json) or the [1,024-photo KITTI and 512-photo LaMAR gallery](../../results/gallery.json).
