# Reproduce the comparison film

The film follows the predicted geometry along the same virtual camera path on each side. Both methods use the original checkpoint, identical CPU RGB tensors, one NVIDIA H200 per run and an adaptive 32-pass cap. The left side runs upstream LoopMap. The right side runs `reconstruct_oneshot` with fused kernels and the cuDNN attention backend disabled for the duration of inference.

The scenes were selected visually before measuring the stack. They illustrate individual results and overlap earlier room experiments. The 7-second closing chart switches to the matched ScanNet++ v2 and TartanAir v2 WB benchmark. It draws its two curves from [the scaling report](../../results/scale.json). The three demonstrations are excluded from those curves.

## Run

Install the repository with the `smerf` extra, plus Pillow and `imageio-ffmpeg` with H.264 support. The titles use Nimbus Sans and DejaVu Sans Mono. Run from the repository root. Set `SMERF` to the undistorted capture directory containing `berlin` and `nyc`, `HYPERSIM` to the processed test data directory and `CHECKPOINT` to the original weights. The room selection and calibrations are shared with [the room benchmark](../README.md).

```bash
out=runs/teaser-oneshot
for pair in "study 96" "ai_031_008 64" "nyc_living_room 64"; do
  read -r scene views <<< "$pair"
  root="$SMERF"
  if [ "$scene" = ai_031_008 ]; then root="$HYPERSIM"; fi
  python -m benchmarks.teaser.measure --oneshot --scene "$scene" --views "$views" \
    --root "$root" --checkpoint "$CHECKPOINT" --output "$out"
  python -m benchmarks.startup launch --oneshot --scene "$scene" --views "$views" \
    --checkpoint "$CHECKPOINT" --input "$out" --output "$out/startup"
done
python -m benchmarks.startup report --directory "$out/startup" \
  --output "$out/startup.json"
python -m benchmarks.teaser.render --root "$out"
python -m benchmarks.teaser.encode --root "$out" --timings "$out/startup.json" \
  --curve results/scale.json
```

After rendering once, repeat just the encoder command to update the closing chart. The encoder checks for all seven view counts and 35 matched scenes at each count. The output folder contains `teaser.mp4`, `poster.jpg` and `metrics.json`. The render step stores about 1.7 GB of reusable RGB panels. The encoder can run on CPU. Add `--preview` to inspect stills. Omitting `--timings` selects warm timing for the three individual examples. The closing chart always uses fresh processes.

## What the numbers mean

- **Closing chart** compares LoopMap with Faster LoopMap across 245 matched inputs. Each of 30 ScanNet++ v2 and 5 TartanAir v2 WB scenes contributes one input at 16, 24, 32, 50, 64, 80 and 100 views. Each pair runs on the same H200 with a fresh process per method and kernels cached on disk. Each point divides the arithmetic mean of LoopMap times by the corresponding Faster LoopMap mean. The first series starts after model loading. The second also counts imports and model loading. Both include first inference.
- **First call in each demonstration** measures CPU RGB to GPU cameras, depth and world points after loading the model. Each method runs once in each of three fresh processes. The reported median includes synchronization. Triton kernels are already cached on disk. The encoder checks input hashes, prediction hashes, pass counts, hardware and cache hits against the rendered results.
- **Warm calls** use one warm-up for each method followed by four timed calls in alternating order. The top-level aggregate timings in `metrics.json` describe only the three demonstrations. The separate `curve` field records all plotted benchmark points.
- **Camera errors** are median relative rotation and signed translation-direction errors in degrees over ordered, noncoincident camera pairs. **Depth AbsRel** uses one scale per sequence estimated from camera centers. SMERF provides sparse COLMAP tracks. Hypersim provides dense reference depth. Lower is better for all errors.
- **Playback** uses a similarity transform fitted to camera centers to align each reconstruction to the same reference frame. Each input pixel is unprojected with its method's estimated pose, intrinsics and depth. The renderer rejects depth discontinuities, blends visible samples in a thin front layer and supersamples both panels equally. Gaps and point-cloud artifacts can remain. The depth wipe shows rendered z in the same log color range for both sides. Metrics use the original outputs before display filtering. Playback duration and rendering time are independent of inference latency.
