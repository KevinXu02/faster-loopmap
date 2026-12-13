# Reproduce the comparison film

The film follows the predicted geometry along the same virtual camera path on each side. Both methods use the original checkpoint, identical CPU RGB tensors, one NVIDIA H200 per run and an adaptive 32-pass cap. The left side runs upstream LoopMap. The right side runs `reconstruct_oneshot` with fused kernels and the cuDNN attention backend disabled for the duration of inference.

The scenes were selected visually before measuring the stack. They illustrate individual results and overlap earlier room experiments. They do not estimate average performance across the benchmark.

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
python -m benchmarks.teaser.encode --root "$out" --timings "$out/startup.json"
```

For the default backend comparison, omit `--oneshot` from both commands in the loop and choose a separate output directory. The two backends can produce different predictions. Each video must use the matching inference results and timings.

The output folder contains `teaser.mp4`, `poster.jpg` and `metrics.json`. The render step stores about 1.7 GB of reusable RGB panels. The encoder can run on CPU. Add `--preview` to inspect stills. Omitting `--timings` selects the warm comparison and changes the captions.

## What the numbers mean

- **First call** measures CPU RGB to GPU cameras, depth and world points after loading the model. Each method runs once in each of three fresh processes. The reported median includes synchronization. Triton kernels are already cached on disk. The encoder checks input hashes, prediction hashes, pass counts, hardware and cache hits against the rendered results.
- **Warm calls** use one warm-up for each method followed by four timed calls in alternating order. The summary divides the sum of the three scene medians for LoopMap by the corresponding sum for Faster LoopMap.
- **Camera errors** are median relative rotation and signed translation-direction errors in degrees over ordered, noncoincident camera pairs. **Depth AbsRel** uses one scale per sequence estimated from camera centers. SMERF provides sparse COLMAP tracks. Hypersim provides dense reference depth. Lower is better for all errors.
- **Playback** uses a similarity transform fitted to camera centers to align each reconstruction to the same reference frame. Each input pixel is unprojected with its method's estimated pose, intrinsics and depth. The renderer rejects depth discontinuities, blends visible samples in a thin front layer and supersamples both panels equally. Gaps and point-cloud artifacts can remain. The depth wipe shows rendered z in the same log color range for both sides. Metrics use the original outputs before display filtering. Playback duration and rendering time are independent of inference latency.
