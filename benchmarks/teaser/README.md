# Reproduce the comparison film

The [film](../../web/teaser.mp4) follows the two reconstructions from the first image batch to the last completed iteration. LoopMap runs on the left and our method (Ours) on the right. The scenes illustrate how stopping varies. The seven seconds at the end use the independent [35-scene benchmark](../../results/scale.json).

## Setup

Install the repository with the `smerf` extra plus Pillow and `imageio-ffmpeg` with H.264 support. The titles use Nimbus Sans and DejaVu Sans Mono. Set `SMERF` to the undistorted capture folder containing `berlin` and `nyc`, `HYPERSIM` to the processed test data and `CHECKPOINT` to the original weights. The inputs and camera conventions match the [room benchmark](../README.md). Run from the repository root with the same GPU and a persistent Triton cache.

## KITTI drive

Prepare [the same 1,024 frames as the LoopMap viewer](KITTI.md). Set `KITTI` to the folder containing `sequences` and `poses`. The published experiment used one H200 for both timed runs, one new process per run and the same persistent Triton cache. The replay jobs can run on separate H200s with the same software. Reserve 7 GB of working space beyond the downloaded files. Use a new output directory for a new run.

```bash
set -e
br=runs/kitti/trace
python -m benchmarks.teaser.drive --data "$KITTI" --output "$br"
for method in faster loopmap; do
  python -m benchmarks.teaser.drive --output "$br" --checkpoint "$CHECKPOINT" --method "$method"
done
for method in loopmap faster; do
  python -m benchmarks.teaser.drive --output "$br" --checkpoint "$CHECKPOINT" --method "$method" --replay
done
python -m benchmarks.teaser.drive_report --root "$br" --output results/kitti.json
cp results/kitti.json runs/kitti/route.json
python -m web.drive
```

Each replay saves the 1,024 estimated camera poses and the predicted depths at projected laser returns. The report checks that the timed run and the replay used identical images, stopped on the same iteration, produced the same stopping signals and returned identical camera and depth arrays. The final sample uses the returned prediction, including any camera averaging.

The map displays the horizontal coordinates of the camera centers after a single similarity fit to all reference centers on each iteration. The route error is the root mean square 3D distance in metres. Depth error is the mean absolute relative error at valid laser pixels using this same scale. AUC@5 averages the credit for each unordered camera pair. Credit falls linearly from 100 at zero error to zero at 5° based on the larger of the relative rotation and translation-direction errors. The formula reproduces the scores from the 17 pose sets in the published viewer to its displayed precision. The measurements in [our report](../../results/kitti.json) use our own predictions.

## Rooms and rendering

```bash
set -e
source_dir=runs/teaser-oneshot
out=runs/iteration
for pair in "study 96" "ai_031_008 64" "nyc_living_room 64"; do
  read -r scene views <<< "$pair"
  root="$SMERF"
  if [ "$scene" = ai_031_008 ]; then root="$HYPERSIM"; fi
  python -m benchmarks.teaser.measure --oneshot --scene "$scene" --views "$views" \
    --root "$root" --checkpoint "$CHECKPOINT" --output "$source_dir"
  for method in loopmap faster; do
    python -m benchmarks.teaser.trace --root "$source_dir" --output "$out" \
      --scene "$scene" --method "$method" --checkpoint "$CHECKPOINT"
  done
  python -m benchmarks.teaser.iteration_metrics --scene "$scene" \
    --root "$root" --reference "$source_dir" --output "$out"
done
python -m benchmarks.teaser.race --source "$source_dir" --root "$out" \
  --curve results/scale.json --drive results/kitti.json
python -m benchmarks.teaser.inspector --source "$source_dir" --root "$out" --output web
cp "$out/teaser.mp4" "$out/poster.jpg" web/
cp "$out/metrics.json" results/teaser.json
python -m web.article
```

The room measurement command creates reusable references and predictions for verification. Its times do not appear in the film. Reuse these files when rerendering. Each trace starts in a new process and requires cache hits on both of our Triton kernels. The output contains per-iteration geometry and scores, `poster.jpg`, `teaser.mp4` and [metrics.json](../../results/teaser.json). Reserve at least 6 GB for the iteration dumps in addition to the source arrays.

## Reading the clocks

Both methods receive identical CPU RGB with the model loaded on an H200. Each timer covers a single first inference, without a model warmup. CUDA events mark transitions into the next iteration, including the preceding stop decision. The last timestamp uses synchronized wall time through the final decode and 3D unprojection. Each side freezes at its own finish time. Both clocks advance at the indicated playback rate. The drive pauses both clocks together for two seconds on the first iteration. The player checks that every iteration is visible.

We replay the hidden states to decode early camera and depth predictions outside the timer. These readouts never feed the next iteration. The final frame shows the prediction returned by the model, including any camera averaging. We compare latent histories and require matching camera, intrinsic and depth hashes across the reference, timed and replay runs.

For the rooms, each iteration is aligned by camera centers and unprojected onto a common viewing path. The inspector keeps its viewpoint fixed across iterations. The same spatial cuts and display filters apply on both sides. Rotation and translation-direction errors are medians over noncoincident ordered pairs in degrees. Depth AbsRel uses a scale fitted to camera centers. SMERF has sparse COLMAP observations and Hypersim has dense depth. All errors are measured before display filtering.

The closing chart compares mean first-call times on 35 scenes at each size. The timer starts with the model loaded and excludes rendering and scoring. The four film examples are separate from that benchmark.
