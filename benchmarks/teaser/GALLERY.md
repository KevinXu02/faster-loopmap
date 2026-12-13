# Explore the four published camera sequences

[Interactive comparison](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site/blog.html#reconstructions) · [Per-iteration timing and accuracy](../../results/gallery.json) · [Upstream gallery](https://facebookresearch.github.io/loopmap/#recon-intro)

The [ordered frame manifest](../../results/gallery-frames.json) lists each source filename and its SHA-256. The reference poses determine the order of the photographs. We use the first four scenes from the original gallery. We measure LoopMap and Ours with the same local preprocessing. The authors did not publish hashes of the RGB tensors that produced their demo. The original VGGT-Ω results remain available in the upstream gallery.

## Verify a local copy

If you already have the four folders and their `frames.json` files, run the command below with the directory containing them or its ZIP archive. This checks the source name, frame index and SHA-256 of every original photograph against the ordered manifest. It uses only the Python standard library.

```bash
python -m benchmarks.teaser.verify_photos loopmap-demo-photos.zip
```

## Prepare the photographs

Install the [film dependencies](README.md), OpenCV, PyYAML and `onnxruntime==1.23.2`. Keep an upstream LoopMap checkout at `../loopmap` with the `gh-pages` history fetched. The reference snapshot is [4fc4788](https://github.com/facebookresearch/loopmap/tree/4fc4788a7f99037535ffaac411a3e96eca3a95c9/qualitative/assets/reconstruction). The web assets contain camera positions and downsampled reconstructions. The original photographs come from the datasets below. Keep them in local data directories, following the respective dataset terms.

**KITTI 00, 1,024 views.** Prepare the [odometry frames](KITTI.md) and run the [timed and replayed drive](README.md#kitti-drive) through scoring. The drive’s reference is the left color camera. For quantitative scoring, its initial camera defines the origin. This fixed coordinate change cancels under similarity alignment. The supplementary replay below records the model’s predicted intrinsics and samples its predicted depths across the image, including pixels with no laser return.

```bash
for method in loopmap faster
do
  python -m benchmarks.teaser.drive_viewer --method "$method" \
    --trace runs/kitti/trace --output runs/kitti/viewer \
    --checkpoint "$CHECKPOINT" --cap 32
done
```

**LaMAR LIN, 512 views.** Use the [LaMAR phone session](https://lamar.ethz.ch/) `ios_2022-02-10_14.47.24.zip` and the [VidMap calibration bundle](https://github.com/cvg/vidmap/releases/tag/dataset-assets-v2). The [VidMap download inventory](https://github.com/cvg/vidmap/blob/f8e97c19be3cfcbc9887f648d0fbfaf7df1144b6/vidmap/datasets/assets/lamar/source_archives.json) gives the archive size, official location and SHA-256. Set `LIN_ZIP` to the archive path and `VIDMAP` to the directory containing the extracted `LIN/rec` model. The preparation script matches all 512 reference cameras after expressing the registered poses in the frame of the first camera. It checks the camera calibration against the original files. The portrait photographs are 1,440 × 1,920 pixels. The inference grid is 384 × 512.

```bash
mkdir -p runs/lamar
git -C ../loopmap show 4fc4788a7f99037535ffaac411a3e96eca3a95c9:qualitative/assets/reconstruction/lc-lamar-lin-512.js > runs/lamar/official.js
python -m benchmarks.teaser.lamar --archive "$LIN_ZIP" \
  --model "$VIDMAP/LIN/rec" --viewer runs/lamar/official.js \
  --raw "$DATA/lamar" --output runs/lamar-viewer
```

**Oxford Spires, Christ Church 02, 256 views.** The [March 18 recording](https://huggingface.co/datasets/ori-drs/oxford_spires_dataset/tree/03f4382308333aa70c3253f12acd3fbf0c7c4a15/sequences/2024-03-18-christ-church-02) contains three fisheye cameras. We match the reference camera to cam0, use the original capture timestamps, verify each JPEG’s CRC and retain the original bytes. We follow [VidMap’s monocular rectification](https://github.com/cvg/vidmap/blob/f8e97c19be3cfcbc9887f648d0fbfaf7df1144b6/vidmap/datasets/prepare/spires.py) before loading 512 × 384 images. Only the rectified copies enter inference.

```bash
python -m benchmarks.teaser.spires_fetch --data "$DATA/spires"
python -m benchmarks.teaser.spires --data "$DATA/spires" --output runs/spires-viewer
```

**SMERF Berlin, 128 views.** Set `BERLIN` to the directory with `images` and `sparse/0` from the [undistorted release](https://smerf-3d.github.io/#data). We match both centers and rotations to the published cameras. The 4,000 × 2,280 release JPEGs map to 512 × 288 for inference. The depth reference consists of sparse COLMAP observations.

```bash
python -m benchmarks.teaser.berlin prepare --data "$BERLIN"
```

## Time, reconstruct and display

Use the same H200 for the two timed processes on a given scene. Keep the Triton cache across invocations. Both methods allow up to 32 iterations. The timing starts after loading the model, with RGB on the CPU. Intermediate times mark the transition to the next iteration. The last value includes final decoding and synchronization. The replay records intermediate poses, intrinsics and depth maps outside this timing. An independent worker may start a replay as soon as its timed output is ready. A file lock prevents duplicate work when the other method finishes. Scoring waits for active replays. We compare the stopping signals and terminal output hashes. The module named `berlin` also handles the two long walks.

```bash
for scene in lamar spires berlin
do
  for stage in time replay
  do
    for method in loopmap faster
    do
      python -m benchmarks.teaser.berlin "$stage" --scene "$scene" \
        --method "$method" --output "runs/$scene-viewer" --checkpoint "$CHECKPOINT"
    done
  done
  python -m benchmarks.teaser.berlin score --scene "$scene" --output "runs/$scene-viewer"
done
for scene in kitti lamar spires
do
  python -m benchmarks.teaser.sky --scene "$scene"
done
for scene in kitti lamar spires berlin
do
  python -m benchmarks.teaser.viewer --scene "$scene"
done
python -m benchmarks.teaser.gallery_report
```

The camera score uses the continuous, signed, five-degree convention described in the [drive protocol](README.md). ATE is the root mean square distance between predicted and reference camera centers after one similarity alignment per iteration. The two walks have no depth reference in these experiments. We show ATE for them. The drive and Berlin use relative depth error at observed pixels.

On the outdoor sequences we use [LoopMap’s own sky filter](https://github.com/facebookresearch/loopmap/blob/c9000a8307def5920f118fdb3dc70438f164d3f6/loopmap/utils/sky.py) with the [skyseg weights](https://huggingface.co/JianyuanWang/skyseg/tree/3ba8c6df1d9ba9ff26f637c7ba9568ac11a9aa7f). We exclude pixels with a resized normalized response of 32 or higher before selecting points. Every model and iteration shares the same mask. The report checks its SHA-256 and rejects any masked display sample. This filter can hide bright façades or areas with little texture. It only affects the browser display.

The article reconstructs a compact point cloud in the browser. The exporter selects one set of pixel indices using the final outputs of both methods. At every iteration we use the corresponding predicted depths, intrinsics and camera poses. We apply the same scene crop and depth-edge filters, then quantize positive depths on a 12-bit logarithmic scale for display. Invalid samples are omitted. Some early points can therefore lie outside the display. The full score computation precedes this sampling and quantization. The elapsed-time control selects the last completed iteration of each model at the requested time. Playback runs at a reduced time scale.
