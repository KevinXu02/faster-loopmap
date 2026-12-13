# Reproduction guide

Run these modules from the root of the checkout. Set `CKPT` to the downloaded LoopMap safetensors file. The reference run used [revision 62fda96](https://huggingface.co/facebook/loopmap/tree/62fda9617533dc0da792a8ac0062b5fb86dfd051). SHA-256 hashes for the checkpoint, scorer and ordered inputs are in [mapanything.json](../results/mapanything.json). Each job used one H200. Use separate processes and fresh output directories.

## MapAnything dense N-view

The [upstream VGGT-Ω launcher](https://github.com/facebookresearch/map-anything/blob/b9e220cd778b8559e8a868a553bc6890e684ae94/bash_scripts/benchmark/dense_n_view/vggt_omega.sh) defines the eight input sizes. Use an editable install so the repository, configs and scoring script remain together. A separate Python environment with the same CUDA PyTorch build can keep the dependencies isolated.

```bash
git clone https://github.com/facebookresearch/map-anything.git ../map-anything
git -C ../map-anything checkout b9e220cd778b8559e8a868a553bc6890e684ae94
python -m pip install -e ../map-anything -e '.[test]'
export OPENCV_IO_ENABLE_OPENEXR=1
python -m pytest -q tests/test_mapanything.py
```

Unpack the [benchmark release](https://huggingface.co/datasets/facebook/map-anything-benchmarking/tree/4e93cd6969ccf2a8836c2d256df5aaf2ffa91936) under `DATA` following [the archive manifest](mapanything_files.json). The three subdirectories are `eth3d`, `scannetppv2` and `tav2_wb`. Each scene directory must directly contain `scene_meta.json`. Scene selection happens after constructing the full epoch so filtering retains the original random walks. Each scene gets ten deterministic seeds. Missing samples raise an error.

### Adaptive LoopMap versus Ours

The [full paired run](../results/full.json) uses the original adaptive stopping rule and the combined method with a limit of 32 iterations. Give each of the 100 independent jobs a separate H200 or execute them in sequence. One job starts two fresh processes on the same GPU. The order alternates by shard. Keep the same evaluation environment, code revision and checkpoint throughout. Use a persistent Triton cache.

```bash
for job in $(seq 0 99)
do
  python -m benchmarks.full_sweep --index "$job" --output runs/full32 \
    --checkpoint "$CKPT" --data-root "$DATA" --workers 2
done
python -m benchmarks.full_report runs/full32 results/full.json --reference runs/full
python -m web.export runs
python -m web.article
```

The reference in the last audit is the earlier four-iteration sweep described below. It provides an independent check of the ordered image identifiers. The two new runs also record SHA-256 hashes of their input RGB tensors, computed before timing. The report checks both model outputs against the released scorer’s per-set records. To audit only completed sizes while a run is in progress, add `--views 32 50 100` and write to a separate output file. Omit `--reference` when the earlier sweep is absent. The article export requires the independent check and the complete benchmark. The static exports also use the other article experiments described below.

We aggregate the ten draws per scene in each dataset and view count. Each dataset and each selected size receive equal weight in the quality mean. This retains all requested inputs, including repeated images on ETH3D. The report tracks repetitions within a sample separately from repeated ordered samples across seeds. Timing covers synchronized reconstruction with the images already on the GPU. For each process and resolution it excludes the first input from both sides. Speedup uses the two total times on this common set. Image decoding, model loading and scoring are outside the timer.

### Earlier four-iteration comparison

```bash
python -m benchmarks.sweep --count
for job in $(seq 0 65)
do
  python -m benchmarks.sweep --index "$job" --output runs/full \
    --checkpoint "$CKPT" --data-root "$DATA" --steps 4 --workers 2
done
python -m benchmarks.report runs/full runs/mapanything.json
```

The 66 jobs can run independently. For the reference run the first wave used the uncached loader. Subsequent processes reused deterministic ETH3D frame decodes per worker. The cached and direct loader paths produced identical tensors on two four-view and two 32-view office samples. Use `python -m benchmarks.evaluate` directly to bypass the cache.

The adapter supplies unnormalized RGB to LoopMap. The upstream code handles valid masks, point-cloud scale normalization, depth, pose AUC, ATE and ray scoring. The metric-scale column is omitted because LoopMap outputs have arbitrary scale. Report aggregation pools raw samples per dataset, averages the three datasets equally, then averages the eight view counts equally. The report checks per-set image order, model and scorer hashes, full coverage and agreement with upstream shard summaries. Each process skips its first call at each resolution for timing. Quality uses every set.

## First-call speed by view count

Use the same data release, checkpoint and environments as above. Prepare the inputs once in the MapAnything environment. The measured code uses the [inference implementation](https://github.com/KevinXu02/faster-loopmap/tree/0abfeade09912296d6be49108f35e75a2e01792c/faster_loopmap) and the same checkpoint SHA-256 as the dense evaluation. In these per-pair records, `adaptive` means upstream LoopMap and `fused` means our method. The sampler selects the first 100-view group (offset zero) for each of the 30 ScanNet++ v2 scenes and five TartanAir v2 WB scenes. ETH3D cannot supply 100 distinct views per scene.

```bash
python -m benchmarks.scale_inputs --data-root "$DATA" --output runs/scale-inputs
```

Switch to the inference environment. Use a persistent Triton cache compatible with your GPU and software. Each pair runs on one GPU. The reference run used seven input preparation workers followed by 16 GPU workers. To parallelize either step, specify `--shards N --index i` once per worker for every index from zero through N−1. The commands below also work serially.

```bash
export TRITON_CACHE_DIR="$HOME/.triton/cache"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.scale --input runs/scale-inputs --output runs/scale --checkpoint "$CKPT"
python -m benchmarks.scale_report --source runs/scale --inputs runs/scale-inputs
```

At each of 16, 24, 32, 50, 64, 80 and 100 views, select the indices from `np.rint(np.linspace(0, 99, views))` in order. Upstream adaptive LoopMap and our fused method share the input tensors and a 32-iteration limit. Each method goes first on 17 or 18 of the 35 scenes at each size. With 16 workers the order stays constant within each worker. The driver launches a new process per timed reconstruction. On a cache miss, a separate process seeds the cache and the timed process must then record both kernel hits. There are no model warmup calls within timed processes.

The first timer runs from CPU RGB with weights loaded through synchronized GPU cameras, depth and world points. The second adds process launch, imports and model loading. Both exclude loading RGB files, saving predictions, scoring and rendering. We do not flush filesystem caches. Each method runs once per matched input. The report checks scene coverage, image order, exact RGB hashes against the prepared inputs, devices, timers and cache events before writing [the summary](../results/scale.json), [individual pairs](../results/scale-pairs.json) and the website data. Use a fresh directory when changing the checkpoint or code, since the driver skips completed pairs.

The curve divides the mean LoopMap time by our mean time within each size. The additional `all_pairs` field sums seconds across sizes before dividing, so longer inputs carry more weight. The secondary per-scene quality fields use [local pose and depth diagnostics](metrics.py) with a single camera-derived scale. For MapAnything quality numbers, use the separate experiments with the upstream scorer.

## Method comparisons at 64 views

Use the prepared inputs from [the first-call sweep](#first-call-speed-by-view-count) and keep its `results/scale-pairs.json`. Run one scene per index. Each launches 24 separate processes in a seeded random order on one H200. The full set of 35 indices gives 840 first calls. The timing starts from RGB in CPU memory with the model loaded and ends after reconstruction and GPU synchronization.

```bash
set -e
for i in {0..34}; do
  python -m benchmarks.components --input runs/scale-inputs \
    --output runs/components --checkpoint "$CKPT" --index "$i"
done
python -m benchmarks.components_report --source runs/components \
  --output results/components.json
```

Indices may run in parallel. The report checks the image hashes and the two reference outputs against the original sweep. The local scores use camera AUC@3 and mean relative depth error after scaling by camera centers. Each scene has equal weight. Each method table divides the mean first-row time by the mean for each alternative.

The [independent MapAnything test](GATE.md) draws 64 views directly and uses the released dense evaluator. The [comparison film and inspector](teaser/README.md) require separate per-iteration captures. Regenerate `web/article-data.js` with `python -m web.article` after all reports are ready.

## Camera transfer and hard cases

The transfer check uses the first two seeds per scene. The hard diagnostic uses four seeds for each of three scenes chosen from an earlier low-AUC screen. These are overlapping benchmark data. Treat the two tables as separate diagnostics.

```bash
camera_run() {
  local dest="$1" views="$2" count="$3" label="$4" workers="$5"
  shift 5
  python -m benchmarks.ensemble_eval --checkpoint "$CKPT" --data-root "$DATA" \
    --output "$dest/$label" --views "$views" --sets-per-scene "$count" \
    --workers "$workers" --steps "${label##*-}" --method "${label%-*}" "$@"
}
for label in adaptive-32 last-5 all-5 last-8 all-8 last3-8 stable-8 adaptive-stable-32 adaptive-fused-32
do
  camera_run runs/transfer 16 2 "$label" 4
done
python -m benchmarks.ensemble_report runs/transfer runs/camera-transfer.json \
  --extra adaptive-stable-32 adaptive-fused-32

hard=(scannetppv2/725b8f0cba tav2_wb/OldScandinavia tav2_wb/Supermarket)
for label in adaptive-32 last-8 all-8 last3-8 stable-8 last-32 all-32 last3-32 stable-32
do
  camera_run runs/camwai 64 4 "$label" 2 --scenes "${hard[@]}"
done
python -m benchmarks.ensemble_report runs/camwai runs/camera-hard.json --hard
for index in 0 1 2
do
  for label in adaptive-stable-32 adaptive-fused-32
  do
    camera_run "runs/ext/$index" 64 4 "$label" 2 --scenes "${hard[$index]}"
  done
done
python -m benchmarks.hard_report runs/camwai runs/ext runs/camera-adaptive.json
```

Here `last` is the original fixed-iteration model. `adaptive` uses its default latent cutoff. Both adaptive ensemble variants use only a stable suffix. The fused one enables dense Triton operators. The final sharded comparison skips the first call in each scene for all three methods, leaving nine timed calls. The original hard comparison skips the first call of each resolution, leaving ten. Both score all twelve groups. Fixed-policy measurements correspond to commit `86f55c0`. The later optional adaptive path changes the ensemble file hash.

## SMERF and Hypersim

Use the undistorted [SMERF captures](https://smerf-3d.github.io/#data), with `$CAPTURES/berlin` and `$CAPTURES/nyc` each containing `sparse/0` and `images`. The [selection manifest](rooms.json) gives registered COLMAP image IDs in evaluation order and edges for the two chain diagnostics. The references are SfM on the observed images. Sparse depth uses a z-buffer at tracked pixels. The test does not measure generalization to unseen views.

```bash
python -m benchmarks.rooms --root "$CAPTURES" --room study --views 96 \
  --checkpoint "$CKPT" --output runs/study.jsonl
python -m benchmarks.rooms --root "$CAPTURES" --room living_room --views 369 \
  --checkpoint "$CKPT" --cap 4 --output runs/long.jsonl
```

With no cap the runner measures camera averaging. Use 96 views for each Berlin room, 64 for NYC rooms and 128 for chains. A cap selects the sparse comparison. Use 4 for the three long rooms and 8 or 32 for both chains. The three Hypersim test sequences use 64 views. They require processed `<scene>/cam_00` directories with ordered frame IDs in `meta.json`, rectified `NNNNNN_rgb.png`, optical-axis `NNNNNN_depth.npy` and `NNNNNN_cam.npz` containing OpenCV camera-to-world `pose` and `intrinsics`. The loader filters invalid rotations before sampling. The raw Hypersim release needs preprocessing.

Local room AUC is the exact integral of the accuracy CDF for the worse of relative rotation and signed translation-direction errors across ordered noncoincident pairs. One camera-derived similarity scale is applied to depths for the entire sequence. MapAnything uses its own pose scorer and normalizes depth with the point cloud. Scores across protocols should be read separately.

## Local TDX-style camera diagnostic

```bash
for city in berlin nyc
do
  python -m benchmarks.select "$CAPTURES/$city" "runs/$city.json"
  python -m benchmarks.trajectory --capture "$CAPTURES/$city" \
    --manifest "runs/$city.json" --checkpoint "$CKPT" \
    --output "runs/trajectory/$city"
done
python -m benchmarks.analyze runs/trajectory runs/analysis.json
```

The seven traversal, density and extent combinations and two orders follow the design in [LoopMap Appendix L](https://arxiv.org/html/2612.10865v1#A12). The candidate search, voxel and near-duplicate scales in SfM units, graph weights and ordering are local choices. Ordered sequences are deduplicated before the primary average. The export also retains the profile-weighted summary. These sets are correlated subsets of just two captures. Do not interpret win counts as independent trials.

Use graph radius ≥7 to define the hard subset. Keep only rotation error for pairs closer than the median camera radius times tan(0.5°). The far subset includes ties at the 90th percentile of unweighted hop distance. Camera-only traces contain 32 predictions and 31 latent transitions each. The first transition below 0.2 defines the adaptive endpoint. These traces supply no depth scores or timings.

## Fixed-iteration runtime

```bash
for method in dense head hybrid
do
  python -m benchmarks.runtime --checkpoint "$CKPT" --policy "$method" \
    --frames 1 10 25 50 100 200 300 400 500
done
```

This uses the [upstream synthetic timing harness](https://github.com/facebookresearch/loopmap/blob/c9000a8307def5920f118fdb3dc70438f164d3f6/docs/benchmarks.md) with four iterations at 624 × 416. It disables early stopping and intermediate camera probes. Shape-specific cold-start costs can dominate short sequences.

## Reproduce the early-exit check

Reuse the `hard` scene array above. Keep the existing camera runs so the report can test for repeated ordered inputs. The 64-view runs are sharded by scene, with one timing warmup per scene and method. The 16-view runs use one timing warmup per resolution.

```bash
for method in adaptive adaptive-stable stable adaptive-gate
do
  steps=32
  if [ "$method" = stable ]; then steps=8; fi
  python -m benchmarks.ensemble_eval --checkpoint "$CKPT" --data-root "$DATA" \
    --output "runs/gate/transfer/$method" --views 16 --sets-per-scene 2 \
    --seed-offset 2 --steps "$steps" --method "$method" --workers 4
  for index in 0 1 2
  do
    python -m benchmarks.ensemble_eval --checkpoint "$CKPT" --data-root "$DATA" \
      --output "runs/gate/hard/$index/$method" --views 64 --sets-per-scene 4 \
      --seed-offset 4 --steps "$steps" --method "$method" --workers 2 \
      --scenes "${hard[$index]}"
  done
done
python -m benchmarks.exit_report runs/gate runs/early-exit.json --previous runs
python -m benchmarks.replay runs/trajectory runs/analysis.json runs/replay.json
```

The optional `--previous` argument points to a directory with earlier `transfer/adaptive-32/sets.jsonl` and `camwai/adaptive-32/sets.jsonl` files. Use the latter directory name for the 64-view baseline if checking overlap. The new run hashes include support for sampler offsets. The evaluator checks matching images and residual histories within the comparison.

## Browser tables

Open `web/index.html` locally. The page reads a static JavaScript payload. No server, model or raw images are needed. The paper tab uses AUC@5 results and split counts from [LoopMap Tables 15 and 26–49](https://arxiv.org/html/2612.10865v1#A16), excluding the extra tier breakdown. The rest of the page uses the local runs.

To rebuild the payload, retain the raw per-scene exports and timing logs. Use `runs/camwai` for the first hard camera sweep, `runs/transfer` for the first 16-view sweep and `runs/full` for the main sweep. Run `python -m web.export runs` after generating the gate, trajectory, combined and `oneshot` reports. The tests check all seven MapAnything metrics against the pooled result files and verify that the scene averages recover each dataset result.


## Checking the feature change limit

The [camera replay](../results/guard-ablation.json) uses the saved SMERF camera traces and `runs/replay.json`. Add `--gallery` when the [four 3D reconstructions](teaser/GALLERY.md) are available. For the [64-view evaluation](../results/guard-transfer.json), first prepare the original `oneshot` shards using the [transfer commands](GATE.md). Run the six new shards in the same MapAnything environment. These checks compare accuracy and exit decisions. Input and output hashes are outside any performance comparison.

```bash
python -m benchmarks.guard_ablation runs results/guard-ablation.json --gallery
for i in $(seq 0 5)
do
  python -m benchmarks.guard_transfer run --index "$i" --checkpoint "$CKPT" \
    --data-root "$DATA" --output runs/guard-transfer
done
python -m benchmarks.guard_transfer report
```

## Combined policies and paired ablation

The original combined measurements are pinned to commit `c535fe1`. Our method uses the current code, including the new shape-independent cache key for the fused Q/K kernel. To regenerate the four-policy study and the comparison with our method, reuse the `hard` scene array defined above. Run the first four methods at the original commit if matching its code hash is required. For the `oneshot` study and reporting, use the current checkout.

```bash
for pair in avgtest/adaptive avgtest/adaptive-gate avgtest/adaptive-gate-last stack/stack oneeval/adaptive oneeval/oneshot
do
  method=${pair#*/}
  run="runs/${pair%/*}"
  module=benchmarks.ensemble_eval
  case "$method" in stack|oneshot) module=benchmarks.stack_eval ;; esac
  opts=(--checkpoint "$CKPT" --data-root "$DATA" --steps 32 --method "$method")
  python -m "$module" "${opts[@]}" --output "$run/transfer/$method" \
    --views 16 --sets-per-scene 2 --seed-offset 2 --workers 4
  for i in 0 1 2
  do
    python -m "$module" "${opts[@]}" --output "$run/hard/$i/$method" \
      --views 64 --sets-per-scene 4 --seed-offset 4 --workers 2 --scenes "${hard[$i]}"
  done
done
python -m benchmarks.ablation runs results/ablation.json --previous runs/gate
python -m benchmarks.ablation runs results/oneshot.json --previous runs/avgtest --oneshot
python -m benchmarks.stack_long run --checkpoint "$CKPT" --root "$CAPTURES" --directory runs/stacklong
python -m benchmarks.stack_long report runs/stacklong results/stack-long.json
```

Use one GPU per process. The reports check all ordered image IDs, seed offsets, scene counts, checkpoint and source fingerprints. The stable and last-only camera policies must have identical stopping decisions and residual histories. The optional `--previous` comparison checks the original camera gate or the original upstream baseline respectively. The timing excludes each worker's first call per resolution. All 108 groups contribute to accuracy. Ninety-four 16-view and nine 64-view groups contribute to time. Only raw scores from the same dataset are averaged in the website tables.

## Fresh processes and film

Follow the [film instructions](teaser/README.md) to generate the three 8-bit RGB arrays in `runs/teaser-oneshot` or an equivalent directory. The film inputs are the full room selections. The first-call experiments also take 16, 32 and 64 evenly spaced indices from the 96-view Berlin study.

```bash
for pair in "study 16" "study 32" "study 64" "study 96" "nyc_living_room 64" "ai_031_008 64"
do
  read -r scene views <<< "$pair"
  opts=(--scene "$scene" --views "$views" --checkpoint "$CKPT" --input runs/teaser-oneshot)
  python -m benchmarks.startup launch "${opts[@]}" --output runs/startup
  python -m benchmarks.startup launch "${opts[@]}" --oneshot --output runs/startupfast
  dataset="$SMERF"
  if [ "$scene" = ai_031_008 ]; then dataset="$HYPERSIM"; fi
  python -m benchmarks.startup_quality --root "$dataset" --checkpoint "$CKPT" \
    --trial "runs/startupfast/$scene-$views.json" --output runs/roomquality
done
python -m benchmarks.startup report --directory runs/startup --output results/startup.json
python -m benchmarks.startup report --directory runs/startupfast --output results/oneshot-startup.json
python -m benchmarks.startup_quality --collect runs/roomquality --output results/oneshot-quality.json
python -m web.export runs
python -m web.article
python -m web.orbit runs/teaser-oneshot/study
```

For each input, use the same H200 for every method. One fresh process creates the cache. A second process uses a different number of images and a cropped resolution, followed by three rotated orders of the baseline, native stack and fused stack in separate processes. No method gets a model warmup. Triton's compilation listener counts kernel hits and misses. The report rejects any misses after the initial call or changes to the predicted poses, intrinsics or depth between repetitions. The cache check covers the fused normalization and position kernel in the combined paths. It does not cover other kernels in the independent Hybrid preset.

The inference timer starts with RGB in CPU memory after loading the model and ends after CUDA synchronization. The total also includes Python startup, imports and loading weights, while excluding input file I/O and output serialization. A fresh interpreter does not imply a cold filesystem or a newly downloaded checkpoint. No measurements in the film include rendering. The first-call chart starts at 16 images. The full benchmark also includes the smaller input sizes in its combined score. The original paper's mixed-size reference tables are labeled separately.

## Inspect actual attention

[Interactive figure](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site/blog.html#attention) · [Recorded metadata](../results/attention.json) · [Fixed image indices](attention_views.json)

Use the original input references produced by the [film commands](teaser/README.md). Each scene directory in the source needs a `reference.npz` with the RGB images. The probes run unmodified LoopMap for eight iterations. They capture the inputs to global attention in layer 15 (zero-based) and recompute probabilities in FP32. The reference run used a single H200.

```bash
python -m benchmarks.attention_capture \
  --manifest benchmarks/attention_views.json --checkpoint "$CKPT" \
  --source runs/teaser-oneshot --output runs/attention
python -m web.attention runs/attention
```

The panels follow [Figures 3 and 4 of Block-Sparse Global Attention](https://arxiv.org/html/2509.07120v2). Every softmax spans the 16 images including camera and register tokens. The mean view averages probabilities over the 16 heads after normalization. The photo overlay shows the weights in image two for a selected tile in image one. Its colors scale to the local maximum. Its numeric share uses the total weight over all 16 images, before any visualization transform. Readouts use the floating-point measurements independently of color quantization.

The matrix takes a maximum over each pair of token groups. One image is represented by a camera bin, a register bin and consecutive groups of 16 patches. Color follows a fixed log scale, clipped below 2⁻¹⁸. For the concentration statistic we separately concatenate image patches in raster order, omit all special tokens and group consecutive patches into blocks of 128. The strongest fifth rounded up is measured as a fraction of total patch weight. The accelerator chooses heads from a separate calibration. It samples within photos for the broad heads and retains full attention for protected heads.

## Head and view transfer

Both probes observe four full iterations of dense LoopMap with adaptive stopping disabled. They measure attention concentration and coverage. Use the paired reconstruction benchmarks above for speed and accuracy.

### Prepare the inputs

Reuse `runs/scale-inputs` from [the view-count sweep](#first-call-speed-by-view-count), or run the first command in the MapAnything environment. Set `SPATIAL` to the extracted SpatialVID-HQ root containing `data/train/SpatialVID_HQ_metadata.csv` and `videos/`. Use the same `DATA`, `CKPT` and `CAPTURES` as above.

```bash
python -m benchmarks.scale_inputs --data-root "$DATA" --output runs/scale-inputs
```

Switch to the inference environment with the `smerf` extra installed. Keep the generated manifest with the inputs. The preparation and view-probe scripts reuse existing files, so start with fresh output directories when changing the inputs, checkpoint or code.

```bash
mkdir -p runs results
extra=(--spatial "$SPATIAL" --eth "$DATA/eth3d" \
       --manifest runs/head-manifest.json --output runs/head-inputs)
python -m benchmarks.head_inputs "${extra[@]}" --plan
python -m benchmarks.head_inputs "${extra[@]}"
```

The **83 shared scenes** comprise 30 ScanNet++ v2 scenes and five TartanAir v2 WB scenes with 100 images each, plus 48 SpatialVID-HQ clips. The [selection script](head_inputs.py) checks every 25th metadata row starting at index zero. It retains 1280 × 720 clips with at least 192 frames, `dynamicRatio` in [0, 0.02] and `moveDist` ≥ 0.5. Seed 424 selects 12 clips each from interiors, urban streets, natural landscapes and waterfronts. Each clip contributes 96 evenly spaced frames resized to 512 × 288. The last three groups form the 36-clip outdoor subset.

The head probe also includes 11 ETH3D scenes with at least 16 PNGs. It sorts images by filename, rotates portraits to landscape and resizes to 512 × 336. Both probes select evenly spaced indices across each prepared sequence, including the endpoints. Sizes from one scene share images.

### Run the probes

```bash
python -m benchmarks.head_transfer run --checkpoint "$CKPT" \
  --berlin-root "$CAPTURES" --views 96 --output runs/head-berlin
python -m benchmarks.head_transfer run --checkpoint "$CKPT" \
  --input runs/scale-inputs --output runs/head-transfer
python -m benchmarks.head_transfer run --checkpoint "$CKPT" \
  --input runs/head-inputs --output runs/head-extra
python -m benchmarks.head_transfer_report --source runs/head-transfer runs/head-extra \
  --berlin runs/head-berlin/berlin-living_room-96.json --output results/head-transfer.json

python -m benchmarks.view_transfer --checkpoint "$CKPT" \
  --input runs/head-inputs runs/scale-inputs --output runs/view-transfer
python -m benchmarks.view_transfer_report --source runs/view-transfer \
  --heads results/head-transfer.json --output results/view-transfer.json
```

The commands run serially. To distribute either probe over input files, add `--shards N --index i` for each index from 0 to N−1. Run Berlin once and wait for all shards before reporting. The optional `--original` argument to `head_transfer_report` takes the original Berlin calibration JSONL for a per-iteration numerical comparison.

**Head concentration.** The 96-view Berlin living room must reproduce the fixed mask of 55 heads. Berlin is excluded from transfer averages. For each of 19 global blocks and 16 heads, sample four stratified patch queries per view with seed 424, reusing their positions across blocks and iterations. Compute the full softmax, then remove special keys and group the remaining patch keys in frame order into contiguous blocks of 128. A block can span views. For each query, rank blocks by attention mass and retain the top 20% rounded up. Divide the mean retained patch mass by the mean total patch mass across queries and iterations. A score strictly above 0.65 selects a head for comparison with the fixed mask.

The [head report](../results/head-transfer.json) contains 332 shared inputs at 16, 32, 64 and 96 views, plus 18 ETH3D inputs (11 at 16, six at 32 and one at 64). Precision divides the overlap by 55. Recall divides it by the number selected on that input.

**View coverage.** At 64 and 96 views, each iteration computes cosine similarity between view descriptors from the mean patch keys of global block zero. Compare three sets of 25 views. The first uses farthest-first sampling from view zero. The second replaces the last selection with the query view if absent. The third includes the query view and its 24 closest neighbors.

For two patch queries per view, sum the attention on **all keys** of the selected views, including camera and register keys. Average over queries, 16 heads, global blocks 11, 12, 13, 15 and 16 (zero-based), and four iterations. The [view report](../results/view-transfer.json) matches all 166 RGB hashes to the head probe, weights scenes equally within each view count and expresses coverage in percent and paired differences in percentage points.
