# Verifying Faster LoopMap

**The 2.38× figure measures total inference time across 245 paired inputs.** The median input ran 1.87× faster. A separate check of the public API on six inputs gave 2.16× overall, with one slowdown.

Run this from the repository root to recompute the tables from the [paired records](results). It uses only the Python standard library. It checks scene coverage, duplicate pairs, warmup exclusions and agreement between the archived results and the public API checks.

```bash
python evaluation/audit.py
```

## Time and peak GPU memory

Each cell reads **LoopMap → Faster LoopMap**. Time and iteration counts are means. Peak memory is the largest PyTorch allocation peak across the inputs in that row.

| GPU and test | Pairs | Iterations | Seconds ↓ | Speedup ↑ | Peak GiB ↓ |
|---|---:|---:|---:|---:|---:|
| H200 · [original sweep](results/first_call.csv), 16–100 views | 245 | 24.0 → 15.6 | 17.82 → 7.49 | **2.38×** | Unrecorded |
| H200 · [public API check](results/release), 16/64/100 views | 6 | 23.5 → 14.7 | 34.03 → 15.79 | **2.16×** | 12.72 → 11.35 |
| RTX PRO 6000 · [64 views](results/rtx64.csv), fixed | 35 | 16 → 16 | 15.89 → 8.62 | **1.84×** | 9.67 → 8.79 |
| RTX PRO 6000 · [64 views](results/rtx64.csv), adaptive | 35 | 24.7 → 18.6 | 25.01 → 10.16 | **2.46×** | 9.67 → 8.79 |

**How much comes from early stopping?** On the same 35 inputs, holding both models to 16 iterations still gave 1.84×. Allowing each model to stop independently within 32 iterations raised that to 2.46×. All other rows also use adaptive stopping.

**Timing boundary.** Each method runs in a fresh process with weights loaded and Triton kernels cached on disk. We synchronize CUDA around the first reconstruction, from CPU RGB tensors through camera, depth and 3D point predictions. Imports, model loading, image decoding, scoring and export are excluded. Speedup divides total LoopMap seconds by total Faster LoopMap seconds, so longer runs carry more weight.

**Memory boundary.** We reset peak statistics after loading the checkpoint. `torch.cuda.max_memory_allocated()` includes live weights and excludes unused allocator reservations and allocations outside PyTorch. The H200 public API checks also record reserved memory, which peaked at 17.84 → 16.84 GiB. Both 16-view inputs increased allocated memory by less than 1 MiB.

**Scope.** The [original benchmark](https://github.com/KevinXu02/faster-loopmap/tree/b792557310ba8a27743e31546fdfd61beaf449c4/benchmarks) predates the current API. It used 30 ScanNet++ v2 and five TartanAir v2 WB scenes at 16, 24, 32, 50, 64, 80 and 100 views. It did not log checkpoint hashes per pair. We reran the alphabetically first scene of each dataset at three sizes with [the public release](https://github.com/KevinXu02/faster-loopmap/tree/7a900c7e20605c78542a853234143025a11f1f49) and [upstream LoopMap](https://github.com/facebookresearch/loopmap/tree/c9000a8307def5920f118fdb3dc70438f164d3f6). RGB hashes, iteration counts and diagnostic scores matched the original six pairs. Timings varied. The [64-view ScanNet++ example](results/release/scannetppv2-062e5a23a6-64.json) took 7.43 → 8.85 s.

## Reconstruction quality

The [MapAnything results](results/mapanything.csv) cover 48 scenes at 16, 24, 32, 50 and 100 views, with ten draws per scene and view count. We average each dataset and view count separately, then give all 15 groups equal weight. All 2,400 pairs count, including 370 draws with repeated views.

| Dataset | Camera AUC@5 ↑ | Depth AbsRel % ↓ | 3D point AbsRel % ↓ |
|---|---:|---:|---:|
| ETH3D | 94.51 → 94.51 | 0.76 → 0.76 | 0.98 → 0.98 |
| ScanNet++ v2 | 97.72 → 97.77 | 2.77 → 2.77 | 2.20 → 2.20 |
| TartanAir v2 WB | 93.58 → 93.68 | 4.76 → 4.39 | 10.27 → 9.19 |
| **Mean** | **95.27 → 95.32** | **2.76 → 2.64** | **4.48 → 4.12** |

**Quality varies by input.** TartanAir accounts for most of the average improvement. Point error increased on 1,216 pairs. Across all pairs, 2,187 changed by at most 0.1 percentage point in either direction. At 100 views, mean point error rose from 3.16% to 3.33%.

The archived MapAnything timings use GPU-resident inputs in a running process. Excluding the first pair per view count, shard and image shape leaves 2,290 timed pairs at 9.59 → 3.64 s on H200. The first-call table above uses a separate timing protocol.

## Test your own photos

Follow the [installation instructions](../README.md#install) and set `CKPT` to the downloaded LoopMap checkpoint. Use one visible GPU and a folder of at least 64 overlapping photos.

```bash
export CKPT=/path/to/model.safetensors
python evaluation/validate.py --input frames/ --views 64 \
  --checkpoint "$CKPT" --output runs/check.json
```

The script selects evenly spaced photos in filename order, runs both methods and checks the GPU, software versions, RGB hash and finite outputs. It records the checkpoint SHA-256, runtime, iterations, allocated and reserved memory. Use a new output path for each test.

- By default the first call includes any compilation. Add `--cached` to reproduce the table. On a cache miss the script saves the first measurement as `compile_call` and checks for cache hits in a fresh process. We tested PyTorch 2.11.0+cu128 and Triton 3.6.0.
- Add `--fixed` for exactly 16 iterations. Use `--faster-first` to reverse the order when repeating comparisons.
- Photo folders have no ground truth. Prepared benchmark inputs also report [diagnostic metrics](metrics.py). AUC@3 uses the larger of relative rotation and signed translation-direction errors. Depth uses one scale fitted to camera centers. On [one 16-view input](results/release/tav2_wb-DesertGasStation-16.json), AUC@3 fell from 86.50 to 81.08. Use the scorer below for the MapAnything metrics.

## Reproduce the benchmark

Install [MapAnything](https://github.com/facebookresearch/map-anything) in editable mode so the script can load its configs and scorer. Unpack the [benchmark archives](https://huggingface.co/datasets/facebook/map-anything-benchmarking/tree/4e93cd6969ccf2a8836c2d256df5aaf2ffa91936) under `DATA`, preserving the [manifest](manifest.json) layout, for example `$DATA/scannetppv2/062e5a23a6/scene_meta.json`.

```bash
git clone https://github.com/facebookresearch/map-anything.git ../map-anything
git -C ../map-anything checkout b9e220cd778b8559e8a868a553bc6890e684ae94
python -m pip install -e ../map-anything
export OPENCV_IO_ENABLE_OPENEXR=1
export DATA=/path/to/unpacked-benchmark
```

**Quality.** This command reproduces the [one-pair check](results/mapanything_check.json). The adapter uses MapAnything's VGGT-Ω sampling and crop settings, epoch 0 and batch size 1. Only RGB goes to the model. The pinned [dense N-view scorer](https://github.com/facebookresearch/map-anything/blob/b9e220cd778b8559e8a868a553bc6890e684ae94/benchmarking/dense_n_view/benchmark.py) handles alignment and scoring. The public API check matched the archived camera, depth and point scores for both methods.

```bash
python evaluation/map_eval.py score --data-root "$DATA" \
  --dataset scannetppv2 --scene 062e5a23a6 --views 16 --draws 1 \
  --checkpoint "$CKPT" --output runs/map-check
```

For all 15 groups, omit `--scene` and `--draws` and run each combination of `eth3d`, `scannetppv2`, `tav2_wb` and 16, 24, 32, 50, 100 views. Give each run a fresh directory. Each writes `pairs.json` with image IDs, RGB hashes and scores for both methods.

**First-call speed.** Here we take evenly spaced subsets of the same 100 distinct images per scene, using draw 0. The quality benchmark draws images separately at each view count. To reproduce one timing pair, run

```bash
python evaluation/map_eval.py prepare --data-root "$DATA" \
  --dataset scannetppv2 --scene 062e5a23a6 --output runs/inputs
python evaluation/validate.py --input runs/inputs/scannetppv2-062e5a23a6.npz \
  --views 64 --cached --faster-first --checkpoint "$CKPT" --output runs/scan64.json
```

For the complete sweep, prepare both `scannetppv2` and `tav2_wb` without `--scene` in separate directories. Use the view counts and method order in [first_call.csv](results/first_call.csv). Compare the RGB hashes before comparing results.
