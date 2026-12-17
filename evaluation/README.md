# Verifying Faster LoopMap

**All v0.4 speedups are relative to [LoopMap’s official accelerated version (Balanced)](https://github.com/facebookresearch/loopmap/tree/08f4522114d45e253822280084aba8336fad9a29#acceleration--memory-presets).** On our RTX PRO 6000, the official `accelerate="auto"` setting selects `balanced`, with fused Triton kernels, INT8 trunk weights and ASAP3R above 53,248 tokens. Each pair uses the same GPU, checkpoint, images and preprocessing.

Recompute the results with the Python standard library from the paired records for [MapAnything](results/balanced.csv), [ScanNet++](results/long_scannet.csv) and [TartanAir](results/long_tartanair.csv). The script checks inputs, timing exclusions and scene coverage and then verifies the [archived v0.3 results](https://github.com/KevinXu02/faster-loopmap/tree/76d13716f24c3255391ce4340da884b9fc5036fe/evaluation) separately.

```bash
python evaluation/audit.py
```

## MapAnything at 8–64 views

Each cell reads **Accelerated LoopMap → Faster LoopMap**. Speedup divides the total paired inference times. The median per-input speedup was **1.24×**.

| Group | Seconds ↓ | Speedup ↑ | AUC@5 ↑ | Depth % ↓ | Points % ↓ | Peak GiB ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **All** | 4.837 → 2.254 | 2.15× | 94.946 → 94.981 | 2.794 → 2.784 | 4.478 → 4.391 | 5.85 → 5.85 |
| ETH3D | 2.503 → 1.318 | 1.90× | 94.581 → 94.603 | 0.796 → 0.790 | 1.055 → 1.047 | 4.48 → 4.48 |
| ScanNet++ v2 | 5.102 → 2.109 | 2.42× | 97.533 → 97.620 | 2.823 → 2.820 | 2.281 → 2.278 | 4.48 → 4.48 |
| TartanAir v2 WB | 9.323 → 5.716 | 1.63× | 92.723 → 92.721 | 4.762 → 4.743 | 10.099 → 9.849 | 5.85 → 5.85 |
| 8 views | 0.380 → 0.270 | 1.41× | 93.901 → 93.944 | 3.261 → 3.258 | 3.988 → 3.987 | 3.18 → 3.18 |
| 16 views | 1.119 → 0.745 | 1.50× | 94.285 → 94.301 | 2.973 → 2.979 | 6.340 → 6.340 | 3.55 → 3.55 |
| 24 views | 2.377 → 1.505 | 1.58× | 94.780 → 94.819 | 2.957 → 2.959 | 5.092 → 5.097 | 3.90 → 3.90 |
| 32 views | 4.069 → 1.907 | 2.13× | 95.241 → 95.249 | 2.636 → 2.683 | 3.467 → 3.428 | 4.25 → 4.25 |
| 50 views | 9.204 → 3.903 | 2.36× | 95.620 → 95.751 | 2.367 → 2.301 | 3.765 → 3.213 | 5.03 → 5.03 |
| 64 views | 12.259 → 5.357 | 2.29× | 95.847 → 95.824 | 2.568 → 2.526 | 4.219 → 4.282 | 5.85 → 5.85 |
| Balanced used 32 iterations | 11.135 → 4.471 | 2.49× | 93.552 → 93.609 | 3.683 → 3.663 | 7.073 → 6.967 | 5.85 → 5.85 |

**Scope.** We used 13 ETH3D, 30 ScanNet++ v2 and five TartanAir v2 WB scenes. Each view count has ten draws per scene at epoch 0. We kept repeated views. The 64-view sets are supplemental draws at that size. We selected the 24-view cutoff on these scenes before rerunning the public implementation. This is a repeat evaluation on the same inputs.

**Quality.** All 2,880 draws count. Camera accuracy uses AUC@5. Depth and 3D point errors use AbsRel in percent. Overall quality gives the 18 dataset and size combinations equal weight. Relative to Balanced, 1 input lost more than five AUC points, 2 increased depth error by more than one percentage point and 5 increased point error by more than one point.

The largest camera drop occurred on a 64-view OldScandinavia draw (92.87 → 85.35 AUC@5). Both runs kept ASAP3R and used 32 iterations. The largest depth regression was on a 32-view Supermarket draw (31.04% → 40.13%).

**Timing.** Both methods use at most 32 adaptive iterations, averaging 15.11 → 9.35 iterations. Each runs in its own process. We synchronize CUDA around the call from GPU RGB to cameras, depth and points. The first call per method, shard and image shape is excluded, leaving 2,781 timed pairs. Imports, weight loading, image decoding and scoring are excluded. This measures warm calls. The original [H200 first-call study](https://github.com/KevinXu02/faster-loopmap/tree/76d13716f24c3255391ce4340da884b9fc5036fe/evaluation) used an earlier baseline.

**Memory.** Peak GiB is an inference estimate. Add resident weights and RGB to the increase in peak PyTorch allocation during the call. Including the ground truth and other live evaluator tensors, maximum allocated memory was 7.46 → 7.46 GiB. Both measures include first calls and exclude allocator reservations and allocations outside PyTorch.

## Long sequences

Both tables compare **Accelerated LoopMap (Balanced) → Faster LoopMap** with ASAP3R active in the official baseline. Across all 104 pairs at 100, 128 and 256 views, total inference time fell by a factor of **1.53×**. This pools 90 ScanNet++ pairs and 14 TartanAir pairs.

### ScanNet++ v2

**On ScanNet++ v2, the prototype ran 1.11× faster even when both methods ran all 32 iterations.** Camera AUC@3 improved on all 35 of those inputs. The prototype kept ASAP3R in the nine global layers with focused heads. In the other ten it drew one stratified patch sample per layer, reused the positions across iterations and weighted each sampled patch by the number of patches it represented.

| Views | Seconds ↓ | Speedup ↑ | Mean iterations | AUC@3 ↑ | Depth % ↓ | Peak GiB ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 100 | 13.45 → 7.95 | 1.69× | 24.7 → 15.9 | 88.84 → 89.17 | 2.355 → 2.354 | 5.96 → 5.94 |
| 128 | 17.92 → 10.20 | 1.76× | 25.0 → 15.7 | 89.15 → 89.56 | 2.437 → 2.431 | 7.03 → 7.00 |
| 256 | 38.91 → 24.59 | 1.58× | 25.2 → 17.7 | 89.39 → 90.01 | 2.501 → 2.505 | 12.12 → 12.15 |
| **All** | **23.43 → 14.25** | **1.64×** | **25.0 → 16.4** | **89.13 → 89.58** | **2.431 → 2.430** | **12.12 → 12.15** |

**What the speedup includes.** The prototype combined layer selection with camera stopping and stable averaging. Across the 50 pairs with equal iteration counts, it ran **1.11× faster**. That comparison still includes differences in camera decoding. Overall, 89 of 90 inputs ran faster. The largest AUC@3 drop was 1.29 points and the largest increase in depth AbsRel was 0.135 percentage points.

### TartanAir v2 WB

Both methods ran 32 iterations on **12 of 14 inputs**. On those inputs, the prototype was **1.12× faster**. All five scenes had enough frames for 100 and 128 views. DesertGasStation has only 226 frames, leaving four scenes at 256 views.

| Views | Seconds ↓ | Speedup ↑ | Mean iterations | AUC@3 ↑ | Depth % ↓ | Peak GiB ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 100 | 27.35 → 20.47 | 1.34× | 32.0 → 26.8 | 86.06 → 85.93 | 2.723 → 2.857 | 7.96 → 7.92 |
| 128 | 36.35 → 26.69 | 1.36× | 32.0 → 26.8 | 85.73 → 86.34 | 3.416 → 3.466 | 9.68 → 9.63 |
| 256 | 73.25 → 66.22 | 1.11× | 32.0 → 32.0 | 85.01 → 85.47 | 2.994 → 3.041 | 17.20 → 17.41 |
| **All** | 43.68 → 35.77 | 1.22× | 32.0 → 28.3 | 85.64 → 85.95 | 3.048 → 3.127 | 17.20 → 17.41 |

OldScandinavia at 128 views had the largest regressions in both metrics. AUC@3 fell by 1.21 points and depth AbsRel rose by 0.675 percentage points.

### Protocol for both long-sequence sweeps

Both sweeps used the same pre-integration prototype. We ran one draw per scene and size with distinct frames at 512 × 336 for ScanNet++ and 512 × 512 for TartanAir. Both methods shared the GPU and checkpoint with two warmup iterations per shape and method. We timed synchronized inference from GPU images to cameras, depth and points. Peak memory includes weights and inputs. The [diagnostic metrics](metrics.py) use signed relative camera errors in both directions and a single depth scale fitted to camera centers. This sweep is separate from the MapAnything AUC@5 table above.

## Reproduce the MapAnything benchmark

Install [MapAnything](https://github.com/facebookresearch/map-anything) in editable mode so the script can load its configs and scorer. Unpack the [benchmark archives](https://huggingface.co/datasets/facebook/map-anything-benchmarking/tree/4e93cd6969ccf2a8836c2d256df5aaf2ffa91936) under `DATA`, preserving the [manifest](manifest.json) layout, for example `$DATA/scannetppv2/062e5a23a6/scene_meta.json`.

```bash
git clone https://github.com/facebookresearch/map-anything.git ../map-anything
git -C ../map-anything checkout b9e220cd778b8559e8a868a553bc6890e684ae94
python -m pip install -e ../map-anything
export OPENCV_IO_ENABLE_OPENEXR=1
export DATA=/path/to/unpacked-benchmark
```

The [dense N-view scorer](https://github.com/facebookresearch/map-anything/blob/b9e220cd778b8559e8a868a553bc6890e684ae94/benchmarking/dense_n_view/benchmark.py) handles alignment and evaluation. The adapter uses the VGGT-Ω sampling and crop settings at batch size 1. Only RGB goes to the model. Set `CKPT` to the local LoopMap checkpoint.

```bash
python evaluation/map_eval.py score --data-root "$DATA" \
  --dataset scannetppv2 --scene 062e5a23a6 --views 32 --draws 1 \
  --checkpoint "$CKPT" --output runs/map-check
```

For all 18 groups, omit `--scene` and `--draws` and run each combination of `eth3d`, `scannetppv2`, `tav2_wb` and 8, 16, 24, 32, 50, 64 views in a fresh output directory. The script writes paired scores, input hashes and timing diagnostics to `pairs.json`. This one-process check shares the weights. The published timing sweep split each size across 4, 6, 8, 12, 16 and 24 shards respectively and alternated which process ran first. See the CSV for exact assignments.

## Test your own photos

Follow the [installation instructions](../README.md#install) and set `CKPT` to the downloaded LoopMap checkpoint. Use one visible GPU and a folder of at least 64 overlapping photos.

```bash
export CKPT=/path/to/model.safetensors
python evaluation/validate.py --input frames/ --views 64 \
  --checkpoint "$CKPT" --output runs/check.json
```

The script selects evenly spaced photos in filename order, runs both methods and checks the GPU, software versions, RGB hash and finite outputs. It records the checkpoint SHA-256, runtime, iterations, allocated and reserved memory. Use a new output path for each test.

- By default the first call includes any compilation. Add `--cached` to require cached Triton kernels. On a cache miss the script saves the first measurement as `compile_call` and checks for cache hits in a fresh process. We tested PyTorch 2.11.0+cu128 and Triton 3.6.0.
- Add `--fixed` for exactly 16 iterations. Use `--faster-first` to reverse the order when repeating comparisons.
- Photo folders have no ground truth. Prepared benchmark inputs also report [diagnostic metrics](metrics.py). AUC@3 uses the larger of relative rotation and signed translation-direction errors. Depth uses one scale fitted to camera centers. Use the scorer above for the MapAnything metrics.
