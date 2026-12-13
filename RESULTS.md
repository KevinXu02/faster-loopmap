# H200 results

These are independent measurements using one NVIDIA H200 per process. [Reproduction instructions](benchmarks/README.md) describe data, splits, timing boundaries and software versions.

The complete sweep below covers the released MapAnything dense N-view benchmark under the VGGT-Ω settings. The subsequent camera-head ablations use subsets. The [LoopMap paper](https://arxiv.org/html/2612.10865v1#A12) uses a separate frozen suite of 194,127 sets across 23 datasets. We could not locate the authors' frozen selections. The local SMERF diagnostic is an approximation only.

## Adaptive LoopMap versus Ours on the complete public benchmark

[Per-scene dashboard](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site/index.html?v=window31#full) · [Matched measurements](results/full.json)

Both methods have a ceiling of 32 iterations. Ours checks the last three camera estimates at each iteration from 5 through 31 and finishes with full attention. The 3,840 pairs cover ten draws per scene at each of eight input sizes. For quality we average within dataset and view count, then weight datasets and sizes equally. Each cell shows LoopMap → Ours with the signed change in points.

| Dataset | AUC@5 ↑ | Depth AbsRel % ↓ | Point AbsRel % ↓ | Warm speedup |
|---|---:|---:|---:|---:|
| ETH3D | 93.39 → 93.41 (+0.026) | 1.08 → 1.09 (+0.007) | 1.42 → 1.43 (+0.005) | 2.12× |
| ScanNet++ v2 | 96.32 → 96.27 (−0.041) | 3.07 → 3.07 (−0.001) | 2.57 → 2.58 (+0.004) | 2.92× |
| TartanAir v2 WB | 90.02 → 90.07 (+0.048) | 5.17 → 4.96 (−0.211) | 9.01 → 8.37 (−0.643) | 2.24× |
| All sizes | 93.24 → 93.25 (+0.011) | 3.11 → 3.04 (−0.068) | 4.34 → 4.12 (−0.211) | 2.60× |
| 16–100 views | 95.27 → 95.32 (+0.052) | 2.76 → 2.64 (−0.124) | 4.48 → 4.12 (−0.359) | 2.64× |

The timing pool covers 3,710 pairs (22,400.33 → 8,607.86 s). At 16–100 views, 2,274 of 2,290 timed pairs finished faster. The timer excludes the first input at each resolution in each process. All inputs count toward quality.

All 370 sets with repeated views came from ETH3D. For each pair we checked ordered image identities, RGB hashes and the released evaluation settings.

At 100 views on TartanAir, mean 3D point error increased by 0.513 percentage points. On one Supermarket input (seed offset 5), it rose from 148.25% to 189.36%. Both reconstructions ran all 32 iterations. All 50 inputs count toward the reported mean.

## Four interactive reconstructions

[Replay in 3D](https://kevinxu02.github.io/blog/faster-loopmap/#gallery) · [All iterations](results/gallery.json) · [Photo sources](benchmarks/teaser/GALLERY.md)

Each row compares the first reconstruction after model loading on the same H200 with the Triton kernels cached. All eight runs used 32 iterations. The changes are Ours minus LoopMap.

| Scene | Photos | LoopMap → Ours (s) | Speedup | Δ AUC@5 | Δ depth AbsRel or route RMSE |
|---|---:|---:|---:|---:|---:|
| KITTI 00 | 1,024 | 794.38 → 426.70 | 1.86× | −0.274 | +0.025 pp depth |
| LaMAR LIN | 512 | 1,047.80 → 505.96 | 2.07× | −0.519 | +4.86 cm route |
| Oxford Spires | 256 | 267.84 → 140.07 | 1.91× | −1.135 | +4.44 cm route |
| SMERF Berlin | 128 | 47.79 → 27.10 | 1.76× | +1.281 | +0.039 pp depth |

The two walks have camera references only. Depth comes from projected laser returns on KITTI and sparse COLMAP observations in Berlin. The gallery uses signed translation directions and continuous pose scores. The display masks sky pixels and depth discontinuities after scoring.

## Replaying the KITTI 00 drive

[Per-iteration clocks and scores](results/gallery.json) · [Protocol](benchmarks/teaser/GALLERY.md)

Both methods used the same 1,024 photos as the [LoopMap viewer](https://facebookresearch.github.io/loopmap/#lc-kitti-1024). Both ran all 32 iterations. An independent replay supplied the intermediate reconstructions, with the same feature changes and terminal prediction hashes as the timed run.

| Method | Time ↓ | Route RMSE ↓ | Pose AUC@5 ↑ | Depth AbsRel ↓ |
|---|---:|---:|---:|---:|
| LoopMap | 794.38 s | 2.381 m | 62.033 | 7.042% |
| Ours | 426.70 s | 2.368 m | 61.759 | 7.067% |

We measure route error in 3D after one similarity alignment per iteration. Depth uses the same scale on pixels with a laser measurement. The [timings and trajectories](results/kitti.json) are shared with the [downloadable film](web/teaser.mp4).

## How often does camera stability help?

At 16–100 views, 86.4% of our reconstructions and 61.6% of LoopMap reconstructions finished before iteration 32. Of the 2,400 inputs, 1,001 requested the final search at iterations 5–8 and 230 at iterations 9–30 due to stable cameras. One more input met the camera rule at 31 and used all 32 iterations.

We matched the 2,400 ordered RGB hashes to the [shorter camera window](https://github.com/KevinXu02/faster-loopmap/blob/37c5c403a67fc88f850cdfa5933e53faad2d1bcf/results/full.json). The 230 inputs that finished earlier saved 3,481 iterations in total. Their AUC@5 increased on 81 inputs and fell on 119, with 30 ties within 0.00001 points. The mean change on these 230 inputs was +0.019 points, ranging from −2.319 to +1.815. The other 2,170 had identical camera AUC@5, depth AbsRel and 3D point AbsRel. All speedups above use two new timed runs per input, one for each method.

## How much does each iteration help?

[Traces, timings and per-scene results](results/iteration-ablation.json) · [Reproduction](benchmarks/GATE.md#eight-iteration-curves-and-first-calls)

An initial screen compared seven Hybrid schedules in three 96-view Berlin rooms. The follow-up uses 35 scenes with 64 views each, seven policies decoded at every iteration from 1 to 8, and 13 warmed four-iteration controls. We also repeated five final-search strategies in fresh processes on each scene. These local camera scores use continuous AUC@3 with signed translation directions. Depth AbsRel uses a scale fitted to the camera centers.

Hybrid mean AUC@3 increased at every step from 78.38 to 86.29. The counts of scenes improving from the previous iteration were 35, 31, 18, 25, 25, 20 and 16. Fourteen scenes improved at every step through iteration four and none did so through eight. From four to eight, 27 scenes gained camera accuracy and 15 reduced depth error. Mean depth error rose by 0.0065 percentage points.

| Search for iterations 1–3, full at 4 | First call | AUC@3 ↑ | Depth AbsRel ↓ |
|---|---:|---:|---:|
| Full | 4.06 s | 87.417 | 2.510% |
| By head | 3.03 s | 87.363 | 2.518% |
| Hybrid | 3.21 s | 87.252 | 2.545% |
| AVGGT adaptation, 1 × 2 grid | 2.93 s | 86.326 | 2.708% |
| AVGGT adaptation, 2 × 2 grid | 2.67 s | 85.193 | 2.903% |

The basic [AVGGT](https://arxiv.org/html/2512.02541v2) adaptations omit optional diagonal sampling and dropped-token summaries. With the 1 × 2 grid, mean AUC@3 was 0.416 below the by-head sampler on ScanNet++ and 4.764 below on TartanAir. The combined method uses a full first iteration, selective heads in the middle and a full last iteration. This fixed-budget test isolates the sampler choice.

Hybrid can vary between calls. Its fourth-iteration trace matched the independent warm four-iteration decode byte for byte on 23 of 35 inputs. Mean AUC@3 differed by 0.015 and the largest individual difference was 0.401. For each of the other six policies all 35 camera and depth predictions matched.

## Why keep the 0.8 residual limit?

We removed only the absolute feature-change limit from the camera rule at iterations 5–31. We kept the two consecutive stable camera changes, the 10% growth limit and the final full iteration. [Removing the limit](results/guard-transfer.json) let 18 of 35 native 64-view inputs finish earlier. Of those, 16 lost AUC@5. The worst change was −0.288 points.

In the separate [173-input camera replay](results/guard-ablation.json), 31 inputs changed and 21 lost AUC@5. The worst drop was 1.79 points. These dense SMERF camera traces have no depth or timing measurements.

## Component comparisons on 35 scenes

[All 24 variants](results/components.json) · [Attention heads](results/head-transfer.json) · [View selection](results/view-transfer.json) · [Independent MapAnything scores](results/gate-transfer.json)

We ran 840 fresh first calls at 64 views. Each scene used a random method order on one H200. The full combination ran 2.27× faster than adaptive LoopMap (20.54 → 9.05 s). Mean local AUC@3 changed by +0.273 points. Mean depth AbsRel changed by +0.005 percentage points.

- For five of the 19 cross-photo attention layers we limited each patch to 25 photos. All 35 scenes scored worse when each photo picked itself and its 24 closest visual neighbors than when every photo used the same list of 25 diverse views. Mean AUC@3 fell from 83.63 to 19.37.
- At four iterations, protecting the focused heads and correcting sampled weights cut mean time from 4.01 to 2.64 seconds (1.52×). AUC@3 fell 0.39 points.
- On a [separate 64-view draw](benchmarks/GATE.md), stable camera averaging changed AUC@5 by +0.194 points on ScanNet++ and +0.014 on TartanAir. Both variants used identical stopping decisions and raw depth.

## Which sampler should the other heads use?

[Reproduce the experiment](benchmarks/GATE.md#hybrid-and-grids-on-the-remaining-attention-heads) · [Paired results](results/head-mix.json)

We reran all six middle-iteration policies on the same 35 inputs at 64 views. Every method used the same full first and last iterations, fused kernels, camera checks at iterations 5–31, stable camera averaging and a single depth decode. We timed one fresh process per method on the same H200 per scene. The by-head control reproduced the original camera and depth hashes. Times below are from this experiment alone.

| Middle iterations | Mean iterations | Time (s) ↓ | AUC@3 ↑ | Depth AbsRel % ↓ |
|---|---:|---:|---:|---:|
| By head | 18.06 | 9.22 | 88.174 | 2.499 |
| Hybrid | 19.37 | 10.68 | 87.306 | 2.551 |
| Full + Hybrid | 18.09 | 10.35 | 87.661 | 2.504 |
| Early pooling | 17.66 | 8.65 | 88.254 | 2.500 |
| Full + grid ¼ | 17.80 | 9.82 | 88.401 | 2.491 |
| Full + grid ⅛ | 17.97 | 9.00 | 88.280 | 2.483 |

Of the 55 focused heads, 37 already receive full attention in Hybrid’s four dense layers. Keeping full attention for all 55 improved Hybrid’s AUC@3 by 0.354 points. Compared with by-head sampling, the resulting policy took 12.3% longer and lost 0.513 points. On the 31 inputs with identical iteration counts, it took 15.6% longer.

Early pooling used Hybrid’s patch groups before layer index nine and the usual by-head policy thereafter. It ran faster on 29 inputs. Only one input changed its iteration count, dropping 14 iterations and gaining 3.09 AUC@3 points. On the other 34 inputs, iteration counts matched. Early pooling ran 1.04× faster on those 34 and changed AUC@3 by −0.008 points. The shifted ⅛ grid improved mean time but ran faster on only 17 inputs.

On the five TartanAir scenes at 100 views, by-head sampling, Hybrid, Full + Hybrid and early pooling all used the same iteration counts. Mean time was 37.80 s for the by-head control. Full + Hybrid took 46.89 s and lost 0.481 camera points. Early pooling took 35.67 s (1.06× faster), but lost 0.318 camera points and increased depth AbsRel by 0.144 percentage points. The largest depth regression was on OldScandinavia (5.269% → 6.012%). The by-head schedule remains the one used in the full benchmark. This follow-up used local AUC@3 and camera-scale depth, with no MapAnything aggregation.

## Early pooling with 100 photos

[Reproduction steps](benchmarks/GATE.md#how-many-early-layers-should-pool-patches) · [Matched measurements](results/early-pool.json)

The early layers have no heads on the list of 55. Instead of sampling one in eight patches in these layers, we group similar patches within each image, average their keys and values, and weight each group by its size. Every query can still see the original patches in its own image. For the last row, the camera and register queries also see every patch from every other image.

Each of the 35 scenes has one 100-view draw. We timed a fresh process for each method on the same H200 per scene with cached Triton kernels. The comparison uses a fresh by-head control. The local AUC@3 and camera-scale depth AbsRel columns show differences from this control.

| Pooled global layers | Time (s) ↓ | Faster scenes | Δ AUC@3 ↑ | Δ depth (pp) ↓ |
|---|---:|---:|---:|---:|
| None (by head) | 17.21 | — | — | — |
| First 2 | 16.98 | 27/35 | −0.057 | +0.041 |
| First 4 | 16.86 | 30/35 | −0.027 | +0.027 |
| First 7 | 16.61 | 31/35 | −0.030 | +0.016 |
| First 7, full camera and register queries | 16.75 | 28/35 | +0.007 | −0.003 |

All methods ran 32 iterations on the 15 inputs that reached 32 with the control. On these inputs, pooling seven layers cut mean time from 29.14 to 27.86 seconds. Restoring full camera and register queries took 28.25 seconds. On a separate input, seven-layer pooling increased the iteration count from 24 to 32. Restoring the full queries matched the control's iteration count on all 35 inputs.

The by-head control reproduced the earlier output hashes on all 35 inputs. Repeating seven-layer pooling on the same five TartanAir draws as the [previous experiment](results/head-mix.json) produced different hashes on four. Parallel reductions in pooling can vary. The largest changes between repeats were 0.466 points in AUC@3 and 0.221 percentage points in depth AbsRel. Small differences from single runs need further checks.

### MapAnything accuracy on 50 TartanAir sets

We scored three variants on all ten 100-view draws in each of the five TartanAir WB scenes. Ordered frame IDs and RGB hashes matched the by-head control in [the full benchmark](results/full.json). Five sets overlap the timing study. The upstream scorer uses AUC@5 and fits depth scale from the point cloud.

| Pooled layers | AUC@5 ↑ | Depth AbsRel ↓ | Point AbsRel ↓ | Worst depth change (pp) |
|---|---:|---:|---:|---:|
| None (by head) | 96.871 | 3.116% | 7.020% | — |
| First 4 | 96.943 | 3.053% | 6.371% | +3.557 |
| First 7 | 96.934 | 3.263% | 6.759% | +13.547 |
| First 7, full camera and register queries | 96.846 | 3.241% | 6.551% | +12.312 |

Four layers gave the best means here, with a median paired change of +0.002 points in AUC@5 and −0.001 percentage points in depth error. Two Supermarket draws explain almost the entire mean depth improvement. Depth error rose by 3.557 percentage points on draw 5 and fell by 6.726 on draw 7. The other 48 inputs averaged +0.0003 percentage points. All 50 count in the table.

Seven layers improved depth on 32 of 50 inputs, but on Supermarket draw 5 the error rose from 15.28% to 28.83%. Full camera and register queries still gave 27.60%. All variants ran 32 iterations on that input. We kept by-head sampling as the default. Four-layer pooling is an experimental option for a small additional speedup.

## Choosing the patch sampling rate

When many patches contribute similar features, a sample can approximate their weighted average. The 55 heads with the most concentrated attention still compare every patch. For a sampling fraction *f* on the other 249 heads, the share of global patch-to-patch comparisons is (55 + 249 × *f*) / 304. This count excludes camera and register tokens, within-image layers and decoding.

We compared rates on the same 96 views of each of three Berlin rooms at 512 × 288, including the room used to select the 55 heads. Each configuration ran four fixed iterations with fused kernels and weight correction on one H200. Times are means of per-room medians from three synchronized runs after one warmup. The accuracy columns are means over rooms.

| Sample per photo | Patch comparisons left | Seconds ↓ | AUC@3 ↑ | Depth AbsRel % ↓ |
|---|---:|---:|---:|---:|
| 1/4 | 38.6% | 2.272 | 89.522 | 1.133 |
| 1/8 | 28.3% | 1.958 | 89.119 | 1.136 |
| 1/16 | 23.2% | 1.802 | 88.892 | 1.135 |

Moving from 1/4 to 1/8 saved 0.31 seconds for a loss of 0.40 AUC@3 points. Moving to 1/16 saved a further 0.16 seconds and cost another 0.23 points. We chose 1/8 as a compromise. The larger first-call comparison above tests the effect of head selection and weight correction at that rate. Finding the best rate across datasets would require a separate sweep.

## Speed by input size

[Explore by dataset](https://kevinxu02.github.io/blog/faster-loopmap/#scaling) · [Paired observations](results/scale-pairs.json)

![First reconstruction speedup over LoopMap](results/scale.svg)

The seven sizes cover the same 30 ScanNet++ and five TartanAir scenes. Each point divides the mean LoopMap time by our mean time. Each measurement uses a fresh process with RGB in CPU memory and loaded weights, through synchronized cameras, depth and 3D points. The model uses persisted Triton binaries. The timer excludes imports, checkpoint loading, file I/O and scoring.

Across all 245 pairs, summed reconstruction time was 4,365.86 → 1,834.24 seconds (2.38×) with 245 wins. All 490 kernel lookups hit the on-disk cache.

## Fusion and cache checks

[Interactive timing](https://kevinxu02.github.io/blog/faster-loopmap/#startup) · [Fresh trials](results/oneshot-startup.json) · [Automatic dispatch](results/startup.json) · [Quality](results/oneshot-quality.json)

The six-input fusion ablation restarts Python for every inference. Each row uses the median of three fresh processes per method with the Triton kernels cached.

| Scene | Views | LoopMap s | Ours without fusion s | Ours fused s | Fused speedup |
|---|---:|---:|---:|---:|---:|
| Berlin study | 16 | 4.26 | 2.16 | 2.07 | 2.06× |
| Berlin study | 32 | 7.82 | 1.74 | 1.78 | 4.38× |
| Berlin study | 64 | 18.11 | 9.10 | 6.87 | 2.64× |
| Berlin study | 96 | 32.51 | 15.16 | 11.66 | 2.79× |
| Hypersim fountain court | 64 | 4.75 | 4.32 | 3.80 | 1.25× |
| NYC living room | 64 | 18.13 | 3.45 | 3.10 | 5.85× |

Summing medians gives 85.58 → 29.28 s (2.92×). The no-fusion sum is 35.93 s. Each empty cache required two compilations. Subsequent processes reused the binaries even after changing the view count and resolution.

## Reconstruction quality and warm throughput

[Per-dataset scores and extremes](results/oneshot.json) · [Scene explorer](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site/#oneshot)

We timed 103 warmed calls from 108 input groups. Total time was 430.04 → 182.65 seconds (2.35×).

| Dataset | Views | Groups | Speedup | AUC@5 change | Depth AbsRel change (pp) |
|---|---:|---:|---:|---:|---:|
| ETH3D | 16 | 26 | 1.72× | +0.006 | +0.017 |
| ScanNet++ v2 | 16 | 60 | 2.44× | +0.008 | +0.005 |
| TartanAir v2 WB | 16 | 10 | 1.61× | +0.517 | −0.127 |
| ScanNet++ v2 | 64 | 4 | 4.58× | +0.092 | +0.001 |
| TartanAir v2 WB | 64 | 8 | 2.20× | +0.118 | −1.854 |

## Stable camera ablation and automatic attention dispatch

[Paired ablation](results/ablation.json) · [Long sequences](results/stack-long.json)

Both dense camera methods used identical stopping decisions and feature changes on all 108 inputs. Their summed times were 314.63 s with the last camera and 314.67 s with a stable average. Using automatic GPU attention dispatch, the combined method ran in 164.36 s versus 430.14 s for LoopMap (2.62×).

## Early exit on new sampler offsets

[Measurements and worst cases](results/early-exit.json)

The additional camera rule applies to iterations 5–31. This comparison uses full attention, stable camera averaging and one final depth decode. The 16-view groups use seed offsets 2–3. The 64-view groups use 4–7 on three difficult scenes.

| Dataset | Views | Camera exits | Baseline K | New K | Speedup | AUC@5 change | Depth AbsRel change (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ETH3D | 16 | 11/26 | 7.27 | 5.23 | 1.35× | −0.038 | +0.000 |
| ScanNet++ v2 | 16 | 28/60 | 12.67 | 7.13 | 1.70× | +0.056 | −0.004 |
| TartanAir v2 WB | 16 | 2/10 | 13.60 | 13.20 | 1.04× | −0.050 | −0.002 |
| ScanNet++ v2 | 64 | 4/4 | 27.50 | 9.00 | 3.04× | +0.146 | −0.000 |
| TartanAir v2 WB | 64 | 1/8 | 32.00 | 28.62 | 1.16× | −0.012 | −0.006 |

## Should the camera heads be averaged?

Keep the iteration budget and the averaging window separate. On Berlin and NYC room sequences, averaging iterations 3–8 improves pose at almost the cost of eight iterations. In the hardest transfer case, those early predictions still drift. Their inclusion can erase the benefit of later refinement. Use a stable suffix when long-baseline accuracy matters, and retain adaptive stopping when the required budget is unknown.

### Dense N-view transfer

The first two seeds of all 48 scenes give 96 paired groups of 16 views. Four groups contain repeated images. Quality is the equal-weight mean over ETH3D, ScanNet++ and TartanAir v2 WB. The first sample at each resolution is excluded from latency, leaving 94 timed groups. [Per-dataset results](results/camera-transfer.json)

| Camera policy | Iterations | Seconds | Speedup | AUC@5 ↑ | Depth AbsRel ↓ | XYZ AbsRel ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Upstream adaptive | 13.90 | 1.698 | 1.00× | 93.484 | 3.122% | 5.229% |
| Final 8 | 8.00 | 0.942 | 1.80× | 93.587 | 4.262% | 6.554% |
| Mean 3–8 | 8.00 | 0.938 | 1.81× | 93.386 | 4.352% | 6.913% |
| Mean 6–8 | 8.00 | 0.939 | 1.81× | 93.569 | 4.352% | 6.717% |
| Stable suffix at 8 | 8.00 | 0.942 | 1.80× | 93.702 | 4.261% | 6.552% |
| Final 5 | 5.00 | 0.614 | 2.76× | 93.329 | 4.293% | 6.976% |
| Mean 3–5 | 5.00 | 0.609 | 2.79× | 92.812 | 4.314% | 7.022% |
| Adaptive + stable | 13.90 | 1.679 | 1.01× | 93.550 | 3.123% | 5.225% |
| Adaptive + stable + fused | 13.88 | 1.067 | 1.59× | 93.694 | 4.294% | 6.169% |

The depth regression at eight iterations is concentrated in OldScandinavia. One 16-view group has 34.63 percentage points higher depth AbsRel with the stable eight-iteration result than with upstream adaptive stopping. ETH3D and ScanNet++ change by less than 0.01 percentage point each on average. MapAnything uses a common point-cloud normalization for points and camera-space depth. Changing poses can therefore affect scored depth even for identical raw depth tensors.

The non-fused adaptive ensemble matches the original stopping step on all 96 groups. The fused path stops one iteration sooner on two groups. A third case is more important for depth. On the first OldScandinavia sample all three adaptive runs reach iteration 32, but depth AbsRel is 28.42% for both non-fused paths and 63.37% with fusion. The extra iterations alone do not prevent this failure. Keep dense non-fused refinement available for precision-sensitive workloads.

### Targeted hard cases

Four 64-view groups per scene on ScanNet++ 725b8f0cba, OldScandinavia and Supermarket. Scenes were selected for low scores in an earlier screen. These 12 groups have no repeated images. Upstream aggregation weights the two datasets equally. Ten samples are timed. [Per-scene results](results/camera-hard.json)

| Camera policy | Iterations | Seconds | Speedup | AUC@5 ↑ | Depth AbsRel ↓ | XYZ AbsRel ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Upstream adaptive | 30.17 | 35.156 | 1.00× | 86.641 | 4.238% | 3.644% |
| Final 8 | 8.00 | 8.886 | 3.96× | 85.709 | 4.416% | 4.582% |
| Mean 3–8 | 8.00 | 9.094 | 3.87× | 84.922 | 4.429% | 5.941% |
| Mean 6–8 | 8.00 | 9.103 | 3.86× | 85.651 | 4.419% | 4.706% |
| Stable suffix at 8 | 8.00 | 8.942 | 3.93× | 85.788 | 4.416% | 4.574% |
| Final 32 | 32.00 | 35.143 | 1.00× | 86.712 | 4.236% | 3.643% |
| Mean 3–32 | 32.00 | 35.706 | 0.98× | 86.207 | 4.247% | 4.268% |
| Mean 30–32 | 32.00 | 35.074 | 1.00× | 86.816 | 4.233% | 3.653% |
| Stable suffix at 32 | 32.00 | 35.251 | 1.00× | 86.910 | 4.236% | 3.615% |

OldScandinavia AUC@5 rises from **87.52 to 91.24** between final iterations 8 and 32. The corresponding full-window means are 84.02 and 88.37, while the stable suffix scores 87.55 and 91.24. The other two scenes show smaller gains from averaging. This is why a single global mean can be misleading.

The adaptive follow-up runs one shard per scene. Speedup uses the same nine warm samples for each method. All twelve contribute to accuracy. [Adaptive results](results/camera-adaptive.json)

| Camera policy | Iterations | Seconds | Speedup | AUC@5 ↑ | Depth AbsRel ↓ | XYZ AbsRel ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Upstream adaptive | 30.17 | 34.491 | 1.00× | 86.641 | 4.238% | 3.644% |
| Adaptive + stable | 30.17 | 36.839 | 0.94× | 86.868 | 4.238% | 3.618% |
| Adaptive + stable + fused | 30.25 | 28.103 | 1.23× | 86.876 | 4.242% | 3.680% |

The non-fused ensemble also matches the original stopping step on all 12 hard groups. One fused prediction runs an extra iteration. With only nine timed groups, small latency differences are noisy. The fused improvement on these 64-view cases does not establish depth safety for other inputs.

### Camera ensemble with one depth decode

Room timing starts with CPU RGB and ends at synchronized poses, intrinsics, depth and world points. Each entry averages per-sequence medians of three repetitions after one warmup. Checkpoint loading, image decoding and evaluation are excluded. The fixed-horizon camera variant always uses the final depth tensor. Across all 32 paired fixed/ensemble room and chain comparisons its largest absolute pixel difference was zero. Room depth is evaluated after scaling from the camera trajectory, so scored values can differ slightly.

SMERF depth uses sparse COLMAP tracks. Hypersim uses dense reference depth. One of the three Hypersim scenes has AUC@3 near 4 for all policies. [All rooms, configurations and peak memory](results/camera-rooms.json)

| Inputs | Policy | Seconds | Speedup | AUC@3 ↑ | Depth AbsRel ↓ |
|---|---|---:|---:|---:|---:|
| Berlin 3 × 96 | Upstream adaptive | 31.385 | 1.00× | 89.566 | 1.016% |
| Berlin 3 × 96 | Final 8 | 8.005 | 3.92× | 89.510 | 1.106% |
| Berlin 3 × 96 | Mean 3–5 | 5.112 | 6.14× | 89.626 | 1.121% |
| Berlin 3 × 96 | Mean 3–6 | 6.081 | 5.16× | 89.717 | 1.114% |
| Berlin 3 × 96 | Mean 3–7 | 7.040 | 4.46× | 89.802 | 1.110% |
| Berlin 3 × 96 | Mean 3–8 | 8.032 | 3.91× | 89.847 | 1.106% |
| Berlin 3 × 96 | Mean 3–8 + fused | 6.539 | 4.80× | 89.843 | 1.106% |
| NYC 5 × 64 | Upstream adaptive | 14.187 | 1.00× | 88.367 | 1.337% |
| NYC 5 × 64 | Final 8 | 4.313 | 3.29× | 88.320 | 1.350% |
| NYC 5 × 64 | Mean 3–5 | 2.765 | 5.13× | 88.585 | 1.345% |
| NYC 5 × 64 | Mean 3–8 | 4.328 | 3.28× | 88.705 | 1.351% |
| NYC 5 × 64 | Mean 3–8 + fused | 3.333 | 4.26× | 88.747 | 1.355% |
| Hypersim 3 × 64 | Upstream adaptive | 4.232 | 1.00× | 65.485 | 2.711% |
| Hypersim 3 × 64 | Final 8 | 6.630 | 0.64× | 65.535 | 2.722% |
| Hypersim 3 × 64 | Mean 3–5 | 4.232 | 1.00× | 65.521 | 2.730% |
| Hypersim 3 × 64 | Mean 3–8 | 6.642 | 0.64× | 65.586 | 2.722% |
| Hypersim 3 × 64 | Mean 3–8 + fused | 5.322 | 0.80× | 65.598 | 2.725% |

For the two 128-view chains, averaging iterations 3–8 improves overall AUC@3 from 86.295 to 87.059 in Berlin and 88.262 to 88.436 in NYC. For the farthest pairs alone, the respective scores fall from 89.219 to 89.201 and 91.877 to 91.752.

### Difficulty and iteration count

We traced the full 32-iteration sequence on 173 unique ordered inputs from Berlin and NYC. The 280 profile/order entries can select the same input more than once. These are correlated samples from two captures. The table covers the 68 unique sets with graph radius at least 7. Far pairs are the top decile by graph distance including ties. These traces omit depth and are used only for pose analysis. [All groups and profile-weighted results](results/camera-trajectories.json)

| Policy | AUC@5 ↑ | Far AUC@5 ↑ | Wins / losses vs final at same horizon |
|---|---:|---:|---:|
| last-1 | 81.054 | 77.226 | — |
| last-3 | 90.174 | 87.701 | — |
| last-5 | 90.910 | 88.932 | — |
| last-8 | 91.110 | 89.663 | — |
| all-8 | 91.335 | 89.407 | 52 / 16 |
| last3-8 | 91.224 | 89.527 | 56 / 12 |
| stable-8 | 91.222 | 89.694 | 45 / 10 |
| last-12 | 91.079 | 89.475 | — |
| last-16 | 91.020 | 89.349 | — |
| last-24 | 91.117 | 90.051 | — |
| last-32 | 91.056 | 89.715 | — |
| all-32 | 91.753 | 90.360 | 65 / 3 |
| last3-32 | 91.236 | 89.926 | 54 / 14 |
| stable-32 | 91.334 | 90.006 | 49 / 5 |
| last-adaptive | 91.158 | 89.804 | — |
| all-adaptive | 91.733 | 90.232 | 60 / 8 |
| last3-adaptive | 91.370 | 90.041 | 63 / 5 |
| stable-adaptive | 91.365 | 89.957 | 47 / 7 |

The largest gains occur in early iterations here. The 32-iteration full mean is very effective on these two captures, winning 65 of 68 hard comparisons, but it loses on the MapAnything hard subset. The stable window limits early drift at the cost of discarding some useful predictions.

## Sparse acceleration

The dense baseline uses upstream adaptive stopping with a four-iteration cap. The two methods share the same cap and may stop earlier based on camera changes. This measures the combination of kernel acceleration, sparse attention and stopping. The model sees only RGB. WAI timing starts after loading, batching and GPU transfer. It includes setup of per-call operators and all inference through the point map, with synchronization on both sides. Scoring is outside the timer.

Each method sees the same 3,840 ordered groups, ten seeds per scene at eight view counts. The sampler repeats some image IDs in 370 groups. All quality scores include these groups. We timed 3,799 calls per method after excluding each process's first call per resolution. Total speedup divides summed dense time by summed variant time. Quality is macro-averaged across datasets and then view counts. [Full numerical report](results/mapanything.json)

| Views | Dense AUC@5 | Head AUC@5 | Hybrid AUC@5 | Head speedup | Hybrid speedup |
|---|---:|---:|---:|---:|---:|
| 2 | 84.145 | 82.415 | 84.002 | 0.96× | 1.03× |
| 4 | 91.422 | 90.133 | 90.009 | 1.36× | 1.47× |
| 8 | 93.154 | 93.190 | 93.217 | 1.74× | 1.74× |
| 16 | 93.578 | 93.199 | 93.182 | 1.98× | 1.85× |
| 24 | 94.210 | 93.981 | 94.052 | 2.14× | 1.89× |
| 32 | 94.357 | 94.057 | 93.924 | 2.23× | 1.91× |
| 50 | 95.063 | 94.886 | 94.723 | 2.47× | 1.94× |
| 100 | 95.389 | 95.283 | 95.106 | 2.81× | 1.92× |
| Overall | 92.665 | 92.143 | 92.277 | 2.47× | 1.89× |

| Method | Timed seconds | Depth AbsRel ↓ | XYZ AbsRel ↓ |
|---|---:|---:|---:|
| dense | 5271.33 | 3.160% | 4.768% |
| head | 2134.18 | 3.038% | 4.502% |
| hybrid | 2784.50 | 3.146% | 4.488% |

### Long real sequences

One warmup and three synchronized repetitions per method with CPU RGB input. Berlin living room was used to select protected attention heads. [Detailed results including both chains at caps 8 and 32](results/long.json)

| Input | Cap | Dense s | Head s | Hybrid s | Head speedup | Hybrid speedup |
|---|---:|---:|---:|---:|---:|---:|
| berlin_chain 128 | 32 | 46.800 | 4.866 | 4.368 | 9.62× | 10.72× |
| berlin_chain 128 | 8 | 11.817 | 4.812 | 4.320 | 2.46× | 2.74× |
| living_room 369 | 4 | 42.314 | 13.158 | 19.780 | 3.22× | 2.14× |
| nyc_chain 128 | 32 | 9.020 | 2.915 | 3.654 | 3.09× | 2.47× |
| nyc_chain 128 | 8 | 9.015 | 2.912 | 3.658 | 3.10× | 2.46× |
| nyc_kitchen_dining 222 | 4 | 16.722 | 5.520 | 7.867 | 3.03× | 2.13× |
| study 214 | 4 | 15.957 | 5.259 | 7.453 | 3.03× | 2.14× |

The large Berlin chain speedup at cap 32 is primarily due to early stopping. The dense model runs 32 iterations, head runs 7 and hybrid runs 5. The NYC chain stops at 6, 4 and 4 respectively.

### Fixed four-iteration synthetic test

Using the upstream single-H200 memory benchmark at 624 × 416 with TF32 enabled and no adaptive probes gives the following single measurements. Cold start can dominate short inputs. [Timings and memory](results/fixed4-h200.json)

| Frames | Dense s | Head s | Hybrid s | Head speedup | Hybrid speedup |
|---|---:|---:|---:|---:|---:|
| 1 | 1.0 | 1.3 | 1.0 | 0.77× | 1.00× |
| 10 | 1.4 | 5.1 | 2.6 | 0.27× | 0.54× |
| 25 | 2.2 | 5.3 | 3.0 | 0.42× | 0.73× |
| 50 | 4.3 | 6.1 | 4.1 | 0.70× | 1.05× |
| 100 | 11.8 | 8.9 | 8.2 | 1.33× | 1.44× |
| 200 | 38.3 | 18.3 | 23.4 | 2.09× | 1.64× |
| 300 | 81.1 | 33.5 | 47.8 | 2.42× | 1.70× |
| 400 | 141.3 | 54.2 | 81.5 | 2.61× | 1.73× |
| 500 | 223.0 | 81.5 | 126.3 | 2.74× | 1.77× |
