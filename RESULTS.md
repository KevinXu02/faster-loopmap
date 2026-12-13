# H200 results

These are independent measurements using one NVIDIA H200 per process. [Reproduction instructions](benchmarks/README.md) describe data, splits, timing boundaries and software versions.

The complete sweep below covers the released MapAnything dense N-view benchmark under the VGGT-Ω settings. The subsequent camera-head ablations use subsets. The [LoopMap paper](https://arxiv.org/html/2612.10865v1#A12) uses a separate frozen suite of 194,127 sets across 23 datasets. We could not locate the authors' frozen selections. The local SMERF diagnostic is an approximation only.

## Adaptive LoopMap versus Ours on the complete public benchmark

[Per-scene dashboard](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site/index.html?v=gallery-all#full) · [Matched measurements](results/full.json) · [Protocol](benchmarks/README.md#adaptive-loopmap-versus-ours)

Both methods have a ceiling of 32 iterations. The 3,840 pairs cover ten draws per scene at each of eight input sizes. Quality is averaged within each dataset and size, then over those groups equally. Speedup uses total synchronized GPU reconstruction times after the first input of each resolution in each shard. Every row shows LoopMap → Ours and the change in points. Higher camera scores and lower errors are better.

| Dataset | AUC@5 ↑ | Depth AbsRel % ↓ | Point AbsRel % ↓ | Warm speedup |
|---|---:|---:|---:|---:|
| ETH3D | 93.39 → 93.41 (+0.023) | 1.08 → 1.09 (+0.006) | 1.42 → 1.43 (+0.005) | 2.02× |
| ScanNet++ v2 | 96.32 → 96.27 (−0.043) | 3.07 → 3.07 (−0.0001) | 2.57 → 2.58 (+0.004) | 2.50× |
| TartanAir v2 WB | 90.02 → 90.07 (+0.051) | 5.17 → 4.96 (−0.208) | 9.01 → 8.38 (−0.632) | 2.17× |
| All sizes | 93.24 → 93.25 (+0.010) | 3.11 → 3.04 (−0.067) | 4.34 → 4.13 (−0.207) | 2.34× |
| 16–100 views | 95.27 → 95.32 (+0.046) | 2.76 → 2.64 (−0.123) | 4.48 → 4.13 (−0.357) | 2.37× |

The full timing pool covers 3,710 pairs (22,389.39 → 9,557.08 s). At 16–100 views, 2,272 of the 2,290 timed pairs finished faster. The mean point error fell, but 1,213 of the 2,400 sets in that range had higher point error. Its absolute change stayed below 0.1 percentage points on 2,188 sets. The largest swing came from TartanAir’s supermarket. At 50 views its mean point error fell by 11.73 percentage points, while at 100 views it rose by 2.88 points.

All 370 sets with repeated views came from ETH3D. Its 100-view inputs contain 31.48 distinct photographs on average. The sampler also repeated four ordered input sets across seeds. We kept all of them. Raw image-order and RGB digests match for each pair.

## Four interactive reconstructions

[Replay in 3D](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site/blog.html?v=gallery-all#gallery) · [Measurements at all 32 iterations](results/gallery.json) · [Photo sources and protocol](benchmarks/teaser/GALLERY.md)

Each row compares the first inference after model loading on the same H200, with cached Triton kernels. All eight runs used 32 iterations. Changes are Ours minus LoopMap. Higher camera AUC@5 is better. Lower depth error and route RMSE are better.

| Scene | Photos | LoopMap → Ours (s) | Speedup | Δ AUC@5 | Δ depth AbsRel or route RMSE |
|---|---:|---:|---:|---:|---:|
| KITTI 00 | 1,024 | 775.54 → 418.98 | 1.85× | −0.274 | +0.025 pp depth |
| LaMAR LIN | 512 | 1,069.59 → 512.67 | 2.09× | −0.519 | +4.86 cm route |
| Oxford Spires | 256 | 266.60 → 139.65 | 1.91× | −1.135 | +4.44 cm route |
| SMERF Berlin | 128 | 47.87 → 27.41 | 1.75× | +1.281 | +0.039 pp depth |

The two walks have camera references only in this evaluation. Depth comes from projected laser returns on KITTI and sparse COLMAP observations in Berlin. The gallery uses a continuous angular score and signed translation directions. The MapAnything evaluator above bins angular errors and treats opposite translation directions as equivalent. Display sampling and sky filtering leave the evaluation arrays unchanged.

## Replaying the KITTI 00 drive

[Compare each iteration](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site/blog.html?v=gallery-only#gallery) · [Trajectories and scores](results/kitti.json) · [Timing and scoring](benchmarks/teaser/README.md)

Both methods used the same 1,024 photos as the [LoopMap viewer](https://facebookresearch.github.io/loopmap/#lc-kitti-1024). We timed one fresh first inference per method on the same H200 after loading the model, with persistent Triton binaries and no warmup. The input is 512 × 160 CPU RGB. Timing includes final camera and depth decoding and point unprojection. Both used all 32 iterations. Our method kept only its last camera estimate because the recent ones did not agree.

| Method | Time ↓ | Route RMSE ↓ | Pose AUC@5 ↑ | Depth AbsRel ↓ |
|---|---:|---:|---:|---:|
| LoopMap | 775.54 s | 2.381 m | 62.033 | 7.042% |
| Ours | 418.98 s | 2.368 m | 61.759 | 7.067% |

The 1.85× speedup comes from cheaper iterations. On the original model, route RMSE fell from 80.53 m to 3.75 m in the first three iterations. From iteration 8 to iteration 32, route RMSE improved from 2.58 to 2.38 m but pose AUC@5 fell from 66.05 to 62.03. These metrics capture different aspects of the reconstruction.

These are our measurements. Iterations were decoded in separate replays with matching prediction hashes and stopping signals. Route error is measured in 3D after one similarity alignment per iteration. Depth uses the same scale on 18,434,946 pixels with projected laser measurements. This one drive is separate from the seven-size speed curve and from the MapAnything averages.

## Can cameras trigger a later exit?

The default policy checks feature change after every sampled iteration.
Its supplementary camera rule starts at iteration 5 because estimates at 3, 4 and 5 provide two consecutive changes. We chose the original window using 173 SMERF camera traces. There is no known optimal cutoff. We moved the last camera check from 8 to 31, keeping the 0.8 residual limit, the 1.1 ratio and the stability criteria. Both methods run one final full search after a decision.

| Paired test at 64 views | Mean iterations | Mean time | Mean camera change | Mean depth change |
|---|---:|---:|---:|---:|
| [35 MapAnything draws](results/late-exit.json) | 18.66 → 16.54 | Excluded | −0.006 AUC@5 | +0.0004 pp |
| [35 timing inputs](results/iteration-ablation.json) | 20.14 → 18.06 | 9.84 → 9.11 s | −0.027 AUC@3 | +0.0011 pp |

The same 35 scenes have different ordered images in the two tests. Each row weights scenes equally. On the native MapAnything draws, 5 of 17 inputs that had reached 32 finished at 11, 14, 17, 21 and 23 iterations. All five were ScanNet++ inputs. Four lost camera accuracy, at most 0.119 AUC@5 points. We checked RGB hashes, the shared trajectory and same-stop outputs. Hashing adds transfers, so those calls are excluded from timings.

On the separately timed first calls, five inputs finished earlier and all five lost camera accuracy, at most 0.429 AUC@3 points. Extending the window gave a 1.08× speedup over the default on this subset. It remains an experimental option. The published full benchmark still uses 5–8.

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

We removed only the upper bound on feature change during iterations 5–8. We retained the two consecutive stable camera transitions, the 10% growth limit and the final dense iteration in the combined method. In the [35-scene MapAnything comparison at 64 views](results/guard-transfer.json), 16 scenes finished earlier. Of those, 15 lost camera accuracy. Across all 35, mean AUC@5 fell by 0.067 points, while depth and point errors rose by 0.004 and 0.009 percentage points. Mean iterations fell from 18.66 to 8.37. This experiment measured quality and iteration counts only.

In the separate [173-input camera replay](results/guard-ablation.json), 15 inputs changed and 11 lost AUC@5. The worst drop was 1.79 points. This test used dense SMERF camera traces without depth or the combined method’s final dense iteration. All four gallery sequences failed the camera stability test at iterations 5–8 even with the absolute limit removed. The default remains 0.8.

## Component comparisons on 35 scenes

[All 24 variants](results/components.json) · [Attention heads](results/head-transfer.json) · [View selection](results/view-transfer.json) · [Independent MapAnything scores](results/gate-transfer.json)

We ran 840 fresh first calls at 64 views. Each scene used a random method order on the same H200. The full combination ran 2.09× faster than adaptive LoopMap (20.51 → 9.82 s). Mean local camera AUC@3 went from 87.900 to 88.201 and depth AbsRel from 2.494% to 2.498%. The same inputs and outputs in the independent timing sweep below gave 2.04×. The timings are separate measurements.

- Choosing the nearest 25 views captured more attention than one shared selection on 82 of 83 inputs at 96 views. Restricting actual attention to the neighbors hurt AUC@3 on all 35 reconstruction inputs at 64 views.
- At four iterations, protecting the focused attention heads and correcting the sampled weights cut mean time from 4.06 to 2.64 seconds (1.54×). AUC@3 fell 0.39 points. Across 350 inputs from 94 other scenes and clips, 17,055 of the 18,748 measurements above the concentration threshold came from heads on the fixed list (91.0%). Per input, an average of 48.7 of the 55 listed heads and 4.8 unlisted heads met the threshold. This measures attention patterns only.
- On a [separate native 64-view draw](benchmarks/GATE.md), adding stable camera averaging to the dense early exit gained 0.168 AUC@5 points on ScanNet++ and 0.014 on TartanAir. Both variants used identical raw depth and stopped on the same iterations. Our full method gained 0.202 AUC@5 points over original LoopMap on ScanNet++ and lost 0.151 on TartanAir. Mean point error on TartanAir rose 0.397 percentage points.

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

[Explore by dataset](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site/#scale) · [Mean times and speedups](results/scale.json) · [Paired observations](results/scale-pairs.json)

![First reconstruction speedup over LoopMap](results/scale.svg)

At 16 views the first reconstruction took 4.01 → 2.16 seconds (1.85×). At 100 views the speedup was 2.27×. At 50 views our method saved 7.14 iterations on average. That gap shrank to 4.49 iterations at 64 views, where the first-call speedup dipped.

Across the 245 pairs, summed reconstruction time was 4,374.20 → 2,021.43 seconds (2.16×) with 244 wins. The fused kernel recorded 490 hits and zero compilations. These numbers cover the combined method. The six-input ablation below isolates fusion.

On five TartanAir v2 WB inputs at 64 views, both methods always used 32 iterations. Mean inference time still fell from 42.29 to 22.33 seconds (1.89×). Local camera AUC@3 rose 84.35 → 84.88 while camera-scaled depth AbsRel rose 2.875% → 2.919%. At 24 views on OldScandinavia the same depth error jumped from 21.73% to 31.89%. These are diagnostics on the timed inputs. The separate MapAnything evaluation below uses point-cloud scale and AUC@5.

Every point compares the same 30 ScanNet++ v2 and five TartanAir v2 WB scenes. We used one deterministic 100-view selection per scene and evenly spaced subsets in that order. ETH3D has fewer than 100 distinct images per scene. It remains in the separate accuracy experiment below.

We divide LoopMap’s mean seconds by our mean seconds within each input size. This measures the time saved over the whole workload. A slow scene contributes more time than a short scene. The JSON also records the mean and median of individual speedups and the number of wins. Each pair has one fresh process per method on the same H200. Repeated view counts from the same scene are correlated. All 245 samples remain in the comparison. Each worker kept the same method order across its assigned pairs, with 17 or 18 scenes per order at every size. Node effects and run order may be correlated.

## Fusion and cache checks

[Interactive timing comparison](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site/blog.html#startup) · [First-call trials](results/oneshot-startup.json) · [Earlier Stack trials](results/startup.json)

The six-input fusion ablation restarts Python for every inference, with persistent Triton binaries and no model warmup. Each row uses the median of three fresh processes per method on the same H200. The first three seconds columns start from a CPU RGB tensor with the model already loaded. The final two include interpreter startup, imports and checkpoint loading. Neither includes reading or decoding the images, saving the output, scoring or rendering.

| Scene | Views | LoopMap s | Ours no fusion s | Ours fused s | Fused speedup | LoopMap incl. load s | Ours incl. load s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Berlin study | 16 | 4.26 | 3.33 | 2.83 | 1.51× | 14.37 | 12.91 |
| Berlin study | 32 | 7.84 | 1.74 | 1.93 | 4.05× | 17.83 | 11.92 |
| Berlin study | 64 | 18.06 | 13.91 | 10.20 | 1.77× | 28.20 | 21.18 |
| Berlin study | 96 | 32.82 | 23.44 | 17.78 | 1.85× | 43.52 | 28.38 |
| NYC living room | 64 | 18.04 | 3.46 | 3.17 | 5.70× | 27.71 | 12.89 |
| Hypersim ai_031_008 | 64 | 4.72 | 4.28 | 4.19 | 1.13× | 14.82 | 15.67 |

Summing medians gives 85.73 → 40.10 s (2.14×) or 146.46 → 102.95 s (1.42×) with startup. The no-fusion sum is 50.17 s, giving fusion an incremental 1.25× on this workload. Four rows use evenly spaced subsets of the same 96-view scene, including the complete selection. These six tests target different sizes and cannot establish a universal view-count threshold.

[Scores for all three paths](results/oneshot-quality.json) were matched by prediction hashes. At 32 views in Berlin, our runs used six iterations versus 32 upstream. Fused AUC@3 rose 0.052 points while sparse depth AbsRel rose 0.104 percentage points. At 64 views in Berlin, all three ran 32 iterations.

Each of six independent empty caches required two kernel compilations. All 18 fresh-process repeats and six follow-up runs with changed view counts and resolutions recorded two Triton hits each. Single empty-cache fused times in table order were 5.25, 4.18, 11.74, 18.72, 3.96 and 5.37 seconds. Cache compatibility depends on GPU architecture, code and software versions. The default PyTorch attention dispatcher can incur extra setup costs per head layout even after Triton compilation. Our method disables cuDNN attention inside the reconstruction and retains the other PyTorch backends.

## Reconstruction quality and warm throughput

[Per-dataset scores, iteration counts and extremes](results/oneshot.json) · [Scene explorer](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site/#oneshot)

The same 96 + 12 input groups as the camera gate were rerun using our method and upstream adaptive inference, each capped at 32 iterations. There were 103 timed calls after excluding the first resolution per worker. GPU RGB to cameras, points and depth took 431.35 → 201.41 s (2.14×). This ratio is independent of the first-call experiments above.

| Dataset | Views | Groups | Speedup | AUC@5 change | Depth AbsRel change (pp) |
|---|---:|---:|---:|---:|---:|
| ETH3D | 16 | 26 | 1.60× | +0.006 | +0.016 |
| ScanNet++ v2 | 16 | 60 | 2.09× | 0.000 | +0.009 |
| TartanAir v2 WB | 16 | 10 | 1.60× | +0.517 | −0.127 |
| ScanNet++ v2 | 64 | 4 | 2.44× | +0.161 | +0.005 |
| TartanAir v2 WB | 64 | 8 | 2.21× | +0.118 | −1.854 |

On the fourth OldScandinavia group, camera AUC@5 dropped 6.319 points while depth error rose 2.924 percentage points. Both runs used 32 iterations. The dense non-fused camera gate preserved the baseline on that input. Improvements elsewhere, especially on Supermarket, can obscure the loss.

## Stable camera ablation and the original combined path

[Paired ablation](results/ablation.json) · [Long sequences](results/stack-long.json) · [Evaluated source](https://github.com/KevinXu02/faster-loopmap/tree/c535fe1)

The two dense gate variants matched on all 108 ordered inputs, all stopping decisions, and every measured latent residual. Switching from the last camera to a stable average changed AUC@5 by +0.051, +0.078 and −0.033 on 16-view ETH3D, ScanNet++ and TartanAir respectively. The 64-view changes were +0.283 on ScanNet++ and −0.021 on TartanAir. The summed times were 350.25 s for the last camera versus 352.69 s for stable averaging. A single timing per input cannot resolve such a small difference reliably.

The first combined policy (Stack) retained automatic attention dispatch. Its warmed 103 calls took 183.17 s versus 427.81 s for upstream (2.34×). The long sequences used one warmup and three alternating calls per method. The two 128-view chains together ran 2.03× faster with Stack. Three rooms at 214–369 views and a four-iteration cap ran 1.50× faster. The first version and our current method can have different predictions and stopping times.

## Early exit on new sampler offsets

[Explore the tables by dataset and scene](https://faster-loopmap-benchmark.xucr200270650.chatgpt.site) · [Raw aggregates and worst cases](results/early-exit.json)

The additional exit checks run during iterations 5–8. The comparison uses stable camera averaging and a single final depth decode, without fused operators. The baseline is upstream adaptive LoopMap with a 32-iteration limit. Camera exits indicate the number of inputs that terminated via the additional rule. The remaining inputs followed the original stopping rule. The 16-view groups use seed offsets 2–3, and the 64-view groups use 4–7. None of the ordered inputs exactly match the earlier camera sweeps. The scenes are shared and the 16-view seeds also occur in the four-iteration sparse sweep.

| Dataset | Views | Camera exits | Baseline K | New K | Speedup | Baseline AUC@5 | New AUC@5 | Baseline depth Rel | New depth Rel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ETH3D | 16 | 10/26 | 7.27 | 6.04 | 1.17× | 95.474 | 95.436 | 0.8275% | 0.8271% |
| ScanNet++ v2 | 16 | 23/60 | 12.67 | 8.73 | 1.41× | 97.775 | 97.828 | 3.4150% | 3.4169% |
| TartanAir v2 WB | 16 | 2/10 | 13.60 | 13.20 | 1.03× | 86.783 | 86.733 | 7.1423% | 7.1399% |
| ScanNet++ v2 | 64 | 2/4 | 27.50 | 18.75 | 1.38× | 78.589 | 78.797 | 4.6206% | 4.6237% |
| TartanAir v2 WB | 64 | 1/8 | 32.00 | 28.63 | 1.17× | 91.497 | 91.484 | 13.4856% | 13.4791% |

The hard set has three selected scenes and nine warm calls per method. All four OldScandinavia inputs kept 32 iterations. On these 12 groups, the stable ensemble without the extra exit scored 85.239 AUC@5, versus 85.141 with the exit and 85.043 for the upstream model. On the 96 groups at 16 views, the largest individual AUC@5 loss against upstream was 1.333 points on relief_2. The largest increase in depth AbsRel was 0.072 percentage point on relief. There is no guarantee of unchanged accuracy for every sample.

A fixed eight-iteration stable window was faster and more accurate on average on the new 16-view groups. On the 64-view groups it reduced AUC@5 to 84.313. The early-exit rule is a compromise when the iteration budget is uncertain. It was selected using the 173 local SMERF camera traces. Those traces provide no depth ground truth for this calibration.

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
