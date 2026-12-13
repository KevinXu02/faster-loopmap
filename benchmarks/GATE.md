# Does the stopping rule transfer to other scenes?

The [64-view report](../results/gate-transfer.json) scores one native MapAnything
sample per scene at seed offset zero, with a limit of 32 iterations. All 30 ScanNet++
v2 and five TartanAir v2 WB scenes had 64 unique views. The four policies used
identical ordered RGB inputs within each scene.

Compare `adaptive-gate-last` with upstream `adaptive` to isolate early stopping.
Then compare `adaptive-gate` with `adaptive-gate-last` to isolate stable camera
averaging. Both dense gates stopped on the same iteration with byte-identical raw
depth in every scene. MapAnything normalizes geometry by point-cloud scale,
so a camera change can still change the scored depth error. `oneshot` measures
the combined policy, which may stop on a different iteration.

Each dataset mean gives every scene equal weight. AUC@5 deltas are percentage
points. Deltas within ±0.00001 points count as ties. Depth AbsRel values are
fractions and `delta_depth_pp` reports their difference in percentage points.
The [latency curve](../results/scale-pairs.json) subsamples 100-view draws.
Its 64-view inputs differ from these samples in every scene. The quality run
copies tensors to the CPU for hashing, so its timings are excluded.

## Reproduce the 35-scene evaluation

Follow the [MapAnything setup](README.md#mapanything-dense-n-view) and set
`CKPT` and `DATA`. From the repository root, use a fresh directory and run
the six shards sequentially or on separate GPUs of the same type. The reference
used H200 GPUs. Run the report once all 24 processes have finished.

```bash
set -e
export OPENCV_IO_ENABLE_OPENEXR=1
out=runs/gate-transfer
for i in 0 1 2 3 4 5; do
  for method in adaptive adaptive-gate-last adaptive-gate oneshot; do
    python -m benchmarks.gate_transfer_eval --checkpoint "$CKPT" \
      --data-root "$DATA" --output "$out" --index "$i" \
      --method "$method" --workers 2
  done
done
python -m benchmarks.gate_transfer "$out" "$out/report.json"
```

The report builder audits raw shard data, including ordered image IDs, RGB and
depth hashes, and dense stopping decisions. Run
`python -m pytest -q tests/test_gate_transfer.py` to check the released report
and the audit's mismatch handling without the source datasets.

## Camera stopping rule

The default camera rule checks every iteration from 5 through 31.
The first eligible check stays at 5, after the camera estimates at 3, 4 and 5.
The feature cutoff of 0.2 applies throughout the loop. With full attention,
the camera check can end the run immediately. With sparse intermediate
iterations, a decision at *k* triggers one full iteration at *k* + 1. A
decision at 31 therefore uses the entire budget. To isolate the window length, use the following optional paired
control. The shorter window is confined to this comparison.

```bash
for i in 0 1 2 3 4 5; do
  python -m benchmarks.late_exit --short-window --checkpoint "$CKPT" --data-root "$DATA" \
    --output runs/short-exit --index "$i" --workers 2
  python -m benchmarks.late_exit --checkpoint "$CKPT" --data-root "$DATA" \
    --output runs/late-exit --index "$i" --workers 2
done
python -m benchmarks.guard_transfer report --late --original runs/short-exit
```

## Eight-iteration curves and first calls

The [sampler report](../results/iteration-ablation.json) uses the timing
study's 100-image files and its evenly spaced 64-image subsets. Use the
same H200, checkpoint and persistent Triton cache setup as the component
study. Run from the repository root with the original reports in `results/`.
The trace job can run as 12 disjoint shards with indices 0 through 11 by
changing `--shards` and `--index`. Each first-call job launches a fresh
process per variant in randomized order on one GPU. The two adaptive
methods use the normal 32-iteration limit. When both are requested, the
`oneshot` control in this paired test ends camera checks at 8 and `late` uses
the production default. The other five use exactly four
iterations, with full attention in the last.

```bash
python -m benchmarks.grid_trajectory --input runs/scale-inputs \
  --output runs/grid-trajectory --checkpoint "$CKPT" --index 0 --shards 1
for i in {0..34}; do
  python -m benchmarks.components --input runs/scale-inputs \
    --output runs/stage --checkpoint "$CKPT" --index "$i" \
    --methods oneshot late fused4 avg2+full avg4+full head+full finish
done
python -m benchmarks.refinement_report
```

The seven trace methods use one policy for all eight iterations. The controls
`grid` and `grid2` retain every second row and column with zero or two initial
within-view layers. The AVGGT adaptations `avg2` and `avg4` use a layer cutoff
of nine and strides of 1 × 2 and 2 × 2 respectively. All grids keep the first
view, all special tokens, every query and the original register-only layers.
The [paper](https://arxiv.org/html/2512.02541v2) also describes optional
sampling refinements that we did not implement.

After tracing, the same process runs a separate four-iteration comparison,
with a single final camera and depth decode. It covers all seven methods
plus six variants that switch to dense attention for iteration four.
`warm` contains only these calls. `first` contains only fresh processes.
The two reports use different image draws and metrics. Do not combine
their camera or depth deltas.

## Hybrid and grids on the remaining attention heads

Use the [same cached H200 setup and 100-view inputs](README.md#first-call-speed-by-view-count)
as the scaling study. Each index launches the six methods in randomized order,
in separate processes on one GPU. Use a new output directory for each view
count. The 100-view comparison covers all five TartanAir scenes.

```bash
methods=(oneshot hybrid-only focus-hybrid focus-pool focus-grid4 focus-grid8)
for i in {0..34}; do
  python -m benchmarks.components --input runs/scale-inputs \
    --checkpoint "$CKPT" --index "$i" --methods "${methods[@]}" \
    --views 64 --output runs/mix64
done
for i in {30..34}; do
  python -m benchmarks.components --input runs/scale-inputs \
    --checkpoint "$CKPT" --index "$i" --methods "${methods[@]}" \
    --views 100 --output runs/mix100
done
python -m benchmarks.head_mix_report runs/mix64 runs/mix100
```

All six use the 32-iteration adaptive schedule with full attention in the
first and last iterations. The original by-head control must match the
prediction hashes from the scaling and component studies. Only the middle
iterations differ.

- `hybrid-only` uses the original Hybrid layer schedule on every head.
- `focus-hybrid` keeps full attention on all 55 focused heads. The rest
  follow Hybrid, including its treatment of camera and register queries.
  Hybrid already covers 37 of the 55 in its four full layers.
- `focus-pool` uses Hybrid’s patch pooling before layer index nine.
  The protected list starts at layer ten. All later layers use the same
  by-head sampler as `oneshot`.
- `focus-grid4` and `focus-grid8` replace the jittered patch samples with
  one sample per 2 × 2 or 2 × 4 tile. The offset shifts by photo and layer.
  An odd last row uses horizontal tiles of the same area. Both keep full
  attention for focused heads and special queries, and correct sample weights.

## How many early layers should pool patches?

The [100-view follow-up](../results/early-pool.json) varies the number of
global patch layers that pool similar keys and values within each image.
Each pooled layer also keeps all local patches. Layer indices 2, 6 and 9
only exchange camera and register information. They stay unchanged.

| Method | Pooled layer indices (zero-based) | Camera and register queries in pooled layers |
|---|---|---|
| `oneshot` | None | Full attention throughout |
| `pool2` | 0, 1 | Pooled |
| `pool4` | 0, 1, 3, 4 | Pooled |
| `focus-pool` | 0, 1, 3, 4, 5, 7, 8 | Pooled |
| `pool7-exact` | 0, 1, 3, 4, 5, 7, 8 | Recomputed against all keys |

All five keep full attention for the 55 focused heads, which first appear
at layer index 10. Only intermediate iterations use pooling. The initial
and final iterations, camera checks at iterations 5–31, stable camera
average and single depth decode follow the combined method.

Use the same cached inputs and checkpoint as above. Each scene runs in
randomized method order on one H200. Each measurement starts with a fresh
process and a loaded model. Timing includes the transfer of CPU RGB to the
GPU and ends after synchronization. The local scores use AUC@3 and depth
AbsRel in percent with scale fitted from camera centers.

```bash
set -e
out=runs/early-pool
for i in {0..34}; do
  python -m benchmarks.components --input runs/scale-inputs \
    --checkpoint "$CKPT" --index "$i" --views 100 --output "$out/v100" \
    --methods oneshot pool2 pool4 focus-pool pool7-exact
done
```

For the separate accuracy check, use the [MapAnything environment](README.md#mapanything-dense-n-view).
The loop below runs all ten 100-view draws for each TartanAir WB scene.
The evaluator uses AUC@5 and point-cloud scale for depth. The report checks
ordered frame IDs, RGB hashes, scorer and checkpoint against the by-head
control in [the full benchmark](../results/full.json). Draw 0 overlaps the
timing study. The other 45 sets use different selections in the same scenes.
No speed estimates use the MapAnything evaluation jobs.

```bash
set -e
export OPENCV_IO_ENABLE_OPENEXR=1
out=runs/early-pool
python -c 'from benchmarks.pool_eval import tasks; [print(*t) for t in tasks()]' > "$out/tasks.txt"
while read -r method scene offset; do
  python -m benchmarks.pool_eval --workers 2 --data-root "$DATA" \
    --checkpoint "$CKPT" --output "$out/wai/$method/$scene/$offset" \
    --method "$method" --steps 32 --scenes "$scene" --views 100 \
    --sets-per-scene 2 --seed-offset "$offset"
done < "$out/tasks.txt"
python -m benchmarks.pool_report "$out"
```
