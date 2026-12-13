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

## How long should we check the cameras?

The [extended-window report](../results/late-exit.json) repeats the combined
policy above with the last eligible camera check moved from iteration 8 to 31.
The first eligible check stays at 5, after the camera estimates at 3, 4 and 5.
The feature cutoff of 0.2 applies throughout the loop. A decision at iteration
*k* triggers a full search at *k* + 1. At 31 the final iteration would run
anyway. To reproduce after the original six `oneshot` shards, run

```bash
for i in 0 1 2 3 4 5; do
  python -m benchmarks.late_exit --checkpoint "$CKPT" --data-root "$DATA" \
    --output runs/late-exit --index "$i" --workers 2
done
python -m benchmarks.guard_transfer report --late
```

## Eight-iteration curves and first calls

The [sampler report](../results/iteration-ablation.json) uses the timing
study's 100-image files and its evenly spaced 64-image subsets. Use the
same H200, checkpoint and persistent Triton cache setup as the component
study. Run from the repository root with the original reports in `results/`.
The trace job can run as 12 disjoint shards with indices 0 through 11 by
changing `--shards` and `--index`. Each first-call job launches a fresh
process per variant in randomized order on one GPU. The two adaptive
methods use the normal 32-iteration limit. The other five use exactly four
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
