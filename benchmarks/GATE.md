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
