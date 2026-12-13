"""Test the absolute camera exit threshold at 64 views.

After the OneShot runs from GATE.md, repeat once per index 0 through 5
using the same releases, checkpoint and environment. Then run the report.

    python -m benchmarks.guard_transfer run --index "$i" --workers 2 \\
        --checkpoint "$WEIGHTS" --data-root "$WAI" --output runs/guard-transfer
    python -m benchmarks.guard_transfer report

Use iteration counts for this comparison. Both runs hash input RGB and
output depth within the WAI adapter, so its elapsed time includes transfers.
"""

import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
from unittest.mock import patch

from . import gate_transfer_eval


# Preserve the exact source bytes fingerprinted in the six run manifests.
# isort: off
def no_absolute_cap(cameras, size_hw, signals):
    """Same camera gate as may_exit, with +infinity in place of 0.8."""
    import torch
    from faster_loopmap.ensemble.window import suffix_length

    if len(signals) < 4 or len(signals) > 7 or len(cameras) < 3:
        return False
    if not 0 <= signals[-1] <= min(math.inf, 1.1 * signals[-2]):
        return False
    return suffix_length(torch.cat(cameras[-3:]), size_hw, "stable") == 3


# isort: on
def variant_hash():
    return hashlib.sha256(
        inspect.getsource(no_absolute_cap).encode()
    ).hexdigest()


def run(args):
    from faster_loopmap import stack

    args.method = "oneshot"
    # The stack imports may_exit by name. Replace this one binding only.
    with patch.object(stack, "may_exit", no_absolute_cap):
        gate_transfer_eval.run(args)
    audit_path = args.output / "audit.json"
    audit = json.loads(audit_path.read_text())
    audit["no_absolute_cap_sha256"] = variant_hash()
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")


POLICIES = ("oneshot", "no_absolute_cap")


def read_shard(root, index, variant):
    from .exit_report import paired_records
    from .report import load, read_run

    path = root / str(index) / "oneshot"
    expected = gate_transfer_eval.cohort()[index :: gate_transfer_eval.SHARDS]
    meta, rows, _ = read_run(path, 64, expected, 1, "oneshot", 32)
    audit = load(path / "audit.json")
    if load(path / "run.json")["seed_offset"] != 0 or audit.get(
        "no_absolute_cap_sha256"
    ) != (variant_hash() if variant else None):
        raise ValueError(f"Unexpected variant or sampling offset in {path}")
    meta["gate_transfer_sha256"] = audit["gate_transfer_sha256"]
    for row, checks, metrics in zip(
        rows, audit["hashes"], paired_records(path, rows), strict=True
    ):
        steps = row["passes"]
        signals = row["signals"]
        reason = row["exit_reason"]
        if (
            len(signals) != steps - 1
            or not all(map(math.isfinite, signals))
            or row["stopped"] != (reason != "cap")
            or reason not in ("latent", "camera", "cap")
            or (reason == "cap" and steps != 32)
            or (
                reason == "camera"
                and not (
                    6 <= steps <= 9
                    and 0 <= signals[-2] <= 1.1 * signals[-3]
                    and (variant or signals[-2] <= 0.8)
                )
            )
        ):
            raise ValueError(f"Invalid stopping history for {row['scene']}")
        row["rgb_sha256"] = checks["rgb"]
        row["values"] = dict(
            passes=steps,
            exit_reason=reason,
            decision_residual=signals[-2],
            averaged_cameras=row["averaged_cameras"],
            depth_sha256=checks["depth"],
            **metrics,
        )
    return meta, rows


def audit_sources(original, variant):
    """The earlier adapter predates the disabled optional RGB logging hook."""
    if original == variant:
        return "identical"
    package = Path(__file__).resolve().parents[1] / "faster_loopmap"
    prefix = b"".join(
        p.read_bytes()
        for p in sorted(package.glob("*.py"))
        if p.name != "cli.py"
    )
    source = Path(__file__).with_name("evaluate.py").read_bytes()
    disabled = b"""        if self.hash_rgb:
            record["rgb_sha256"] = hashlib.sha256(
                images.detach().cpu().contiguous().numpy()
            ).hexdigest()
"""
    old = source.replace(b"    hash_rgb = False\n\n", b"").replace(
        disabled, b""
    )
    if (
        hashlib.sha256(prefix + old).hexdigest() != original
        or hashlib.sha256(prefix + source).hexdigest() != variant
    ):
        raise ValueError("Unexpected change in model code or adapter")
    return "Only the disabled hash_rgb=False logging hook was added."


def summary(scenes):
    from .gate_transfer import average, paired

    methods = {}
    for method in POLICIES:
        samples = [s["methods"][method] for s in scenes]
        methods[method] = dict(
            **average(samples), total_passes=sum(r["passes"] for r in samples)
        )
    return dict(
        count=len(scenes),
        changed=sum(s["passes_saved"] > 0 for s in scenes),
        methods=methods,
        no_absolute_cap_minus_oneshot=paired(scenes, *reversed(POLICIES)),
    )


def build(original, variant):
    from .report import NAMES, identifiers

    scene_rows = {}
    metadata = {}
    for index in range(gate_transfer_eval.SHARDS):
        rows = []
        for key, root in zip(POLICIES, (original, variant), strict=True):
            info, items = read_shard(root, index, key == POLICIES[1])
            if metadata.setdefault(key, info) != info:
                raise ValueError(f"Inconsistent shard metadata in {root}")
            rows.append(items)
        if identifiers(rows[0]) != identifiers(rows[1]):
            raise ValueError(f"Different image ordering in shard {index}")
        for base, alt in zip(*rows, strict=True):
            label = f"{NAMES[base['dataset']]}/{base['scene']}"
            n = alt["passes"]
            saved = base["passes"] - n
            if (
                label in scene_rows
                or base["rgb_sha256"] != alt["rgb_sha256"]
                or saved < 0
                or alt["signals"][:-1] != base["signals"][: n - 2]
            ):
                raise ValueError(
                    f"Input or shared sparse trajectory mismatch for {label}"
                )
            if saved:
                if alt["exit_reason"] != "camera" or alt["signals"][-2] <= 0.8:
                    raise ValueError(f"Unexplained change for {label}")
            elif (
                base["signals"] != alt["signals"]
                or base["values"] != alt["values"]
            ):
                raise ValueError(f"Same stop but different outputs for {label}")
            scene_rows[label] = dict(
                scene=base["scene"],
                unique_views=base["unique_views"],
                size_hw=base["size_hw"],
                rgb_sha256=base["rgb_sha256"],
                passes_saved=saved,
                methods=dict(
                    oneshot=base["values"], no_absolute_cap=alt["values"]
                ),
            )
    if sorted(scene_rows) != gate_transfer_eval.cohort():
        raise ValueError("Wrong cohort")
    codes = {k: m.pop("code_sha256") for k, m in metadata.items()}
    if metadata["oneshot"] != metadata["no_absolute_cap"]:
        raise ValueError("Different checkpoint, stack, evaluator or hardware")
    keys = sorted(scene_rows)
    all_rows = [scene_rows[k] for k in keys]
    changed = [s for s in all_rows if s["passes_saved"]]
    datasets = {}
    for key in gate_transfer_eval.DATASETS:
        rows = [scene_rows[k] for k in keys if k.startswith(key + "/")]
        datasets[key] = dict(**summary(rows), scenes=rows)
    return dict(
        metadata=dict(
            **metadata["oneshot"],
            code_sha256=codes,
            no_absolute_cap_sha256=variant_hash(),
            adapter_comparison=audit_sources(*codes.values()),
            policy=(
                "Remove the absolute 0.8 limit. Keep the 1.1 ratio and "
                "three stable cameras on passes 5–8, then one dense pass."
            ),
            aggregation=(
                "One set per scene. Equal scene weights. WAI pose AUC in "
                "percent, AbsRel as fractions. Pass counts include the "
                "dense finish."
            ),
        ),
        views=64,
        max_steps=32,
        seed_offset=0,
        sets_per_scene=1,
        ordered_rgb_sha256=hashlib.sha256(
            "".join(s["rgb_sha256"] for s in all_rows).encode()
        ).hexdigest(),
        checked=dict(
            identical_ordered_inputs=True,
            identical_shared_sparse_signals=True,
            identical_same_stop_depth_and_metrics=True,
        ),
        **summary(all_rows),
        changed_only=summary(changed) if changed else None,
        changed_scenes=[k for k in keys if scene_rows[k]["passes_saved"]],
        datasets=datasets,
    )


def report_result(args):
    result = build(args.original, args.variant)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["methods"])
    print(result["no_absolute_cap_minus_oneshot"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    command = commands.add_parser("run")
    for key in ("output", "data-root", "checkpoint"):
        command.add_argument(f"--{key}", required=True, type=Path)
    command.add_argument(
        "--index",
        type=int,
        choices=range(gate_transfer_eval.SHARDS),
        required=True,
    )
    command.add_argument("--workers", type=int, default=2)
    report = commands.add_parser("report")
    report.add_argument(
        "--original", type=Path, default=Path("runs/gate-transfer")
    )
    report.add_argument(
        "--variant", type=Path, default=Path("runs/guard-transfer")
    )
    report.add_argument(
        "--output", type=Path, default=Path("results/guard-transfer.json")
    )
    args = parser.parse_args()
    if args.action == "run":
        run(args)
    else:
        report_result(args)
