"""Replay the absolute residual guard with all other decisions held fixed.

python -m benchmarks.guard_ablation runs results/guard-ablation.json
Requires the camera-only SMERF traces and replay.json from benchmarks.replay.
Add --gallery for the four separately captured accelerated gallery traces.
"""

import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from loopmap.utils.camera import closed_form_inverse_se3, encoding_to_camera

from faster_loopmap.ensemble import may_exit
from faster_loopmap.ensemble.window import suffix_length
from faster_loopmap.inference import camera_change, camera_state

from .analyze import stop_step

LIMITS = (0.15, 0.005, 0.005)
QUALITY = ("auc3", "auc5", "far_auc5", "center_error_pct")
POLICIES = {
    "current": (0.8, True),
    "no_absolute": (None, True),
    "no_ratio": (0.8, False),
    "camera_only": (None, False),
}


def decoded_state(poses, intrinsics):
    """The decoder already expresses camera-to-world in view 0 axes."""
    centers = poses[:, :3, 3]
    centers = centers - centers.mean(0)
    radius = centers.square().sum(-1).mean().sqrt()
    return (
        poses[:, :3, :3],
        centers / radius.clamp_min(1e-8),
        intrinsics[:, (0, 1), (0, 1)],
    )


def transitions(states):
    changes = torch.stack(
        [
            camera_change(a, b)
            for a, b in zip(states[:-1], states[1:], strict=True)
        ]
    )
    good = (changes < changes.new_tensor(LIMITS)).all(1)
    return changes, (good[1:] & good[:-1]).tolist()


def decide(candidates, limit, ratio):
    for k, residual, previous in candidates:
        if limit is not None and residual > limit:
            continue
        if not ratio or residual <= 1.1 * previous:
            return k
    return None


def room(root, row):
    path = root / row["city"] / f"{row['sample']:03d}.npz"
    with np.load(path) as data:
        size = tuple(data["hw"].tolist())
        cams = torch.from_numpy(data["encoded"][2:31])
        residuals = data["signals"].reshape(-1)
        key = row["city"], tuple(data["indices"].tolist())
    scores = row["scores"]
    end = stop_step(residuals)
    if end != scores["stable-adaptive"]["steps"]:
        raise ValueError(f"Latent endpoint changed for {key}")
    signals = residuals.tolist()
    # Verify the decoded-pose convention independently before using it for
    # gallery runs. Camera states in the actual gate use raw head encodings.
    enc = list(cams.split(1))
    raw, stable = transitions([camera_state(c, size) for c in enc])
    ext, intr = encoding_to_camera(cams.float(), size)
    poses = closed_form_inverse_se3(ext.flatten(0, 1)).reshape(
        len(cams), -1, 4, 4
    )
    poses = torch.linalg.inv(poses[:, :1]) @ poses
    decoded, flags = transitions(
        [decoded_state(p, k) for p, k in zip(poses, intr, strict=True)]
    )
    if flags != stable:
        raise ValueError(f"Decoded transition decisions differ for {key}")
    candidates = []
    for k in range(5, min(32, end)):
        stable_now = suffix_length(cams[k - 5 : k - 2], size, "stable") == 3
        if stable_now != stable[k - 5]:
            raise ValueError("Unexpected camera stability test")
        if stable_now:
            candidates.append((k, signals[k - 2], signals[k - 3]))
        allowed = may_exit(enc[: k - 2], size, signals[: k - 1])
        if allowed != (decide(candidates[-1:], 0.8, True) == k):
            raise ValueError("Current gate differs from replay")
    return dict(
        **{k: row[k] for k in ("city", "sample", "radius", "views")},
        end=end,
        candidates=candidates,
        decode_error=(decoded - raw).abs().amax(0).tolist(),
        scores=scores,
    ), key


def outcome(row, rule):
    k = decide(row["candidates"], *rule)
    return row["scores"][f"stable-{k}" if k else "stable-adaptive"]


def summarize(rows, rule):
    chosen = [outcome(row, rule) for row in rows]
    baseline = [r["scores"]["adaptive-gate"] for r in rows]
    diff = {}
    for metric in ("steps", *QUALITY):
        delta = [
            x[metric] - b[metric] for x, b in zip(chosen, baseline, strict=True)
        ]
        diff[metric] = dict(
            mean=fmean(delta),
            min=min(delta),
            max=max(delta),
            higher=sum(d > 1e-5 for d in delta),
            lower=sum(d < -1e-5 for d in delta),
        )
    return dict(
        camera_exits=sum(
            x["steps"] < r["end"] for x, r in zip(chosen, rows, strict=True)
        ),
        means={k: fmean(x[k] for x in chosen) for k in ("steps", *QUALITY)},
        delta_vs_current=diff,
    )


def gallery(root, scene):
    path = (
        root
        / ("kitti/viewer" if scene == "kitti" else f"{scene}-viewer")
        / "faster"
    )
    clock = root / "kitti/trace/faster" if scene == "kitti" else path
    trace = json.loads((path / "trace.json").read_text())
    timed = json.loads((clock / "timed.json").read_text())
    for field in ("signals", "passes", "sha256"):
        if timed[field] != trace[field]:
            raise ValueError(f"Gallery trace mismatch for {scene}")
    if trace["passes"] != 32:
        raise ValueError("Expected the four full-length recordings")
    signals = timed["signals"]
    states = []
    for k in range(3, 32):
        with np.load(path / f"{k:02d}.npz") as data:
            pose = data["c2w" if scene == "kitti" else "poses"]
            states.append(
                decoded_state(
                    torch.from_numpy(pose), torch.from_numpy(data["K"])
                )
            )
    changes, stable = transitions(states)
    candidates = [
        (k, signals[k - 2], signals[k - 3])
        for k in range(5, 32)
        if stable[k - 5]
    ]
    return dict(
        residuals_5_to_31=signals[3:30],
        camera_changes_4_to_31=changes.tolist(),
        stable_pairs=[k for k, _, _ in candidates],
        **{
            f"through_{last}": {
                name: decide([c for c in candidates if c[0] <= last], *rule)
                for name, rule in POLICIES.items()
            }
            for last in (8, 16, 31)
        },
    )


@torch.inference_mode()
def report(root, include_gallery):
    torch.set_num_threads(1)
    rows, seen = [], set()
    for item in json.loads((root / "replay.json").read_text()):
        row, key = room(root / "trajectory", item)
        if (
            key in seen
            or outcome(row, POLICIES["current"])
            != row["scores"]["adaptive-gate"]
        ):
            raise ValueError(
                "Duplicate input or disagreement with published replay"
            )
        seen.add(key)
        rows.append(row)
    if len(rows) != 173:
        raise ValueError("Expected 173 unique ordered SMERF trajectories")
    changed, affected = [], []
    # A matching cutoff must accept every selected residual and reject
    # all earlier candidates that passed both other conditions.
    accepted, blocked = [], []
    for row in rows:
        before, after = [
            outcome(row, POLICIES[k]) for k in ("current", "no_absolute")
        ]
        for k, value, previous in row["candidates"]:
            if value <= 1.1 * previous and k <= before["steps"]:
                (accepted if k == before["steps"] else blocked).append(value)
        if before["steps"] != after["steps"]:
            affected.append(row)
            changed.append(
                dict(
                    **{
                        k: row[k] for k in ("city", "sample", "radius", "views")
                    },
                    residual=next(
                        v
                        for k, v, _ in row["candidates"]
                        if k == after["steps"]
                    ),
                    current=before,
                    no_absolute=after,
                )
            )
    groups = dict(
        all=rows,
        views_16_plus=[r for r in rows if r["views"] >= 16],
        hard=[r for r in rows if r["radius"] >= 7],
        long=[r for r in rows if r["views"] >= 64],
        long_hard=[r for r in rows if r["views"] >= 64 and r["radius"] >= 7],
        affected=affected,
    )
    return dict(
        protocol=dict(
            inputs=(
                "173 unique ordered Berlin and NYC calibration inputs. "
                "Dense 32-iteration camera-only traces. No depth or timing."
            ),
            exit=(
                "First eligible iteration 5–31 strictly before the original "
                "latent endpoint. Keep the same stable camera average. No "
                "extra dense finishing iteration."
            ),
            residual=(
                "Camera plus patch latent RMSE. Current guard requires "
                "residual <= 0.8 and <= 1.1 times previous. Remove the "
                "named condition only."
            ),
            changes=(
                "RMS rotation degrees, centered unit-radius camera "
                "displacement, RMS log focal ratio. Two consecutive "
                "transitions strictly below the three limits."
            ),
            limits=LIMITS,
            scores=(
                "Equal weight per input. AUC in points. Far pairs are the "
                "top graph-distance decile including ties. Hard radius >= "
                "7, long >= 64 views. Higher/lower counts ignore changes <= "
                "1e-5."
            ),
            gallery=(
                "Accelerated replays. Candidate stop decisions only, before "
                "the extra dense final iteration. No counterfactual quality "
                "inferred. The active window ends at 31."
            ),
        ),
        max_decode_discrepancy=np.max(
            [r["decode_error"] for r in rows], axis=0
        ).tolist(),
        groups={
            name: dict(
                count=len(group),
                **{p: summarize(group, rule) for p, rule in POLICIES.items()},
            )
            for name, group in groups.items()
        },
        affected=changed,
        identical_endpoints=dict(
            min_inclusive=max(accepted), max_exclusive=min(blocked)
        ),
        sweep={
            str(c) if c else "unbounded": summarize(rows, (c, True))["means"]
            for c in (0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0, None)
        },
        gallery={
            s: gallery(root, s) for s in ("berlin", "lamar", "spires", "kitti")
        }
        if include_gallery
        else {},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gallery", action="store_true")
    args = parser.parse_args()
    result = report(args.runs, args.gallery)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["groups"]["affected"]["no_absolute"])
