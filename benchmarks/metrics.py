"""SfM metrics with one shared similarity alignment per sequence."""

import numpy as np


def _alignment(estimated, reference):
    # Umeyama in row-vector convention. Restrict to positive scale and SO(3).
    x = estimated - estimated.mean(0)
    y = reference - reference.mean(0)
    u, s, vt = np.linalg.svd(x.T @ y)
    sign = np.array([1, 1, np.linalg.det(u @ vt)])
    energy = np.sum(x**2)
    if energy == 0 or np.sum(y**2) == 0 or s @ sign <= 0:
        raise ValueError("Cannot align degenerate camera centers")
    scale = (s @ sign) / energy
    aligned = scale * x @ (u * sign) @ vt
    ate = np.sqrt(np.sum((aligned - y) ** 2) / np.sum(y**2))
    return float(scale), float(ate)


def _relative(poses, i, j):
    # Transform from camera i into camera j in OpenCV coordinates.
    r = poses[:, :3, :3]
    c = poses[:, :3, 3]
    rj = r[j].transpose(0, 2, 1)
    shift = np.einsum("nij,nj->ni", rj, c[i] - c[j])
    length = np.linalg.norm(shift, axis=1)
    return rj @ r[i], shift / np.maximum(1e-30, length[:, None]), length


def score(scene, c2w, intrinsics, depth):
    """Evaluate on all noncoincident pairs and available reference depths.

    AUC is the exact integral of the accuracy CDF between 0 and the
    threshold, expressed in percent. Translation directions are signed.
    Include both directions of each pair to avoid ordering effects.
    Depths use the camera-derived scale with no per-view corrections.
    """
    reference = scene["c2w"].astype(np.float64)
    c2w = c2w.astype(np.float64)
    if c2w.shape != reference.shape or len(c2w) < 3:
        raise ValueError("Need matching cameras and at least three views")
    i, j = np.triu_indices(len(c2w), 1)
    i, j = np.r_[i, j], np.r_[j, i]
    r, t, length = _relative(reference, i, j)
    re, te, _ = _relative(c2w, i, j)
    valid = length > 0
    scale, ate = _alignment(c2w[:, :3, 3], reference[:, :3, 3])

    def degrees(cosine):
        return np.rad2deg(np.arccos(np.clip(cosine[valid], -1, 1)))

    delta = (re @ r.transpose(0, 2, 1))[valid]
    cos = (np.trace(delta, axis1=1, axis2=2) - 1) / 2
    skew = delta - delta.transpose(0, 2, 1)
    sin = np.linalg.norm(skew, axis=(1, 2)) / np.sqrt(8)
    rotation = np.rad2deg(np.arctan2(sin, cos))
    translation = degrees((te * t).sum(axis=1))
    joint = np.maximum(rotation, translation)
    focal = intrinsics[:, (0, 1), (0, 1)]
    ref_focal = scene["K"][:, (0, 1), (0, 1)]
    out = dict(
        pose_pairs=int(valid.sum()),
        rotation_median_deg=float(np.median(rotation)),
        translation_median_deg=float(np.median(translation)),
        **{
            f"auc{a}_pct": float(100 * np.maximum(0, 1 - joint / a).mean())
            for a in (3, 5, 15, 30)
        },
        relative_ate_rmse=ate,
        scale=scale,
        focal_abs_rel=float(np.abs(focal / ref_focal - 1).mean()),
    )
    if "graph_distance" in scene:
        distance = scene["graph_distance"][i, j][valid]
        if not np.isfinite(distance).all():
            raise ValueError("Disconnected difficulty subset")
        far = distance >= np.quantile(distance, 0.9)
        out.update(
            far_pairs=int(far.sum()),
            far_min_hops=int(distance[far].min()),
            far_auc3_pct=float(100 * np.maximum(0, 1 - joint[far] / 3).mean()),
            far_median_deg=float(np.median(joint[far])),
            joint_p95_deg=float(np.quantile(joint, 0.95)),
        )
    d = scene["depth"]
    if d is None:
        return out
    mask = np.isfinite(d) & (d > 0)
    if not mask.any():
        raise ValueError("No reference pixels to score")
    ratio = depth[mask].astype(np.float64) * scale / d[mask]
    return dict(
        **out,
        reference_pixels=int(mask.sum()),
        depth_abs_rel=float(np.abs(ratio - 1).mean()),
        depth_delta1_pct=float(100 * ((ratio > 0.8) & (ratio < 1.25)).mean()),
    )
