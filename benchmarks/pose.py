"""Pose-only diagnostics on calibrated SMERF sets. Angles are in degrees."""

import numpy as np


def relative(poses, i, j):
    rotation = poses[:, :3, :3]
    centers = poses[:, :3, 3]
    into_j = rotation[j].transpose(0, 2, 1)
    shift = np.einsum("nij,nj->ni", into_j, centers[i] - centers[j])
    norm = np.linalg.norm(shift, axis=1)
    return into_j @ rotation[i], shift / np.maximum(1e-30, norm[:, None]), norm


def aligned_center_error(estimate, truth):
    """Mean center error after fitting one positive similarity transform."""
    if len(truth) == 2:
        return 0.0
    x = estimate - estimate.mean(0)
    y = truth - truth.mean(0)
    u, s, vh = np.linalg.svd(x.T @ y)
    sign = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vh))])
    scale = (s @ sign) / max(1e-30, np.sum(x * x))
    aligned = scale * x @ (u * sign) @ vh
    err = np.linalg.norm(aligned - y, axis=1).mean()
    distances = np.linalg.norm(y[None, :] - y[:, None], axis=-1)
    return 100 * np.mean(err / distances.mean(axis=1))


class PoseScore:
    """All ordered pairs, plus a diagnostic on the most distant decile."""

    def __init__(self, truth, hops):
        self.truth = truth.astype(np.float64)
        self.i, self.j = np.where(~np.eye(len(truth), dtype=bool))
        self.rot, self.dir, baseline = relative(self.truth, self.i, self.j)
        centers = self.truth[:, :3, 3]
        radius = np.median(np.linalg.norm(centers - centers.mean(0), axis=1))
        self.translate = baseline > radius * np.tan(np.deg2rad(0.5))
        distance = hops[self.i, self.j]
        self.far = distance >= np.quantile(distance, 0.9)

    def __call__(self, estimate):
        poses = estimate.astype(np.float64)
        if poses.shape != self.truth.shape or not np.isfinite(poses).all():
            raise ValueError("Missing or invalid camera predictions")
        rot, direction, _ = relative(poses, self.i, self.j)
        delta = rot @ self.rot.transpose(0, 2, 1)
        skew = delta - delta.transpose(0, 2, 1)
        sin = np.linalg.norm(skew, axis=(1, 2)) / np.sqrt(8)
        cos = (np.trace(delta, axis1=1, axis2=2) - 1) / 2
        orientation = np.rad2deg(np.arctan2(sin, cos))
        dot = (direction * self.dir).sum(1)
        angle = np.rad2deg(np.arccos(dot.clip(-1, 1)))
        joint = np.maximum(orientation, np.where(self.translate, angle, 0))
        return {
            **{
                f"auc{k}": 100 * np.maximum(0, 1 - joint / k).mean()
                for k in (1, 3, 5, 30)
            },
            "far_auc5": 100 * np.maximum(0, 1 - joint[self.far] / 5).mean(),
            "center_error_pct": aligned_center_error(
                poses[:, :3, 3], self.truth[:, :3, 3]
            ),
        }
