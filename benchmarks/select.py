"""Construct a *local*, deterministic SMERF camera diagnostic.

The objectives and combinations follow LoopMap Appendix L. The candidate
search, voxel scale, edge costs and orderings are local choices. This script
cannot recreate the authors' unreleased frozen benchmark selections.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import (
    connected_components,
    minimum_spanning_tree,
    shortest_path,
)
from scipy.spatial.distance import cdist

COUNTS = (2, 4, 8, 16, 24, 32, 48, 64, 96, 128)
PROFILES = ("T", "D", "X", "TD", "TX", "DX", "TDX")


def _incidence(rows):
    indices = np.concatenate(rows)
    return csr_matrix(
        (np.ones(len(indices)), indices, np.cumsum([0] + list(map(len, rows))))
    )


def geometry(capture):
    import pycolmap

    model = pycolmap.Reconstruction(capture / "sparse/0")
    frames = sorted(
        (f for f in model.images.values() if f.num_points3D),
        key=lambda f: f.name,
    )
    xyz = {i: p.xyz for i, p in model.points3D.items()}
    points = np.array(list(xyz.values()))
    centers = np.array([f.projection_center() for f in frames])
    directions = np.array(
        [f.cam_from_world().rotation.matrix()[2] for f in frames]
    )
    # Sparse SfM has arbitrary scale. Approximate the scene volume by
    # discretizing the camera trajectory diameter into 64 bins.
    distance = cdist(centers, centers)
    bins = np.floor(points * (64 / distance.max())).astype(np.int64)
    _, cells = np.unique(bins, axis=0, return_inverse=True)
    lookup = {key: i for i, key in enumerate(xyz)}
    tracks = [
        np.array([lookup[p.point3D_id] for p in f.get_observation_points2D()])
        for f in frames
    ]
    incidence = _incidence(tracks)
    overlap = (incidence @ incidence.T).toarray()
    overlap /= np.sqrt(np.outer(overlap.diagonal(), overlap.diagonal()))
    np.fill_diagonal(overlap, 0)
    overlap[overlap < 0.1] = 0
    voxel = _incidence([np.unique(cells[t]) for t in tracks])
    # 0.05 is in the reconstruction's units, not known metres.
    duplicate = (distance < 0.05) & (
        (directions @ directions.T) > np.cos(np.deg2rad(5))
    )
    shared = (voxel @ voxel.T).toarray() > 0
    np.fill_diagonal(shared, False)
    return frames, overlap, voxel, distance, duplicate, shared


def objectives(ids, weights, voxel, distance, duplicate, shared):
    sub = np.ix_(ids, ids)
    w = weights[sub]
    costs = np.divide(1.0, w, out=np.zeros_like(w), where=w > 0)
    dist = shortest_path(costs, directed=False)
    bottleneck = -minimum_spanning_tree(-w).data.max()
    traversal = dist.max(1).min() * bottleneck
    v = voxel[ids].indices
    _, frequencies = np.unique(v, return_counts=True)
    extent = len(frequencies)
    r2, r4 = [np.count_nonzero(frequencies >= k) for k in (2, 4)]
    compact = 1 - (distance[sub].max() / distance.max()) ** 2
    different = 1 - (shared[sub] & duplicate[sub]).sum() / max(
        1, shared[sub].sum()
    )
    density = (
        (2 * r2 + r4) ** 2
        / (9 * extent * voxel.shape[1])
        * (1 + compact)
        * (1 + different)
        / 4
    )
    return np.array([traversal, density, extent])


def candidates(weights, distance, n, rng):
    graph = csr_matrix(weights)
    _, labels = connected_components(graph, directed=False)
    pool = np.flatnonzero(labels == np.bincount(labels).argmax())
    if len(pool) < n:
        raise ValueError("Insufficient connected views")
    g = graph[pool][:, pool]
    d, parent = shortest_path(
        g, unweighted=True, directed=False, return_predecessors=True
    )
    a, b = np.unravel_index(d.argmax(), d.shape)
    spine = [b]
    while spine[-1] != a:
        spine.append(parent[a, spine[-1]])
    for i in range(42):
        start = int(rng.choice(pool))
        mode = i % 3
        ids = pool[spine[:n]].tolist() if i == 0 else [start]
        strength = weights[ids].max(0)
        far = distance[ids].min(0)
        while len(ids) < n:
            strength[ids] = 0
            possible = np.flatnonzero(strength > 0)
            if mode == 0:
                quality = distance[ids[0], possible] + far[possible]
            elif mode == 1:
                quality = strength[possible] + weights[ids[0], possible]
            else:
                quality = far[possible]
            # Seeded random search along several strong candidate edges.
            top = np.argsort(-quality, kind="stable")[: 1 + i // 5]
            nxt = int(possible[rng.choice(top)])
            ids.append(nxt)
            strength = np.maximum(strength, weights[nxt])
            far = np.minimum(far, distance[nxt])
        yield np.array(ids)


def orderings(ids, weights):
    """Follow strong edges greedily, then reserve a neighbor for the end."""

    def walk(last=None):
        seq = [int(ids[0])]
        left = set(ids.tolist()) - set(seq)
        if last is not None:
            left.remove(last)
        while left:
            nxt = max(
                left,
                key=lambda j: (weights[seq[-1], j], weights[seq, j].max(), -j),
            )
            seq.append(nxt)
            left.remove(nxt)
        if last is not None:
            seq.append(last)
        return seq

    neighbor = int(ids[1:][np.argmax(weights[ids[0], ids[1:]])])
    return {"coherent": walk(), "return": walk(neighbor)}


def select(capture, seed):
    frames, weights, *info = geometry(capture)
    names = [f.name for f in frames]
    result = {
        "seed": seed,
        "images_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
        "sets": [],
    }
    for n in COUNTS:
        rng = np.random.default_rng(seed + n)
        candidate = list(candidates(weights, info[1], n, rng))
        scores = np.stack(
            [objectives(ids, weights, *info) for ids in candidate]
        )
        scores /= scores.max(0).clip(min=1e-15)
        for label in PROFILES:
            cols = ["TDX".index(c) for c in label]
            pool = scores[:, cols]
            best = max(
                range(len(pool)), key=lambda j: (pool[j].min(), pool[j].mean())
            )
            ids = candidate[best]
            W = weights[np.ix_(ids, ids)]
            hops = shortest_path(W, directed=False, unweighted=True)
            if not np.isfinite(hops).all():
                raise ValueError("Disconnected selection")
            for order, idx in orderings(ids, weights).items():
                perm = [ids.tolist().index(j) for j in idx]
                result["sets"].append(
                    dict(
                        views=n,
                        profile=label,
                        order=order,
                        indices=idx,
                        radius=int(hops.max(1).min()),
                        density=float((W > 0).sum() / (n * (n - 1))),
                        hops=hops[np.ix_(perm, perm)].astype(int).tolist(),
                    )
                )
        print(n, "views", len(result["sets"]), "sets", flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    chosen = select(args.capture, args.seed)
    args.output.write_text(json.dumps(chosen, allow_nan=False) + "\n")
