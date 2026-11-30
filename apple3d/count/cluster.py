"""DBSCAN clustering of apple-labelled points -> one cluster per apple."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN, KMeans


def _major_axis(P):
    if len(P) < 3:
        return 0.0
    c = P - P.mean(0)
    s = np.linalg.svd(c, compute_uv=False)
    return float(4 * s[0] / np.sqrt(len(P)))  # ~ full length for a uniform distribution


def cluster_apples(P, eps, min_samples, min_points=15, split_large=False, split_factor=1.6, seed=0):
    """Returns list of dicts with centre, n_points, major axis; and per-point labels."""
    if len(P) == 0:
        return [], np.zeros(0, int)
    lab = DBSCAN(eps=eps, min_samples=min_samples, algorithm="kd_tree", n_jobs=-1).fit_predict(P)
    clusters = []
    ids = [i for i in np.unique(lab) if i >= 0]
    pts = {i: P[lab == i] for i in ids}
    pts = {i: q for i, q in pts.items() if len(q) >= min_points}
    sizes = {i: _major_axis(q) for i, q in pts.items()}
    med = float(np.median(list(sizes.values()))) if sizes else 0.0
    new_lab = np.full(len(P), -1, int)
    nid = 0
    for i, q in pts.items():
        k = 1
        if split_large and med > 0 and sizes[i] > split_factor * med:
            k = int(min(np.ceil(sizes[i] / med), 6))
        if k > 1:
            sub = KMeans(k, n_init=4, random_state=seed).fit(q)
            parts = [q[sub.labels_ == j] for j in range(k)]
            parts = [pp for pp in parts if len(pp) >= min_points] or [q]
        else:
            parts = [q]
        idx_all = np.nonzero(lab == i)[0]
        for pp in parts:
            clusters.append({"center": pp.mean(0), "n_points": int(len(pp)), "major_axis": _major_axis(pp),
                             "split": k > 1})
            if len(parts) == 1:
                new_lab[idx_all] = nid
            nid += 1
    return clusters, new_lab
