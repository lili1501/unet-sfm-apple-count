"""Evaluate predicted apple centres against the 1455 ground-truth apples."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


def row_frame(gt_centers):
    """Orthonormal frame (row axis, horizontal-perpendicular, up-ish) from GT apple PCA."""
    c = gt_centers.mean(0)
    _, _, Vt = np.linalg.svd(gt_centers - c, full_matrices=False)
    a = Vt[0]
    return c, Vt if np.linalg.det(Vt) > 0 else np.vstack([Vt[0], Vt[1], -Vt[2]])


def roi_mask(points, gt_centers, margin_row, margin_other):
    c, V = row_frame(gt_centers)
    g = (gt_centers - c) @ V.T
    p = (np.asarray(points) - c) @ V.T
    lo, hi = g.min(0), g.max(0)
    m = np.array([margin_row, margin_other, margin_other])
    return np.all((p >= lo - m) & (p <= hi + m), axis=1)


def match_centers(pred, gt, max_dist):
    """One-to-one Hungarian matching on Euclidean distance with a gate."""
    if len(pred) == 0 or len(gt) == 0:
        return np.zeros((0, 2), int), np.zeros(0)
    tree = cKDTree(gt)
    pairs = tree.query_ball_point(pred, max_dist)
    rows, cols = [], []
    for i, js in enumerate(pairs):
        rows += [i] * len(js)
        cols += js
    if not rows:
        return np.zeros((0, 2), int), np.zeros(0)
    # restrict the assignment to the connected sub-problem (sparse, but small enough for dense LSA)
    ur, uc = np.unique(rows), np.unique(cols)
    ri = {r: k for k, r in enumerate(ur)}
    ci = {c: k for k, c in enumerate(uc)}
    big = 1e6
    C = np.full((len(ur), len(uc)), big)
    for r, c in zip(rows, cols):
        C[ri[r], ci[c]] = np.linalg.norm(pred[r] - gt[c])
    a, b = linear_sum_assignment(C)
    ok = C[a, b] <= max_dist
    m = np.stack([ur[a[ok]], uc[b[ok]]], 1)
    return m, C[a[ok], b[ok]]


def count_metrics(pred_centers, gt_centers, max_dist):
    pred_centers = np.asarray(pred_centers).reshape(-1, 3)
    m, d = match_centers(pred_centers, gt_centers, max_dist)
    tp = len(m)
    npd, ngt = len(pred_centers), len(gt_centers)
    p = tp / max(npd, 1)
    r = tp / max(ngt, 1)
    return {"count": int(npd), "gt": int(ngt), "count_error": int(npd - ngt),
            "rel_count_error": float((npd - ngt) / max(ngt, 1)), "abs_rel_count_error": float(abs(npd - ngt) / max(ngt, 1)),
            "tp": int(tp), "fp": int(npd - tp), "fn": int(ngt - tp), "precision": float(p), "recall": float(r),
            "f1": float(2 * p * r / max(p + r, 1e-9)), "loc_err_mean": float(d.mean()) if tp else float("nan"),
            "loc_err_median": float(np.median(d)) if tp else float("nan")}, m


def segment_counts(pred_centers, gt_centers, seg_len):
    """Counts per segment along the row (a proxy for a yield map / per-tree counts)."""
    c, V = row_frame(gt_centers)
    g = (gt_centers - c) @ V[0]
    p = (np.asarray(pred_centers).reshape(-1, 3) - c) @ V[0]
    edges = np.arange(g.min(), g.max() + seg_len, seg_len)
    gh, _ = np.histogram(g, edges)
    ph, _ = np.histogram(p, edges)
    return edges, gh, ph


def r2(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ss = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - yhat) ** 2) / ss) if ss > 0 else float("nan")
