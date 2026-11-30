"""Failure analysis: why was each GT apple missed, and what are the false positives?"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .utils import log, update_summary


def failure_analysis(cfg, counter, out=None, radius=0.06):
    """radius must exceed an apple radius (~4 cm): cloud points lie on the fruit surface, not at its centre."""
    cc = cfg.count
    out = out or counter.run(keep_points=True)
    gt = counter.world["gt_centers"]
    xyz, av, seen, is_apple = out["xyz"], out["votes"], out["seen"], out["is_apple"]
    m = out["matches"]
    matched = np.zeros(len(gt), bool)
    if len(m):
        matched[m[:, 1]] = True
    tg = cKDTree(gt)
    nn, _ = tg.query(gt, k=2)
    tc = cKDTree(xyz)
    near = tc.query_ball_point(gt, radius)
    rows = []
    for i, idx in enumerate(near):
        idx = np.asarray(idx, int)
        r = {"gt": i, "matched": bool(matched[i]), "nn_gt_dist": float(nn[i, 1]), "n_cloud_pts": int(len(idx)),
             "n_apple_pts": int(is_apple[idx].sum()) if len(idx) else 0,
             "n_views_visible": int(seen[idx].max()) if len(idx) else 0,
             "n_views_apple": int(av[idx].max()) if len(idx) else 0}
        if not r["matched"]:
            if r["n_cloud_pts"] == 0:
                reason = "not reconstructed"
            elif r["n_views_apple"] < cc.k:
                reason = "too few apple votes (seg. miss / occlusion)"
            elif r["n_apple_pts"] < cc.min_cluster_points:
                reason = "vote ratio too low"
            else:
                reason = "lost in clustering (merged / offset)"
            r["fn_reason"] = reason
        rows.append(r)
    df = pd.DataFrame(rows)
    res = Path(cfg.paths.results)
    (res / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(res / "tables" / "gt_apple_analysis.csv", index=False)
    # false positives
    centers = out["centers"]
    mp = np.zeros(len(centers), bool)
    if len(m):
        mp[m[:, 0]] = True
    fp_rows = []
    for j in np.nonzero(~mp)[0]:
        d, i = tg.query(centers[j])
        if d < 2 * cc.match_dist:
            kind = "duplicate of a matched apple" if matched[i] else "offset from an unmatched apple"
        else:
            kind = "no apple nearby"
        fp_rows.append({"pred": int(j), "nn_gt_dist": float(d), "kind": kind,
                        "n_points": out["clusters"][j]["n_points"]})
    fdf = pd.DataFrame(fp_rows)
    fdf.to_csv(res / "tables" / "fp_analysis.csv", index=False)
    summ = {"fn_reasons": df[~df.matched].fn_reason.value_counts().to_dict() if (~df.matched).any() else {},
            "fp_kinds": fdf.kind.value_counts().to_dict() if len(fdf) else {},
            "recall_isolated": float(df[df.nn_gt_dist > 0.1].matched.mean()) if (df.nn_gt_dist > 0.1).any() else None,
            "recall_clustered": float(df[df.nn_gt_dist <= 0.1].matched.mean()) if (df.nn_gt_dist <= 0.1).any() else None,
            "frac_gt_clustered_10cm": float((df.nn_gt_dist <= 0.1).mean()),
            "median_views_visible": float(df.n_views_visible.median())}
    update_summary(cfg.paths.results, "failures", summ)
    log.info("Failure analysis: %s", summ)
    return df, fdf
