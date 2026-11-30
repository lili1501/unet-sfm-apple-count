"""Sanity statistics for a registration: where do the cameras sit relative to the row?"""
from __future__ import annotations

import numpy as np

from .evaluate import row_frame


def camera_row_stats(views, gt_centers):
    """The paper reports cameras ~3 m from the tree centre; a correct registration reproduces this."""
    c, V = row_frame(gt_centers)
    C = np.array([v.center for v in views]) - c
    along = C @ V[0]
    perp = C - np.outer(along, V[0])
    d = np.linalg.norm(perp, axis=1)
    g_along = (gt_centers - c) @ V[0]
    return {"cam_dist_to_row_median_m": float(np.median(d)), "cam_dist_to_row_iqr_m":
            [float(np.percentile(d, 25)), float(np.percentile(d, 75))],
            "cam_along_row_range_m": [float(along.min()), float(along.max())],
            "gt_along_row_range_m": [float(g_along.min()), float(g_along.max())]}
