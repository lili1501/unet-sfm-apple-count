"""Baselines: naive per-frame summation and 2D frame-to-frame tracking.

Tracking associates apple instances between consecutive frames (capture order).
A homography estimated from SIFT matches (RANSAC) warps the previous frame's
instance map into the current frame; instances are linked by mask IoU with the
Hungarian algorithm. Each track counts as one apple. A homography is only exact for
planar scenes or pure rotation, which is precisely why 2D tracking struggles in
a deep canopy, and why it is a meaningful baseline for the 3D method.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .geom.two_view import match_features, sift_features
from .seg.infer import IMREAD_FLAGS
from .seg.metrics import instance_iou_matrix
from .utils import Timer, log


def load_inst(mask_dir, name):
    a = cv2.imread(str(Path(mask_dir) / f"{name}_inst.png"), cv2.IMREAD_UNCHANGED)
    return None if a is None else a.astype(np.int32)


def per_frame_sum(manifest, mask_dir):
    counts = {}
    for it in manifest["sfm_images"]:
        inst = load_inst(mask_dir, it["name"])
        if inst is not None:
            counts[it["name"]] = int(len(np.unique(inst)) - (1 if (inst == 0).any() else 0))
    return {"count": int(sum(counts.values())), "n_frames": len(counts),
            "mean_per_frame": float(np.mean(list(counts.values()))) if counts else 0.0}, counts


def _gray(path, scale):
    g = cv2.imread(str(path), IMREAD_FLAGS)
    g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def track_2d(manifest, mask_dir, cfg_b, order=None):
    items = manifest["sfm_images"] if order is None else order
    n_tracks, prev, links, breaks = 0, None, 0, 0
    per_frame_new = []
    with Timer("2D tracking"):
        for it in items:
            inst = load_inst(mask_dir, it["name"])
            if inst is None:
                continue
            g = _gray(it["path"], cfg_b.track_scale)
            pts, des = sift_features(g, 6000)
            ids = [i for i in np.unique(inst) if i > 0]
            new = len(ids)
            if prev is not None:
                pinst, ppts, pdes = prev
                m = match_features(pdes, des, 0.8)
                H = None
                if len(m) >= cfg_b.track_min_inliers:
                    H, msk = cv2.findHomography(ppts[m[:, 0]], pts[m[:, 1]], cv2.RANSAC, 4.0)
                    if H is not None and msk.sum() < cfg_b.track_min_inliers:
                        H = None
                if H is not None:
                    # homography is estimated at track_scale; masks are at their own scale
                    s_m = inst.shape[1] / g.shape[1]
                    S = np.diag([s_m, s_m, 1.0])
                    Hm = S @ H @ np.linalg.inv(S)
                    warped = cv2.warpPerspective(pinst.astype(np.float32), Hm, (inst.shape[1], inst.shape[0]),
                                                 flags=cv2.INTER_NEAREST).astype(np.int32)
                    iou = instance_iou_matrix(inst, warped)
                    if iou.size:
                        r, c = linear_sum_assignment(-iou)
                        ok = iou[r, c] >= cfg_b.track_iou
                        links += int(ok.sum())
                        new -= int(ok.sum())
                else:
                    breaks += 1
            n_tracks += new
            per_frame_new.append(new)
            prev = (inst, pts, des)
    log.info("2D tracking: %d tracks, %d links, %d sequence breaks", n_tracks, links, breaks)
    return {"count": int(n_tracks), "links": int(links), "breaks": int(breaks)}
