"""Multi-view mask voting with an occlusion (z-buffer) test.

For every 3D point and every view we project with our own camera model
(x = K[R|t]X + distortion). A view *sees* the point if it projects inside the
image, in front of the camera and (optionally) is not occluded according to a
coarse z-buffer built from the same cloud. A view *votes apple* if it sees the
point and the point lands on an apple pixel of that view's U-Net mask.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from ..utils import Timer, log


class MaskStore:
    """Lazily loads (and optionally caches) per-view binary apple masks."""

    def __init__(self, mask_dir, threshold=0.5, cache=True, kind="prob"):
        self.dir, self.thr, self.cache, self.kind = Path(mask_dir), threshold, cache, kind
        self._c = {}

    def has(self, name):
        return (self.dir / f"{name}_{self.kind}.png").exists()

    def get(self, name):
        if name in self._c:
            return self._c[name]
        p = self.dir / f"{name}_{self.kind}.png"
        a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if a is None:
            raise FileNotFoundError(p)
        m = (a >= self.thr * 255) if self.kind == "prob" else (a > 0)
        if self.cache:
            self._c[name] = m
        return m


def _zbuffer(cell, z, valid, hc, wc, device):
    zb = torch.full((hc * wc,), float("inf"), device=device)
    zb.scatter_reduce_(0, cell[valid], z[valid], reduce="amin")
    return zb


@torch.no_grad()
def vote(points, views, masks: MaskStore, cfg_count, device, visibility=None, pose_perturb=None):
    """Returns per-point (apple_votes, visible_views) as int32 numpy arrays."""
    visibility = cfg_count.visibility if visibility is None else visibility
    X = torch.as_tensor(points, dtype=torch.float32, device=device)
    n = len(X)
    apple = torch.zeros(n, dtype=torch.int32, device=device)
    seen = torch.zeros(n, dtype=torch.int32, device=device)
    used = 0
    with Timer(f"voting over {len(views)} views ({n} pts, visibility={visibility})"):
        for v in views:
            if not masks.has(v.name):
                continue
            m = masks.get(v.name)
            mh, mw = m.shape
            sx, sy = mw / v.camera.width, mh / v.camera.height
            if abs(sx - sy) > 0.02:
                raise ValueError(f"Mask/camera aspect mismatch for {v.name}: mask {mw}x{mh}, camera "
                                 f"{v.camera.width}x{v.camera.height} (EXIF rotation?)")
            R, t = (v.R, v.t) if pose_perturb is None else pose_perturb(v)
            u, vv, z = v.camera.project(X, R, t)
            px = torch.floor(u * sx).long()
            py = torch.floor(vv * sy).long()
            valid = (z > 0.05) & (px >= 0) & (py >= 0) & (px < mw) & (py < mh)
            if visibility:
                ds = cfg_count.zbuf_down
                hc, wc = (mh + ds - 1) // ds, (mw + ds - 1) // ds
                cell = (py.clamp(0, mh - 1) // ds) * wc + (px.clamp(0, mw - 1) // ds)
                zb = _zbuffer(cell, z, valid, hc, wc, device)
                valid &= z <= zb[cell] + cfg_count.depth_tol
            mt = torch.from_numpy(m).to(device)
            hit = torch.zeros_like(valid)
            idx = valid.nonzero(as_tuple=True)[0]
            hit[idx] = mt[py[idx], px[idx]]
            seen += valid.int()
            apple += hit.int()
            used += 1
    log.info("Voting used %d views", used)
    return apple.cpu().numpy(), seen.cpu().numpy()


def label_apple_points(apple_votes, seen, k, min_ratio):
    ratio = apple_votes / np.maximum(seen, 1)
    return (apple_votes >= k) & (ratio >= min_ratio)
