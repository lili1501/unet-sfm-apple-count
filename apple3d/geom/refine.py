"""Photometric refinement of each side's registration (no ground truth involved).

Cloud-to-cloud ICP against COLMAP's sparse SIFT points is limited to a few centimetres:
the sparse points are noisy and cover a different part of the scene than the dataset
cloud. A few centimetres matter here: an apple is ~7 cm across, so a 2-3 cm shift moves
its 3D points off its mask in many views and the vote ratio collapses.

The Fuji-SfM cloud is coloured and was reconstructed from the same photographs, so the
alignment can be refined directly against the images. A 7-DoF correction (rotation about
and translation of the row centre, plus log-scale) is applied to all cameras of one side,
and the mean normalised cross-correlation (NCC) between cloud intensities and image
intensities at the projected locations is maximised (occlusion handled with a z-buffer).
Optimisation runs coarse-to-fine on blurred quarter-resolution images.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

from ..utils import Timer, log
from .camera import View, rodrigues


def _load_gray(path, scale):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    return cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)


class PhotoScorer:
    def __init__(self, views, paths, xyz, rgb, device, img_scale=0.25, zcell=4, depth_tol=0.04):
        self.views, self.device, self.zcell, self.tol = views, device, zcell, depth_tol
        self.X = torch.as_tensor(xyz, dtype=torch.float32, device=device)
        g = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]).astype(np.float32)
        self.c = torch.as_tensor(g, device=device)
        self.base_scale = img_scale
        self.raw0 = [_load_gray(paths[v.name], img_scale) for v in views]
        self.set_level(1.0, 3.0)

    def set_level(self, factor, sigma):
        """Image pyramid level: factor (<= 1) of the loaded resolution, Gaussian blur sigma in px."""
        ims = [cv2.resize(im, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA) if factor < 1 else im
               for im in self.raw0]
        self.zcell = 2 if factor < 0.5 else 4
        self.imgs = [torch.as_tensor(cv2.GaussianBlur(im, (0, 0), sigma), device=self.device)[None, None]
                     for im in ims]

    def set_blur(self, sigma):
        self.set_level(1.0, sigma)

    def score(self, Xw, per_view=False):
        out = []
        for v, im in zip(self.views, self.imgs):
            H, W = im.shape[-2:]
            sx, sy = W / v.camera.width, H / v.camera.height
            u, vv, z = v.camera.project(Xw, v.R, v.t)
            u, vv = u * sx, vv * sy
            ok = (z > 0.05) & (u >= 1) & (vv >= 1) & (u < W - 1) & (vv < H - 1)
            if ok.sum() < 500:
                out.append(torch.tensor(0.0, device=self.device))
                continue
            hc, wc = (H + self.zcell - 1) // self.zcell, (W + self.zcell - 1) // self.zcell
            cell = (vv.clamp(0, H - 1).long() // self.zcell) * wc + (u.clamp(0, W - 1).long() // self.zcell)
            zb = torch.full((hc * wc,), float("inf"), device=self.device)
            zb.scatter_reduce_(0, cell[ok], z[ok], reduce="amin")
            ok &= z <= zb[cell] + self.tol
            idx = ok.nonzero(as_tuple=True)[0]
            grid = torch.stack([u[idx] / (W - 1) * 2 - 1, vv[idx] / (H - 1) * 2 - 1], -1)[None, None]
            s = F.grid_sample(im, grid, align_corners=True)[0, 0, 0]
            a = self.c[idx] - self.c[idx].mean()
            b = s - s.mean()
            out.append((a * b).sum() / (a.norm() * b.norm() + 1e-6))
        out = torch.stack(out)
        return out if per_view else out.mean()


def _apply(p, X, c0):
    """p = (rx, ry, rz [deg], tx, ty, tz [m], log-scale): X' = s R (X - c0) + c0 + t."""
    R = rodrigues(np.radians(p[:3]))
    s = float(np.exp(p[6]))
    Rt = torch.as_tensor(s * R, dtype=X.dtype, device=X.device)
    c = torch.as_tensor(c0, dtype=X.dtype, device=X.device)
    return (X - c) @ Rt.T + c + torch.as_tensor(p[3:6], dtype=X.dtype, device=X.device)


def refine_side(views, paths, xyz, rgb, device, n_views=40, max_points=1_500_000, seed=0, use_scale=True,
                pyramid=((0.125, 1.5), (0.25, 1.5), (0.5, 1.5), (1.0, 2.0), (1.0, 1.0))):
    """Return (corrected views, info). The correction is found by moving the cloud; the
    equivalent inverse transform is applied to the cameras so the cloud/GT frame is unchanged."""
    rng = np.random.default_rng(seed)
    sel = [views[i] for i in np.linspace(0, len(views) - 1, min(n_views, len(views))).round().astype(int)]
    C = np.array([v.center for v in views])
    # restrict to the part of the scene these cameras look at (within 6 m of a camera)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(C).query(xyz, distance_upper_bound=6.0)
    keep = np.isfinite(d)
    X, col = xyz[keep], rgb[keep]
    if len(X) > max_points:
        i = rng.choice(len(X), max_points, replace=False)
        X, col = X[i], col[i]
    c0 = X.mean(0)
    sc = PhotoScorer(sel, paths, X, col, device)
    Xt = sc.X
    # optimisation variables scaled so that one unit ~ 1 cm / 0.1 deg / 0.1 % scale
    scl = np.array([0.1, 0.1, 0.1, 0.01, 0.01, 0.01, 0.001])

    def f(q):
        if not use_scale:
            q = np.r_[q[:6], 0.0]
        with torch.no_grad():
            return -float(sc.score(_apply(q * scl, Xt, c0)))

    q = np.zeros(7)
    s0 = -f(q)
    hist = []
    with Timer(f"photometric refinement ({len(sel)} views, {len(X)} pts)"):
        # coarse-to-fine pyramid: at 1/8 of the loaded quarter resolution one pixel is ~2 cm at 3 m,
        # so the coarse levels have a basin of convergence of ~10-20 cm
        for factor, sigma in pyramid:
            sc.set_level(factor, sigma)
            r = minimize(f, q, method="Powell", options={"xtol": 0.05, "ftol": 1e-5, "maxfev": 1500})
            q = r.x
            hist.append({"level": factor, "blur": sigma, "ncc": -float(r.fun), "params": (q * scl).tolist()})
    sc.set_blur(1.0)
    s1 = -f(q)
    sc.set_blur(1.0)
    s_init_fine = -f(np.zeros(7))
    if not use_scale:
        q = np.r_[q[:6], 0.0]
    p = q * scl
    # cloud correction X' = s R (X - c0) + c0 + t  <=>  cameras move by the inverse transform
    R = rodrigues(np.radians(p[:3]))
    s = float(np.exp(p[6]))
    # camera sees X' through (Rv, tv): x = Rv X' + tv = Rv (s R X + (c0 - s R c0 + t)) + tv
    # absorb the similarity into the camera: a camera in a scaled world -> rescale translation
    tw = c0 - s * R @ c0 + p[3:6]
    out = []
    for v in views:
        Rn = v.R @ R
        tn = (v.R @ tw + v.t) / s
        out.append(View(v.name, v.camera, Rn, tn, dict(v.meta)))
    info = {"ncc_before": s_init_fine, "ncc_after": s1, "rot_deg": float(np.degrees(np.linalg.norm(np.radians(p[:3])))),
            "trans_cm": float(np.linalg.norm(p[3:6]) * 100), "scale": s, "params": p.tolist(), "stages": hist}
    log.info("Refined side: NCC %.4f -> %.4f, rotation %.3f deg, translation %.2f cm, scale %.5f",
             s_init_fine, s1, info["rot_deg"], info["trans_cm"], s)
    return out, info
