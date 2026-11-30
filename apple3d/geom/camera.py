"""Pinhole camera model with COLMAP distortion models, implemented from scratch.

Projection:  x = K [R | t] X  followed by lens distortion in normalised coordinates.
Pixel convention follows COLMAP: the centre of the top-left pixel is (0.5, 0.5),
so integer pixel index = floor(u).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class Camera:
    model: str
    width: int
    height: int
    params: np.ndarray

    @property
    def fx(self):
        return self.params[0]

    @property
    def fy(self):
        return self.params[1] if self.model in ("PINHOLE", "OPENCV", "FULL_OPENCV") else self.params[0]

    @property
    def cx(self):
        return self.params[2] if self.model in ("PINHOLE", "OPENCV", "FULL_OPENCV") else self.params[1]

    @property
    def cy(self):
        return self.params[3] if self.model in ("PINHOLE", "OPENCV", "FULL_OPENCV") else self.params[2]

    @property
    def K(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def dist_coeffs(self):
        """(k1, k2, p1, p2, k3) in OpenCV order."""
        p = self.params
        if self.model in ("SIMPLE_PINHOLE", "PINHOLE"):
            return np.zeros(5)
        if self.model == "SIMPLE_RADIAL":
            return np.array([p[3], 0, 0, 0, 0])
        if self.model == "RADIAL":
            return np.array([p[3], p[4], 0, 0, 0])
        if self.model == "OPENCV":
            return np.array([p[4], p[5], p[6], p[7], 0])
        if self.model == "FULL_OPENCV":  # k1 k2 p1 p2 k3 (k4..k6 ignored -> warn upstream)
            return np.array([p[4], p[5], p[6], p[7], p[8]])
        raise NotImplementedError(self.model)

    # ---------------------------------------------------------------- distortion
    @staticmethod
    def _distort(x, y, d):
        k1, k2, p1, p2, k3 = [float(v) for v in d]
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return xd, yd

    def undistort_normalized(self, xd, yd, iters=20):
        """Invert the distortion by fixed-point iteration (numpy)."""
        d = self.dist_coeffs()
        x, y = xd.copy(), yd.copy()
        for _ in range(iters):
            xx, yy = self._distort(x, y, d)
            x, y = x - (xx - xd), y - (yy - yd)
        return x, y

    def pixel_to_normalized(self, uv):
        xd = (uv[:, 0] - self.cx) / self.fx
        yd = (uv[:, 1] - self.cy) / self.fy
        x, y = self.undistort_normalized(xd, yd)
        return np.stack([x, y], 1)

    def max_radius2(self, margin=1.15):
        """Squared normalised radius of the image corners (undistorted), times a margin.

        Polynomial distortion is only valid inside the field of view: for large r the factor
        (1 + k1 r^2 + ...) can change sign and fold far-away points back into the image."""
        if getattr(self, "_rmax2", None) is None:
            uv = np.array([[0, 0], [self.width, 0], [0, self.height], [self.width, self.height],
                           [self.width / 2, 0], [0, self.height / 2], [self.width, self.height / 2],
                           [self.width / 2, self.height]], float)
            xn = self.pixel_to_normalized(uv)
            self._rmax2 = float(np.max(np.sum(xn ** 2, 1)) * margin ** 2)
        return self._rmax2

    def project(self, X, R, t):
        """X (N,3) world points (torch or numpy), R (3,3), t (3,). Returns u, v, depth.
        Points outside the valid field of view get depth -1 (callers treat depth <= 0 as invalid)."""
        is_t = isinstance(X, torch.Tensor)
        if is_t:
            R_ = torch.as_tensor(R, dtype=X.dtype, device=X.device)
            t_ = torch.as_tensor(t, dtype=X.dtype, device=X.device)
            Xc = X @ R_.T + t_
        else:
            Xc = X @ np.asarray(R).T + np.asarray(t)
        z = Xc[:, 2]
        zs = z.clamp_min(1e-9) if is_t else np.maximum(z, 1e-9)
        x, y = Xc[:, 0] / zs, Xc[:, 1] / zs
        outside = (x * x + y * y) > self.max_radius2()
        xd, yd = self._distort(x, y, self.dist_coeffs())
        if is_t:
            z = torch.where(outside, torch.full_like(z, -1.0), z)
        else:
            z = np.where(outside, -1.0, z)
        return self.fx * xd + self.cx, self.fy * yd + self.cy, z


@dataclass
class View:
    name: str
    camera: Camera
    R: np.ndarray       # world -> camera rotation
    t: np.ndarray       # world -> camera translation
    meta: dict = field(default_factory=dict)

    @property
    def center(self):
        return -self.R.T @ self.t

    def to_dict(self):
        c = self.camera
        return {"name": self.name, "model": c.model, "width": c.width, "height": c.height,
                "params": np.asarray(c.params).tolist(), "R": self.R.tolist(), "t": self.t.tolist(), **self.meta}

    @staticmethod
    def from_dict(d):
        cam = Camera(d["model"], int(d["width"]), int(d["height"]), np.asarray(d["params"], float))
        meta = {k: v for k, v in d.items() if k not in ("name", "model", "width", "height", "params", "R", "t")}
        return View(d["name"], cam, np.asarray(d["R"], float), np.asarray(d["t"], float), meta)


def apply_similarity(views, s, Rs, ts):
    """World change X' = s Rs X + ts. Returns new views with R' = R Rs^T, t' = s t - R' ts."""
    out = []
    for v in views:
        R2 = v.R @ Rs.T
        t2 = s * v.t - R2 @ ts
        out.append(View(v.name, v.camera, R2, t2, dict(v.meta)))
    return out


def rotation_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
