"""Synthetic orchard generator that mimics the Fuji-SfM folder layout.

Creates a short row of trees (leaf discs, trunks, textured ground) with red apple
spheres, renders it with a point-splatting z-buffer from cameras placed like the
real acquisition (both sides of the row, vertical sweeps), and writes:

  1-Mask-set/{train,val}/  tiles + VIA JSON polygons
  2-SfM-set/               image sequence (with radial distortion)
  3-3D_data/               coloured cloud TXT (UTM-like offset) + one TXT per apple
  _oracle/                 GT instance masks and cameras for every SfM image (testing only)

Usage: python tests/synthetic.py OUT_DIR [--trees 3] [--positions 15]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apple3d.geom.camera import Camera  # noqa: E402

OFFSET = np.array([336297.0, 4623494.0, 312.0])  # same order of magnitude as the real UTM frame


def _disc_points(c, n, r, spacing, rng):
    m = max(int((r / spacing) ** 2 * 3), 6)
    rr = r * np.sqrt(rng.random(m))
    th = rng.random(m) * 2 * np.pi
    u = rng.normal(size=3); u /= np.linalg.norm(u)
    a = np.cross(u, [0, 0, 1.0]); a /= np.linalg.norm(a) + 1e-9
    b = np.cross(u, a)
    return c + np.outer(rr * np.cos(th), a) + np.outer(rr * np.sin(th), b)


def build_scene(n_trees=3, spacing_trees=1.0, seed=0, apples_per_tree=35):
    rng = np.random.default_rng(seed)
    P, Cl, I = [], [], []  # points, colours, instance id (0 = not apple)
    sp = 0.004
    apples = []
    for k in range(n_trees):
        cx = 0.5 + k * spacing_trees
        # trunk
        h = rng.uniform(0, 0.8, 4000); th = rng.uniform(0, 2 * np.pi, 4000)
        P.append(np.c_[cx + 0.05 * np.cos(th), 0.05 * np.sin(th), h])
        Cl.append(np.tile([90, 60, 35], (4000, 1)) + rng.integers(-15, 15, (4000, 3)))
        I.append(np.zeros(4000, int))
        # leaves inside an ellipsoid canopy
        for _ in range(1300):
            while True:
                q = rng.uniform(-1, 1, 3)
                if np.sum(q ** 2) < 1:
                    break
            c = np.array([cx, 0, 1.6]) + q * np.array([0.55, 0.45, 0.9])
            pts = _disc_points(c, 0, rng.uniform(0.02, 0.035), sp, rng)
            g = np.array([rng.integers(30, 80), rng.integers(90, 170), rng.integers(20, 60)])
            P.append(pts); Cl.append(np.tile(g, (len(pts), 1)) + rng.integers(-12, 12, (len(pts), 3)))
            I.append(np.zeros(len(pts), int))
        # apples: mostly in the outer shell, some in touching pairs
        placed = 0
        while placed < apples_per_tree:
            while True:
                q = rng.uniform(-1, 1, 3)
                if 0.55 < np.sum(q ** 2) < 1:
                    break
            r = rng.uniform(0.035, 0.045)
            c = np.array([cx, 0, 1.6]) + q * np.array([0.55, 0.45, 0.9])
            group = [c]
            if rng.random() < 0.25:  # touching neighbour
                d = rng.normal(size=3); d /= np.linalg.norm(d)
                group.append(c + d * 2 * r * 1.02)
            for c2 in group:
                if any(np.linalg.norm(c2 - a[0]) < a[1] + r for a in apples):
                    continue
                apples.append((c2, r))
                placed += 1
    for j, (c, r) in enumerate(apples, start=1):
        n = int(4 * np.pi * r * r / sp ** 2 * 1.5)
        v = rng.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
        pts = c + r * v
        light = np.clip(v @ np.array([0.3, -0.3, 0.9]), 0, 1) * 0.6 + 0.4
        base = np.array([200, 30, 30]) * (1 - 0.3 * rng.random()) + np.array([0, 60, 0]) * rng.random()
        col = (np.outer(light, base) + rng.integers(-10, 10, (n, 3)))
        P.append(pts); Cl.append(col); I.append(np.full(n, j))
    # textured ground and two far "walls" (other rows) give SfM something static to track
    # dense ground (4 mm spacing) so it renders as a continuous textured surface
    gx = np.arange(-2, n_trees + 2, 0.004)
    gy = np.arange(-4.5, 4.5, 0.004)
    n = len(gx) * len(gy)
    g = np.c_[rng.uniform(-2, n_trees + 2, n), rng.uniform(-4.5, 4.5, n), np.zeros(n)]
    # spatially smooth (view-consistent) texture: per-point random colours would render as
    # view-dependent pixel noise and flood SIFT with unmatchable keypoints
    x, y = g[:, 0], g[:, 1]
    tex = (30 * np.sin(x * 7) * np.cos(y * 5) + 25 * np.sin(x * 23 + 3 * np.sin(y * 11))
           + 20 * np.sin(y * 41 + 2 * np.cos(x * 17)) + 15 * np.sin(x * 61 + y * 37))
    P.append(g); Cl.append(np.c_[120 + tex, 100 + tex, 70 + tex]); I.append(np.zeros(n, int))
    for ysgn in (-1, 1):
        n = 250000
        w = np.c_[rng.uniform(-2, n_trees + 2, n), np.full(n, ysgn * 5.0), rng.uniform(0, 3, n)]
        blob = (np.sin(w[:, 0] * 3.1 + ysgn) * np.sin(w[:, 2] * 4.3) > 0.3) * 80
        fine = 25 * np.sin(w[:, 0] * 19 + 2 * np.sin(w[:, 2] * 13)) * np.cos(w[:, 2] * 23)
        P.append(w); Cl.append(np.c_[60 + blob + fine, 110 + blob // 2 + fine, 50 + 0.5 * blob - fine])
        I.append(np.zeros(n, int))
    P = np.concatenate(P); Cl = np.clip(np.concatenate(Cl), 0, 255).astype(np.uint8); I = np.concatenate(I)
    return P, Cl, I, apples


def look_at(C, target):
    z = target - C; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])  # rows: camera axes in world -> world-to-camera rotation
    return R, -R @ C


def render(P, Cl, I, cam: Camera, R, t, splat=1):
    X = torch.from_numpy(P).float()
    u, v, z = cam.project(X, R, t)
    W, H = cam.width, cam.height
    px, py = torch.floor(u).long(), torch.floor(v).long()
    ok = (z > 0.1) & (px >= -splat) & (py >= -splat) & (px < W + splat) & (py < H + splat)
    idx = ok.nonzero(as_tuple=True)[0]
    px, py, z = px[idx], py[idx], z[idx]
    offs = [(dx, dy) for dx in range(-splat, splat + 1) for dy in range(-splat, splat + 1)]
    allx = torch.cat([px + dx for dx, dy in offs]); ally = torch.cat([py + dy for dx, dy in offs])
    allz = z.repeat(len(offs)); alli = idx.repeat(len(offs))
    keep = (allx >= 0) & (ally >= 0) & (allx < W) & (ally < H)
    allx, ally, allz, alli = allx[keep], ally[keep], allz[keep], alli[keep]
    cell = ally * W + allx
    zb = torch.full((H * W,), float("inf")).scatter_reduce(0, cell, allz, reduce="amin")
    win = allz <= zb[cell] + 1e-6
    img = np.zeros((H * W, 3), np.uint8); inst = np.zeros(H * W, np.int32)
    c, ii = cell[win].numpy(), alli[win].numpy()
    img[c] = Cl[ii]; inst[c] = I[ii]
    img = img.reshape(H, W, 3); inst = inst.reshape(H, W)
    empty = ~np.isfinite(zb.numpy()).reshape(H, W)
    img[empty] = (170, 200, 235)  # sky
    img = cv2.GaussianBlur(img, (3, 3), 0.6)
    noise = np.random.default_rng(int(abs(t[0]) * 1000) % 2**31).normal(0, 3, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8), inst


def instance_polygons(inst, min_area=40):
    """One polygon per visible apple: convex hull of its visible fragments, mimicking how a
    human annotator outlines a partly occluded fruit."""
    polys = []
    for i in np.unique(inst):
        if i == 0:
            continue
        m = (inst == i).astype(np.uint8)
        if m.sum() < min_area:
            continue
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.convexHull(np.concatenate(cs))[:, 0, :]
        if len(hull) >= 3:
            polys.append(hull)
    return polys


def main(out, n_trees=3, positions=15, pitches=(-20.0, 0.0, 20.0), seed=0, width=960, height=640, mask_only=False):
    out = Path(out)
    rng = np.random.default_rng(seed)
    P, Cl, I, apples = build_scene(n_trees, seed=seed)
    print(f"scene: {len(P)} points, {len(apples)} apples")
    f = (width / 2) / np.tan(np.radians(59.2 / 2))
    cam = Camera("SIMPLE_RADIAL", width, height, np.array([f, width / 2, height / 2, -0.04]))
    # ---------------- SfM sequence (west side then east side, vertical sweep at each position)
    sfm = out / "2-SfM-set"; sfm.mkdir(parents=True, exist_ok=True)
    orc = out / "_oracle"; orc.mkdir(parents=True, exist_ok=True)
    xs = np.linspace(-0.3, n_trees * 1.0 + 0.3, positions)
    views, k = [], 0
    for side in ((-1, 1) if not mask_only else ()):
        for x in (xs if side < 0 else xs[::-1]):
            for pitch in pitches:
                C = np.array([x + rng.normal(0, 0.01), side * 3.0 + rng.normal(0, 0.02), 1.7])
                tgt = np.array([x, 0, 1.7 + 3.0 * np.tan(np.radians(pitch))])
                R, t = look_at(C, tgt)
                img, inst = render(P, Cl, I, cam, R, t)
                k += 1
                name = f"_MG_{k:04d}"
                cv2.imwrite(str(sfm / f"{name}.JPG"), img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
                cv2.imwrite(str(orc / f"{name}_inst.png"), inst.astype(np.uint16))
                cv2.imwrite(str(orc / f"{name}_prob.png"), ((inst > 0) * 255).astype(np.uint8))
                views.append({"name": name, "R": R.tolist(), "t": t.tolist()})
    if not mask_only:
        json.dump({"camera": {"model": cam.model, "width": width, "height": height, "params": cam.params.tolist()},
                   "views": views}, open(orc / "cameras.json", "w"))
    print(f"rendered {k} SfM images")
    # ---------------- mask set: like Fuji-SfM, tiles cut from full images taken with the same
    # camera from the same distance as the sequence (so apple scale and context match)
    ms = out / "1-Mask-set"
    tile = 320
    ann = {"train": {}, "val": {}}
    for r_i in range(10):
        side = -1 if r_i % 2 == 0 else 1
        x = rng.uniform(0.0, n_trees * 1.0)
        pitch = rng.uniform(-20, 20)
        C = np.array([x, side * rng.uniform(2.8, 3.2), 1.7])
        R, t = look_at(C, np.array([x + rng.uniform(-0.3, 0.3), 0, 1.7 + 3.0 * np.tan(np.radians(pitch))]))
        img, inst = render(P, Cl, I, cam, R, t)
        raw_name = f"_MG_{9000 + r_i}"
        for ty in range(height // tile):
            for tx in range(width // tile):
                ti = ty * (width // tile) + tx + 1
                split = "val" if (r_i * 6 + ti) % 5 == 0 else "train"
                d = ms / ("training" if split == "train" else "validation")
                d.mkdir(parents=True, exist_ok=True)
                fname = f"{raw_name}_{ti:02d}.jpg"
                crop = img[ty * tile:(ty + 1) * tile, tx * tile:(tx + 1) * tile]
                cinst = inst[ty * tile:(ty + 1) * tile, tx * tile:(tx + 1) * tile]
                cv2.imwrite(str(d / fname), crop[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                regions = [{"shape_attributes": {"name": "polygon", "all_points_x": p[:, 0].tolist(),
                                                 "all_points_y": p[:, 1].tolist()}, "region_attributes": {}}
                           for p in instance_polygons(cinst, min_area=15)]
                ann[split][f"{fname}123"] = {"filename": fname, "size": 123, "regions": regions,
                                            "file_attributes": {}}
    for split, a in ann.items():
        d = ms / ("training" if split == "train" else "validation")
        json.dump(a, open(d / "via_region_data.json", "w"))
    if mask_only:
        return
    # ---------------- 3D data in the "UTM" frame
    d3 = out / "3-3D_data"; (d3 / "apple_annotations").mkdir(parents=True, exist_ok=True)
    sub = rng.random(len(P)) < np.where(np.abs(P[:, 2]) < 1e-6, 0.08, 0.5)
    np.savetxt(d3 / "Fuji_apple_trees_point_cloud.txt", np.c_[P[sub] + OFFSET, Cl[sub]],
               fmt="%.4f %.4f %.4f %d %d %d")
    for j, (c, r) in enumerate(apples, start=1):
        cg = c + OFFSET
        corners = np.array([[cg[0] + sx * r, cg[1] + sy * r, cg[2] + sz * r]
                            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        np.savetxt(d3 / "apple_annotations" / f"apple_{j:04d}.txt", np.vstack([cg, corners]), fmt="%.4f")
    print("done:", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--trees", type=int, default=3)
    ap.add_argument("--positions", type=int, default=15)
    ap.add_argument("--mask-only", action="store_true", help="regenerate only the 1-Mask-set")
    a = ap.parse_args()
    main(a.out, a.trees, a.positions, mask_only=a.mask_only)
