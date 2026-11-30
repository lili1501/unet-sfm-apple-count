"""Polygon rasterisation and the U-Net border weight map (Ronneberger et al., 2015)."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi


def polygons_to_instances(polys, h, w, scale=1.0):
    """Rasterise polygons into a uint16 instance map (later polygons overwrite earlier ones)."""
    inst = np.zeros((h, w), np.uint16)
    for i, p in enumerate(polys, start=1):
        pts = np.round(np.asarray(p, np.float64) * scale).astype(np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(inst, [pts], int(i))
    # relabel consecutively (drop fully-overwritten instances)
    ids = np.unique(inst)
    ids = ids[ids > 0]
    lut = np.zeros(int(inst.max()) + 1, np.uint16)
    lut[ids] = np.arange(1, len(ids) + 1)
    return lut[inst]


def binary_target(inst, separate_touching=True):
    """Foreground mask; touching instances get a 1-px background gap as in the U-Net paper."""
    fg = inst > 0
    if separate_touching:
        mx = ndi.maximum_filter(inst, size=3)
        tmp = inst.astype(np.int32)
        tmp[tmp == 0] = 1 << 30
        mn = ndi.minimum_filter(tmp, size=3)
        # a foreground pixel touching another instance id (not background)
        other = ((mx != inst) & (mx > 0)) | ((mn != inst) & (mn != (1 << 30)))
        fg = fg & ~other
    return fg.astype(np.uint8)


def border_weight_map(inst, target, w0=10.0, sigma=5.0, class_w=(1.0, 1.0)):
    """w(x) = w_c(x) + w0 * exp(-(d1(x) + d2(x))^2 / (2 sigma^2)) on background pixels.

    d1, d2 are distances to the nearest and second-nearest instance. Only instances
    whose bounding box lies within a local window are considered for speed.
    """
    h, w = inst.shape
    wc = np.where(target > 0, class_w[1], class_w[0]).astype(np.float32)
    ids = np.unique(inst)
    ids = ids[ids > 0]
    if len(ids) < 2:
        return wc
    reach = int(np.ceil(3 * sigma)) + 2  # beyond this the term is negligible
    d1 = np.full((h, w), np.inf, np.float32)
    d2 = np.full((h, w), np.inf, np.float32)
    objs = ndi.find_objects(inst)
    for i in ids:
        sl = objs[i - 1]
        if sl is None:
            continue
        y0, y1 = max(sl[0].start - reach, 0), min(sl[0].stop + reach, h)
        x0, x1 = max(sl[1].start - reach, 0), min(sl[1].stop + reach, w)
        sub = inst[y0:y1, x0:x1] != i
        d = cv2.distanceTransform(sub.astype(np.uint8), cv2.DIST_L2, 5)
        a, b = d1[y0:y1, x0:x1], d2[y0:y1, x0:x1]
        closer = d < a
        b[:] = np.where(closer, a, np.minimum(b, d))
        a[:] = np.where(closer, d, a)
    bw = w0 * np.exp(-((d1 + d2) ** 2) / (2 * sigma ** 2))
    bw[~np.isfinite(bw)] = 0
    bw[target > 0] = 0
    return (wc + bw).astype(np.float32)
