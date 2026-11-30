"""Probability map -> apple instances (connected components or marker watershed)."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


def _remove_small(lab, min_area):
    if lab.max() == 0:
        return lab
    areas = np.bincount(lab.ravel())
    keep = areas >= min_area
    keep[0] = False
    lut = np.zeros(len(areas), np.int32)
    lut[keep] = np.arange(1, keep.sum() + 1)
    return lut[lab]


def instances_from_prob(prob, threshold=0.5, method="watershed", min_area=30, min_distance=7):
    mask = prob >= threshold
    mask = ndi.binary_opening(mask, iterations=1)
    cc, n = ndi.label(mask)
    if n == 0 or method == "cc":
        return _remove_small(cc, min_area).astype(np.int32)
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    dist = cv2.GaussianBlur(dist, (0, 0), 1.0)
    peaks = peak_local_max(dist, min_distance=min_distance, threshold_abs=1.5, labels=cc, exclude_border=False)
    markers = np.zeros_like(cc)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    # components without a peak (tiny blobs) keep a marker of their own
    no_peak = np.setdiff1d(np.arange(1, n + 1), np.unique(cc[markers > 0]))
    for j, c in enumerate(no_peak, start=len(peaks) + 1):
        ys, xs = np.nonzero(cc == c)
        markers[ys[len(ys) // 2], xs[len(xs) // 2]] = j
    lab = watershed(-dist, markers, mask=mask)
    return _remove_small(lab, min_area).astype(np.int32)
