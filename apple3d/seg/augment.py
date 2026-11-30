"""Augmentation, including the coarse-grid elastic deformation used in the U-Net paper."""
from __future__ import annotations

import cv2
import numpy as np


def elastic_deform(arrays, interps, rng, grid=3, sigma=10.0):
    """Random displacement vectors on a coarse grid (std `sigma` px), bicubically upsampled
    to a smooth per-pixel field and applied to every array with the given interpolation."""
    h, w = arrays[0].shape[:2]
    coarse = rng.normal(0.0, sigma, size=(2, grid, grid)).astype(np.float32)
    dx = cv2.resize(coarse[0], (w, h), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(coarse[1], (w, h), interpolation=cv2.INTER_CUBIC)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = xx + dx, yy + dy
    return [cv2.remap(a, mx, my, interpolation=it, borderMode=cv2.BORDER_REFLECT_101) for a, it in zip(arrays, interps)]


def color_jitter(img, rng):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-4, 4)) % 180       # small hue shift (apples stay red)
    hsv[..., 1] *= rng.uniform(0.8, 1.2)
    hsv[..., 2] *= rng.uniform(0.75, 1.25)
    out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
    if rng.random() < 0.2:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


def augment(img, target, weight, rng, crop, elastic=True, grid=3, sigma=10.0, jitter=True):
    h, w = target.shape
    if crop and crop < min(h, w):
        y = rng.integers(0, h - crop + 1)
        x = rng.integers(0, w - crop + 1)
        img, target, weight = img[y:y + crop, x:x + crop], target[y:y + crop, x:x + crop], weight[y:y + crop, x:x + crop]
    k = rng.integers(0, 4)
    img, target, weight = np.rot90(img, k), np.rot90(target, k), np.rot90(weight, k)
    if rng.random() < 0.5:
        img, target, weight = img[:, ::-1], target[:, ::-1], weight[:, ::-1]
    img, target, weight = (np.ascontiguousarray(a) for a in (img, target, weight))
    if elastic:
        img, target, weight = elastic_deform([img, target, weight.astype(np.float32)],
                                             [cv2.INTER_LINEAR, cv2.INTER_NEAREST, cv2.INTER_LINEAR],
                                             rng, grid, sigma)
    if jitter:
        img = color_jitter(img, rng)
    return img, target, weight
