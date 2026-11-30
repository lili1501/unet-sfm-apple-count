"""Point-cloud I/O and the shared (centred) world frame.

The dataset is georeferenced in UTM (values ~ 3e5, 4.6e6 m). float32 cannot hold
those at mm precision, so everything is expressed relative to a fixed offset
(the mean of the dataset cloud) stored in work/frame.json.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils import load_json, log, save_json


def load_dataset_cloud(txt_path, cache_dir):
    cache_dir = Path(cache_dir)
    cache = cache_dir / "dataset_cloud.npz"
    if cache.exists():
        d = np.load(cache)
        return d["xyz"], d["rgb"], d["offset"]
    import pandas as pd
    log.info("Parsing dataset cloud %s (one-time)", txt_path)
    try:
        df = pd.read_csv(txt_path, sep=r"\s+", header=None, dtype=np.float64, comment="/")
    except Exception:  # noqa: BLE001  (comma separated variant)
        df = pd.read_csv(txt_path, sep=",", header=None, dtype=np.float64)
    a = df.to_numpy()
    xyz64, rgb = a[:, :3], a[:, 3:6]
    if rgb.max() <= 1.0:
        rgb = rgb * 255
    offset = xyz64.mean(0)
    xyz = (xyz64 - offset).astype(np.float32)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, xyz=xyz, rgb=rgb.astype(np.uint8), offset=offset)
    save_json({"offset": offset.tolist(), "n_points": int(len(xyz))}, cache_dir / "frame.json")
    log.info("Dataset cloud: %d points, offset %s", len(xyz), offset)
    return xyz, rgb.astype(np.uint8), offset


def read_ply(path):
    import open3d as o3d
    p = o3d.io.read_point_cloud(str(path))
    xyz = np.asarray(p.points, np.float64)
    rgb = (np.asarray(p.colors) * 255).astype(np.uint8) if p.has_colors() else np.zeros_like(xyz, np.uint8)
    return xyz, rgb


def voxel_down(xyz, rgb, voxel):
    if voxel <= 0 or len(xyz) == 0:
        return xyz, rgb
    q = np.floor(xyz / voxel).astype(np.int64)
    q -= q.min(0)
    key = (q[:, 0] * (q[:, 1].max() + 1) + q[:, 1]) * (q[:, 2].max() + 1) + q[:, 2]
    _, idx = np.unique(key, return_index=True)
    return xyz[idx], rgb[idx]


def frame_offset(work):
    return np.asarray(load_json(Path(work) / "frame.json")["offset"])
