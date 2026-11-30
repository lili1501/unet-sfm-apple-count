"""Alignment / evaluation diagnostics on the real data. Ground truth is used ONLY to measure.

  python -m apple3d.cli diagnose        # saves results/diagnostics_{icp|refined}.json

1. Mask hit rate of GT apple points: for the cloud points inside each GT apple box, the
   fraction of (unoccluded) views in which they land on the U-Net mask. With perfect poses
   and masks this is high; a pose/cloud misalignment of a few cm drives it down.
2. Translation scan per side: hit rate when the cloud is shifted by -3..+3 cm along the row
   axes. A peak away from 0 means a systematic offset.
3. Current predictions scored with distance gates and with GT-box containment.
"""
import sys
from pathlib import Path

import numpy as np
import torch

from .count.evaluate import match_centers, row_frame  # noqa: E402
from .count.pipeline import get_cloud, load_world  # noqa: E402
from .count.voting import MaskStore, vote  # noqa: E402
from .utils import get_device, load_config, load_json, merged, save_json  # noqa: E402


def box_frames(boxes):
    """(N,8,3) corners -> centre, 3 unit axes, 3 half-extents (oriented boxes supported)."""
    out = []
    for b in boxes:
        c = b.mean(0)
        e = b[1:] - b[0]
        best = None
        for i in range(7):
            for j in range(i + 1, 7):
                for k in range(j + 1, 7):
                    E = e[[i, j, k]]
                    n = np.linalg.norm(E, axis=1) + 1e-12
                    U = E / n[:, None]
                    o = abs(U[0] @ U[1]) + abs(U[0] @ U[2]) + abs(U[1] @ U[2])
                    if best is None or (o, n.sum()) < best[0]:
                        best = ((o, n.sum()), U, n / 2)
        out.append((c, best[1], best[2]))
    return out


def inside(P, frame, margin=0.0):
    c, U, h = frame
    q = np.abs((P - c) @ U.T)
    return np.all(q <= h + margin, axis=1)


def run_diagnostics(cfg):
    dev = get_device(cfg.device)
    world = load_world(cfg)
    views = world["views"]
    gt, boxes = world["gt_centers"], world["gt_boxes"]
    frames = box_frames(boxes)
    _, xyz, _ = get_cloud(world, "dataset", cfg.count.voxel)
    from scipy.spatial import cKDTree
    tree = cKDTree(xyz)
    rad = max(np.linalg.norm(f[2]) for f in frames) + 0.01
    owner = np.full(len(xyz), -1)
    for a, (f, idx) in enumerate(zip(frames, tree.query_ball_point(gt, rad))):
        idx = np.asarray(idx, int)
        if len(idx):
            owner[idx[inside(xyz[idx], f, 0.005)]] = a
    apple_pts = owner >= 0
    meta = Path(cfg.paths.work) / "masks" / cfg.count.seg_model / "meta.json"
    thr = load_json(meta).get("threshold", 0.5) if meta.exists() else 0.5
    masks = MaskStore(Path(cfg.paths.work) / "masks" / cfg.count.seg_model, thr)
    rep = {"n_gt_apple_points": int(apple_pts.sum()), "gt_with_points": int(len(np.unique(owner[apple_pts])))}

    c, V = row_frame(gt)
    models = sorted({v.meta.get("sfm_model") for v in views}, key=str)
    rep["hit_rate"] = {}
    for m in models:
        vs = [v for v in views if v.meta.get("sfm_model") == m]
        av, seen = vote(xyz, vs, masks, cfg.count, dev, visibility=True)
        r = av[apple_pts] / np.maximum(seen[apple_pts], 1)
        r = r[seen[apple_pts] > 0]
        bg = av[~apple_pts] / np.maximum(seen[~apple_pts], 1)
        bg = bg[seen[~apple_pts] > 0]
        rep["hit_rate"][m] = {"apple_pts_mean": float(r.mean()), "apple_pts_median": float(np.median(r)),
                              "non_apple_pts_mean": float(bg.mean())}
        # translation scan on a local subset (apple points + 15 cm neighbourhood), occlusion off
        sub = np.unique(np.concatenate([np.asarray(i, int) for i in tree.query_ball_point(gt, 0.15)]))
        Xs, is_a = xyz[sub], apple_pts[sub]
        scan = {}
        for ax, name in enumerate(("along_row", "vertical_2nd", "across_row")):
            vals = []
            for dcm in (-3, -2, -1, 0, 1, 2, 3):
                Xd = Xs + V[ax] * dcm / 100.0
                a2, s2 = vote(Xd, vs, masks, merged(cfg.count), dev, visibility=False)
                vals.append(float((a2[is_a] / np.maximum(s2[is_a], 1)).mean()))
            scan[name] = dict(zip([-3, -2, -1, 0, 1, 2, 3], np.round(vals, 4).tolist()))
        rep["hit_rate"][m]["shift_scan_cm"] = scan
        torch.cuda.empty_cache() if dev.type == "cuda" else None

    run = Path(cfg.paths.results) / "runs" / "main.npz"
    if run.exists():
        pc = np.load(run)["centers"]
        ev = {}
        for g in (0.05, 0.075, 0.10):
            m_, _ = match_centers(pc, gt, g)
            tp = len(m_)
            ev[f"dist_{int(g * 1000)}mm"] = {"tp": tp, "P": tp / max(len(pc), 1), "R": tp / len(gt)}
        tree_gt = cKDTree(gt)
        for mg in (0.0, 0.01):  # box containment, one-to-one by distance among containing boxes
            cand = []
            for i, p in enumerate(pc):
                for a in tree_gt.query_ball_point(p, rad + mg):
                    if inside(p[None], frames[a], mg)[0]:
                        cand.append((np.linalg.norm(p - gt[a]), i, a))
            cand.sort()
            up, ua, tp = set(), set(), 0
            for _, i, a in cand:
                if i not in up and a not in ua:
                    up.add(i)
                    ua.add(a)
                    tp += 1
            ev[f"box_margin_{int(mg * 1000)}mm"] = {"tp": tp, "P": tp / max(len(pc), 1), "R": tp / len(gt)}
        d, j = cKDTree(pc).query(gt)
        off = (gt - pc[j]) @ V.T
        close = d < 0.15
        ev["gt_minus_nearest_pred_rowframe_cm_mean"] = (off[close].mean(0) * 100).round(2).tolist()
        ev["gt_to_nearest_pred_cm_pct10_50_90"] = (np.percentile(d, [10, 50, 90]) * 100).round(1).tolist()
        rep["current_predictions"] = ev
    tag = "refined" if (Path(cfg.paths.work) / "world" / "views_icp.json").exists() else "icp"
    rep["poses"] = tag
    save_json(rep, Path(cfg.paths.results) / f"diagnostics_{tag}.json")
    from .utils import update_summary
    update_summary(cfg.paths.results, f"diagnostics_{tag}", rep)
    import json
    print(json.dumps(rep, indent=1))
    return rep
