"""Align a COLMAP model (arbitrary similarity frame) to the georeferenced Fuji-SfM cloud.

The ground-truth apple positions live in the dataset's global (UTM, metres) frame,
so every COLMAP model is mapped there with a 7-DoF similarity:
  1. PCA of both clouds gives the row direction; the scale is initialised from the
     ratio of extents along it (the row of 11 trees dominates both clouds).
  2. Each of the 24 proper axis permutations / sign flips is tried as the initial
     rotation, followed by coarse-to-fine scaled point-to-point ICP.
  3. The candidate with the highest inlier fraction (lowest RMSE on ties) wins.
"""
from __future__ import annotations

import itertools

import numpy as np

from ..utils import log


def _pca(X):
    c = X.mean(0)
    U, S, Vt = np.linalg.svd(X - c, full_matrices=False)
    if np.linalg.det(Vt) < 0:  # keep a right-handed basis so candidates are proper rotations
        Vt[2] *= -1
    return c, Vt, S / np.sqrt(len(X))


def _robust_extent(X, axis):
    p = X @ axis
    lo, hi = np.percentile(p, [2, 98])
    return hi - lo


def _proper_rotations():
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs)):
                M[i, p] = s
            if np.linalg.det(M) > 0:
                out.append(M)
    return out


def _subsample(X, n, rng):
    return X if len(X) <= n else X[rng.choice(len(X), n, replace=False)]


def crop_near_cameras(X, cams, factor=1.6, q=25):
    """Keep SfM points whose distance to the nearest camera is <= factor * q-th percentile.
    The tree row is the closest structure to the cameras; neighbouring rows, far ground and
    sky points lie further away and have no counterpart in the (cropped) dataset cloud."""
    from scipy.spatial import cKDTree
    d, _ = cKDTree(cams).query(X)
    return X[d <= factor * np.percentile(d, q)]


def register_similarity(src, tgt, cfg_reg, seed=0, cam_centers=None, cam_clearance=0.5):
    """Return (s, R, t, info) with tgt ~= s R src + t.

    Hypotheses = 24 axis-aligned PCA rotations x log-spaced scales around the extent ratio.
    Each is refined by rigid ICP (scale fixed, avoiding the shrink-to-a-point degeneracy of
    scaled ICP) and scored by fitness x target coverage x the fraction of cameras that end up
    in free space (a camera cannot sit inside the canopy). The best few are refined to the
    finest threshold, with a final bounded scale refinement.
    """
    import open3d as o3d
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    src = np.asarray(src, np.float64)
    if cam_centers is not None and len(cam_centers) >= 3:
        src = crop_near_cameras(src, np.asarray(cam_centers, float))
    src = _subsample(src, cfg_reg.max_points, rng)
    tgt = _subsample(np.asarray(tgt, np.float64), cfg_reg.max_points, rng)
    c_s, V_s, _ = _pca(src)
    c_t, V_t, _ = _pca(tgt)
    s_pca = _robust_extent(tgt, V_t[0]) / max(_robust_extent(src, V_s[0]), 1e-9)
    thr = list(cfg_reg.icp_thresholds)
    vox = cfg_reg.voxel

    def pcd(X):
        p = o3d.geometry.PointCloud()
        p.points = o3d.utility.Vector3dVector(X)
        return p

    P_t_fine = pcd(tgt).voxel_down_sample(vox)
    P_t_coarse = pcd(tgt).voxel_down_sample(3 * vox)
    tgt_f, tgt_c = np.asarray(P_t_fine.points), np.asarray(P_t_coarse.points)
    tree_f, tree_c = cKDTree(tgt_f), cKDTree(tgt_c)
    rigid = o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=False)
    scaled = o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True)
    crit = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50)

    def icp(P_s, P_t, T, thresholds, est):
        for th in thresholds:
            T = o3d.pipelines.registration.registration_icp(P_s, P_t, th, T, est, crit).transformation
        return T

    def score(Xs, cams0, T, th, tree, tgt_pts):
        X = Xs @ T[:3, :3].T + T[:3, 3]
        fit = np.mean(tree.query(X, distance_upper_bound=th)[0] < th)
        cov = np.mean(cKDTree(X).query(tgt_pts, distance_upper_bound=th)[0] < th)
        free = 1.0
        if cams0 is not None:
            Cw = cams0 @ T[:3, :3].T + T[:3, 3]
            free = float(np.mean(tree.query(Cw, distance_upper_bound=cam_clearance)[0] >= cam_clearance))
        return float(fit * cov * free), float(fit), float(cov), free

    hyps = []
    for sc in s_pca * 2.0 ** np.linspace(-2, 2, 9):
        Xs = (src - c_s) * sc
        cams0 = None if cam_centers is None else (np.asarray(cam_centers, float) - c_s) * sc
        P_s = pcd(Xs).voxel_down_sample(3 * vox)
        Xs_c = np.asarray(P_s.points)
        for M in _proper_rotations():
            T = np.eye(4)
            T[:3, :3] = V_t.T @ M @ V_s  # map source PCA axes onto (permuted) target axes
            T[:3, 3] = c_t
            T = icp(P_s, P_t_coarse, T, [max(thr[0], 6 * vox), thr[0], thr[1], thr[2]], rigid)
            hyps.append((score(Xs_c, cams0, T, thr[2], tree_c, tgt_c)[0], sc, T))
    hyps.sort(key=lambda h: -h[0])
    fine = []
    for _, sc, T in hyps[:cfg_reg.get("n_refine", 10)]:
        Xs = (src - c_s) * sc
        cams0 = None if cam_centers is None else (np.asarray(cam_centers, float) - c_s) * sc
        P_s = pcd(Xs).voxel_down_sample(vox)
        T = icp(P_s, P_t_fine, T, thr, rigid)
        Ts = icp(P_s, P_t_fine, T, thr[-2:], scaled)
        if 0.8 < np.cbrt(np.linalg.det(Ts[:3, :3])) < 1.25:
            T = Ts
        fine.append((score(np.asarray(P_s.points), cams0, T, thr[-1], tree_f, tgt_f), sc, T))
    fine.sort(key=lambda f: -f[0][0])
    (sc_best, fit, cov, free), sc, T = fine[0]
    margin = float(sc_best - fine[1][0][0]) if len(fine) > 1 else 1.0
    S = np.eye(4)  # compose with the pre-scaling X -> sc (X - c_s)
    S[:3, :3] *= sc
    S[:3, 3] = -sc * c_s
    T = T @ S
    res = o3d.pipelines.registration.evaluate_registration(pcd(src).transform(T), P_t_fine, thr[-1])
    A = T[:3, :3]
    s = float(np.cbrt(np.linalg.det(A)))
    R = A / s
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    info = {"scale": s, "fitness": float(res.fitness), "inlier_rmse": float(res.inlier_rmse),
            "init_scale_pca": float(s_pca), "score": sc_best, "coverage": cov, "cams_in_free_space": free,
            "score_margin_to_2nd": margin, "n_src_points": int(len(src))}
    log.info("Registration: scale %.4f fitness %.3f rmse %.4f m, cameras in free space %.2f, margin %.3f",
             s, res.fitness, res.inlier_rmse, free, margin)
    return s, R, T[:3, 3].copy(), info
