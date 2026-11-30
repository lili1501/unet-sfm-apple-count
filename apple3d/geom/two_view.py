"""Two-view relative pose estimation implemented from scratch, compared with COLMAP.

Pipeline: SIFT features -> ratio-test + mutual nearest-neighbour matching ->
normalised (calibrated, undistorted) coordinates -> RANSAC over the 8-point
algorithm for the essential matrix with Sampson-distance scoring -> least-squares
refit on inliers -> E decomposition into four (R, t) -> cheirality test with
linear (DLT) triangulation.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .camera import rotation_angle_deg


# ---------------------------------------------------------------- features
def sift_features(img_gray, n=8000):
    sift = cv2.SIFT_create(nfeatures=n)
    kp, des = sift.detectAndCompute(img_gray, None)
    pts = np.array([k.pt for k in kp], np.float64).reshape(-1, 2)
    return pts, des


def match_features(d1, d2, ratio=0.8):
    if d1 is None or d2 is None or len(d1) < 2 or len(d2) < 2:
        return np.zeros((0, 2), int)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    m12 = bf.knnMatch(d1, d2, k=2)
    m21 = bf.knnMatch(d2, d1, k=1)
    back = {m[0].queryIdx: m[0].trainIdx for m in m21 if m}
    out = [(a.queryIdx, a.trainIdx) for a, b in (mm for mm in m12 if len(mm) == 2)
           if a.distance < ratio * b.distance and back.get(a.trainIdx) == a.queryIdx]
    return np.array(out, int).reshape(-1, 2)


# ---------------------------------------------------------------- essential matrix
def eight_point_E(x1, x2):
    """Linear estimate of E from >= 8 normalised correspondences (x2^T E x1 = 0)."""
    # Hartley conditioning still helps numerically even in calibrated coordinates
    def cond(x):
        c = x.mean(0)
        s = np.sqrt(2) / max(np.mean(np.linalg.norm(x - c, axis=1)), 1e-12)
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    T1, T2 = cond(x1), cond(x2)
    h1 = (T1 @ np.c_[x1, np.ones(len(x1))].T).T
    h2 = (T2 @ np.c_[x2, np.ones(len(x2))].T).T
    A = np.einsum("ni,nj->nij", h2, h1).reshape(len(x1), 9)
    _, _, Vt = np.linalg.svd(A)
    E = Vt[-1].reshape(3, 3)
    E = T2.T @ E @ T1
    U, _, Vt = np.linalg.svd(E)
    return U @ np.diag([1.0, 1.0, 0.0]) @ Vt  # project onto the essential manifold


def sampson_error(E, x1, x2):
    h1 = np.c_[x1, np.ones(len(x1))]
    h2 = np.c_[x2, np.ones(len(x2))]
    Ex1 = h1 @ E.T
    Etx2 = h2 @ E
    num = np.sum(h2 * Ex1, 1) ** 2
    den = Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2
    return num / np.maximum(den, 1e-18)


def _local_opt(E, inl, x1, x2, t2, rounds=4):
    """LO-RANSAC step: least-squares refit of E on the current inliers (first round re-scored
    with a relaxed threshold, then tightened); accepted while the inlier set grows."""
    best_E, best_inl = E, inl
    for r in range(rounds):
        if best_inl.sum() < 8:
            break
        E2 = eight_point_E(x1[best_inl], x2[best_inl])
        inl2 = sampson_error(E2, x1, x2) < t2 * (4.0 if r == 0 else 1.0)
        if r == 0 and inl2.sum() >= 8:  # tighten back to the real threshold
            E2 = eight_point_E(x1[inl2], x2[inl2])
            inl2 = sampson_error(E2, x1, x2) < t2
        if inl2.sum() > best_inl.sum():
            best_E, best_inl = E2, inl2
        else:
            break
    return best_E, best_inl


def msac_cost(E, x1, x2, t2):
    """Truncated quadratic (MSAC) cost: discriminates between models with similar inlier counts."""
    return float(np.minimum(sampson_error(E, x1, x2), t2).sum())


def ransac_E(x1, x2, thresh, iters=2000, conf=0.999, rng=None, top_k=0):
    """RANSAC over the 8-point algorithm with MSAC scoring (Sampson error) and local optimisation.
    With top_k > 0 also returns up to top_k distinct hypotheses (cost, E, inliers), best first."""
    rng = rng or np.random.default_rng(0)
    n = len(x1)
    best_inl, best_E, best_cost, t2 = None, None, np.inf, thresh ** 2
    best_count = 0
    it, max_it = 0, iters
    pool = []
    while it < max_it:
        idx = rng.choice(n, 8, replace=False)
        E = eight_point_E(x1[idx], x2[idx])
        cost = msac_cost(E, x1, x2, t2)
        if top_k:
            pool.append((cost, E))
        inl = sampson_error(E, x1, x2) < t2
        # run local optimisation on a new inlier-count record OR a new cost record: noisy minimal
        # samples are poor models whose LO refits are what reach the right solution
        if inl.sum() > best_count or cost < best_cost:
            best_count = max(best_count, int(inl.sum()))
            if inl.sum() >= 8:
                E2, inl2 = _local_opt(E, inl, x1, x2, t2)
                c2 = msac_cost(E2, x1, x2, t2)
                if c2 < cost or inl2.sum() > inl.sum():
                    E, inl, cost = E2, inl2, c2
                    best_count = max(best_count, int(inl.sum()))
                    if top_k:
                        pool.append((cost, E))
        if cost < best_cost:
            best_inl, best_E, best_cost = inl, E, cost
            w = inl.mean()
            denom = np.log1p(-min(w ** 8, 1 - 1e-12))
            if denom < 0:  # adaptive number of iterations (skip when w**8 underflows)
                max_it = min(iters, int(np.ceil(np.log(1 - conf) / denom)))
        it += 1
    if not top_k:
        return best_E, best_inl, it
    # distinct hypotheses: greedy by cost, skipping those whose inlier sets overlap > 90 %
    pool.sort(key=lambda p: p[0])
    top = []
    for cost, E in pool:
        inl = sampson_error(E, x1, x2) < t2
        if inl.sum() < 8:
            continue
        if all((inl & q[2]).sum() / max((inl | q[2]).sum(), 1) < 0.9 for q in top):
            top.append((cost, E, inl))
        if len(top) >= top_k:
            break
    return best_E, best_inl, it, top


def triangulate_dlt(P1, P2, x1, x2):
    """Linear triangulation of normalised points; returns (N,3)."""
    A = np.stack([x1[:, 0:1] * P1[2] - P1[0], x1[:, 1:2] * P1[2] - P1[1],
                  x2[:, 0:1] * P2[2] - P2[0], x2[:, 1:2] * P2[2] - P2[1]], 1)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[:, -1]
    return X[:, :3] / X[:, 3:4]


def decompose_E(E):
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U = -U
    if np.linalg.det(Vt) < 0:
        Vt = -Vt
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    R1, R2 = U @ W @ Vt, U @ W.T @ Vt
    t = U[:, 2]
    return [(R1, t), (R1, -t), (R2, t), (R2, -t)]


def recover_pose(E, x1, x2):
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    best, best_n = None, -1
    for R, t in decompose_E(E):
        P2 = np.hstack([R, t[:, None]])
        X = triangulate_dlt(P1, P2, x1, x2)
        z1 = X[:, 2]
        z2 = (X @ R.T + t)[:, 2]
        n = int(np.sum((z1 > 0) & (z2 > 0)))
        if n > best_n:
            best, best_n = (R, t), n
    return best[0], best[1], best_n


def _skew(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def refine_pose(R, t, x1, x2):
    """Gold-standard style refinement: minimise Sampson distances over (R, t), |t| = 1.
    R is parametrised by a rotation-vector update, t by two angles on the unit sphere."""
    from scipy.optimize import least_squares
    from .camera import rodrigues
    t = t / np.linalg.norm(t)
    # tangent basis of the sphere at t
    a = np.cross(t, [1.0, 0, 0]) if abs(t[0]) < 0.9 else np.cross(t, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(t, a)

    def unpack(p):
        Rn = rodrigues(p[:3]) @ R
        tn = t + p[3] * a + p[4] * b
        return Rn, tn / np.linalg.norm(tn)

    def res(p):
        Rn, tn = unpack(p)
        return np.sqrt(sampson_error(_skew(tn) @ Rn, x1, x2) + 1e-30)

    sol = least_squares(res, np.zeros(5), loss="soft_l1", f_scale=float(np.median(res(np.zeros(5)))) + 1e-9)
    return unpack(sol.x)


# ---------------------------------------------------------------- evaluation helpers
def relative_pose_gt(v1, v2):
    R = v2.R @ v1.R.T
    t = v2.t - R @ v1.t
    return R, t / max(np.linalg.norm(t), 1e-12), float(np.linalg.norm(t))


def pose_errors(R_est, t_est, R_gt, t_gt):
    er = rotation_angle_deg(R_est @ R_gt.T)
    c = np.clip(np.dot(t_est, t_gt) / max(np.linalg.norm(t_est) * np.linalg.norm(t_gt), 1e-12), -1, 1)
    et = float(np.degrees(np.arccos(c)))
    return er, et


def estimate_pair(pts1, des1, pts2, des2, cam1, cam2, cfg_tv, rng):
    """Own pipeline vs OpenCV 5-point reference on the same matches."""
    m = match_features(des1, des2, cfg_tv.ratio)
    out = {"n_matches": int(len(m))}
    if len(m) < cfg_tv.min_matches:
        return out
    x1 = cam1.pixel_to_normalized(pts1[m[:, 0]])
    x2 = cam2.pixel_to_normalized(pts2[m[:, 1]])
    thr = cfg_tv.ransac_thresh_px / np.mean([cam1.fx, cam2.fx])
    # planarity diagnostic: share of matches explained by a single homography (degenerate for 8-pt)
    _, hm = cv2.findHomography(x1, x2, cv2.RANSAC, thr * 2)
    out["h_inlier_frac"] = float(hm.mean()) if hm is not None else float("nan")
    # conditioning diagnostic: anisotropy of the match distribution (a narrow band of matches
    # leaves the 8-point system nearly rank deficient)
    sd = np.sort(x1.std(0))
    out["spread_ratio"] = float(sd[0] / max(sd[1], 1e-12))
    t0 = time.time()
    E, inl, iters, top = ransac_E(x1, x2, thr, cfg_tv.ransac_iters, rng=rng, top_k=cfg_tv.get("n_hypotheses", 6))
    if E is None:
        return out
    # Narrow match distributions make the linear 8-point estimate poorly conditioned, so its
    # MSAC cost can favour a wrong model. Refine every distinct hypothesis non-linearly first,
    # then compare them at their optima.
    best = None
    for _, Eh, inl_h in top or [(None, E, inl)]:
        R, t, ncheir = recover_pose(Eh, x1[inl_h], x2[inl_h])
        R, t = refine_pose(R, t, x1[inl_h], x2[inl_h])
        Er = _skew(t) @ R
        inl_r = sampson_error(Er, x1, x2) < thr ** 2
        if inl_r.sum() >= 8:
            R, t = refine_pose(R, t, x1[inl_r], x2[inl_r])
            Er = _skew(t) @ R
            inl_r = sampson_error(Er, x1, x2) < thr ** 2
        c = msac_cost(Er, x1, x2, thr ** 2)
        if best is None or c < best[0]:
            best = (c, R, t, inl_r, ncheir)
    _, R, t, inl, ncheir = best
    out.update(own={"R": R, "t": t, "inliers": int(inl.sum()), "iters": int(iters), "time": time.time() - t0,
                    "cheirality": ncheir})
    t0 = time.time()
    Ecv, mask = cv2.findEssentialMat(x1, x2, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=thr)
    if Ecv is not None and Ecv.shape == (3, 3):
        n, Rcv, tcv, _ = cv2.recoverPose(Ecv, x1, x2, np.eye(3), mask=mask)
        out.update(cv5={"R": Rcv, "t": tcv.ravel(), "inliers": int(mask.sum()), "time": time.time() - t0})
    return out
