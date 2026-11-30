"""Unit tests for the from-scratch geometry and preprocessing code.  pytest tests/test_units.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apple3d.data.masks import binary_target, border_weight_map, polygons_to_instances  # noqa: E402
from apple3d.geom.camera import Camera, View, apply_similarity, rodrigues, rotation_angle_deg  # noqa: E402
from apple3d.geom.two_view import (decompose_E, eight_point_E, ransac_E, recover_pose,  # noqa: E402
                                   sampson_error, triangulate_dlt)
from apple3d.count.evaluate import count_metrics  # noqa: E402
from apple3d.utils import to_cfg  # noqa: E402


def _random_pose(rng, scale=1.0):
    return rodrigues(rng.normal(0, 0.2, 3)), rng.normal(0, scale, 3)


def test_projection_matches_opencv():
    import cv2
    rng = np.random.default_rng(0)
    cam = Camera("OPENCV", 1000, 800, np.array([900, 910, 505, 395, -0.1, 0.02, 0.001, -0.002]))
    R, t = _random_pose(rng)
    X = rng.uniform(-1, 1, (200, 3)) + np.array([0, 0, 5])
    u, v, z = cam.project(X, R, t)
    rv, _ = cv2.Rodrigues(R)
    ref, _ = cv2.projectPoints(X, rv, t, cam.K, cam.dist_coeffs()[:4])
    assert np.allclose(np.c_[u, v], ref[:, 0], atol=1e-6)


def test_undistort_inverts_distort():
    cam = Camera("OPENCV", 1000, 800, np.array([900, 910, 505, 395, -0.1, 0.02, 0.001, -0.002]))
    rng = np.random.default_rng(1)
    uv = rng.uniform([0, 0], [1000, 800], (100, 2))
    xn = cam.pixel_to_normalized(uv)
    u, v, _ = cam.project(np.c_[xn, np.ones(len(xn))], np.eye(3), np.zeros(3))
    assert np.allclose(np.c_[u, v], uv, atol=1e-6)


def test_similarity_preserves_projection():
    rng = np.random.default_rng(2)
    cam = Camera("SIMPLE_RADIAL", 800, 600, np.array([700, 400, 300, -0.05]))
    R, t = _random_pose(rng)
    v = View("a", cam, R, t)
    X = rng.uniform(-1, 1, (50, 3)) + v.center + R.T @ np.array([0, 0, 4])
    s, Rs, ts = 3.7, rodrigues(np.array([0.3, -1.0, 0.5])), np.array([10.0, -4, 2])
    (v2,) = apply_similarity([v], s, Rs, ts)
    u1, w1, _ = cam.project(X, R, t)
    u2, w2, _ = cam.project(s * X @ Rs.T + ts, v2.R, v2.t)
    assert np.allclose(u1, u2) and np.allclose(w1, w2)


def _two_view_data(rng, n=300, noise=0.0):
    R, t = _random_pose(rng)
    X = rng.uniform(-2, 2, (n, 3)) + np.array([0, 0, 8])
    x1 = X[:, :2] / X[:, 2:]
    Xc = X @ R.T + t
    x2 = Xc[:, :2] / Xc[:, 2:]
    return x1 + rng.normal(0, noise, x1.shape), x2 + rng.normal(0, noise, x2.shape), R, t / np.linalg.norm(t)


def test_eight_point_exact():
    rng = np.random.default_rng(3)
    x1, x2, R, t = _two_view_data(rng)
    E = eight_point_E(x1, x2)
    assert np.max(sampson_error(E, x1, x2)) < 1e-12
    R2, t2, _ = recover_pose(E, x1, x2)
    assert rotation_angle_deg(R2 @ R.T) < 1e-4
    assert np.dot(t2, t) > 0.9999


def test_ransac_with_outliers():
    rng = np.random.default_rng(4)
    x1, x2, R, t = _two_view_data(rng, 400, noise=1e-3)
    out = rng.random(400) < 0.4
    x2[out] = rng.uniform(-0.3, 0.3, (out.sum(), 2))
    E, inl, _ = ransac_E(x1, x2, 3e-3, 3000, rng=rng)
    R2, t2, _ = recover_pose(E, x1[inl], x2[inl])
    assert rotation_angle_deg(R2 @ R.T) < 0.5
    assert np.degrees(np.arccos(np.clip(np.dot(t2, t), -1, 1))) < 3
    assert (inl & out).sum() < 5


def test_decompose_has_true_solution():
    rng = np.random.default_rng(5)
    R, t = _random_pose(rng)
    t /= np.linalg.norm(t)
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    sols = decompose_E(tx @ R)
    assert any(rotation_angle_deg(Rs @ R.T) < 1e-6 and np.dot(ts, t) > 0.9999 for Rs, ts in sols)


def test_triangulation():
    rng = np.random.default_rng(6)
    R, t = _random_pose(rng)
    X = rng.uniform(-1, 1, (20, 3)) + [0, 0, 6]
    x1 = X[:, :2] / X[:, 2:]
    Xc = X @ R.T + t
    x2 = Xc[:, :2] / Xc[:, 2:]
    Xh = triangulate_dlt(np.c_[np.eye(3), np.zeros(3)], np.c_[R, t], x1, x2)
    assert np.allclose(Xh, X, atol=1e-8)


def test_border_weights_peak_between_touching_instances():
    inst = polygons_to_instances([[[10, 10], [30, 10], [30, 40], [10, 40]], [[31, 10], [50, 10], [50, 40], [31, 40]]],
                                 50, 60)
    tgt = binary_target(inst, True)
    assert tgt[20, 30] == 0 and tgt[20, 31] == 0  # carved gap between the two touching boxes
    w = border_weight_map(inst, tgt, w0=10, sigma=5, class_w=(1, 1))
    assert w[20, 30] > 9 and w[2, 55] < 1.01  # high in the gap, ~class weight far away


def test_count_matching():
    gt = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0.0]])
    pred = np.array([[0.01, 0, 0], [0.02, 0, 0], [2.03, 0, 0], [5, 5, 5.0]])
    m, _ = count_metrics(pred, gt, 0.05)
    assert m["tp"] == 2 and m["fp"] == 2 and m["fn"] == 1


def test_registration_recovers_similarity():
    from apple3d.geom.register import register_similarity
    rng = np.random.default_rng(7)
    # elongated, asymmetric "row" cloud
    n = 40000
    tgt = np.c_[rng.uniform(0, 10, n), rng.normal(0, 0.4, n), np.abs(rng.normal(1.5, 0.8, n))]
    for k in range(10):
        m = rng.random(n) < 0.03
        tgt[m] += [0, 0.0, 0.8 * (k % 3)]
    tgt = np.r_[tgt, np.c_[rng.uniform(0, 10, 8000), rng.uniform(-3, 3, 8000), np.zeros(8000)]]
    s, R, t = 0.37, rodrigues(np.array([0.4, 2.0, -0.7])), np.array([3.0, -2, 7])
    src = (tgt - t) @ R / s  # so that tgt = s R src + t
    cfg = to_cfg({"voxel": 0.05, "icp_thresholds": [0.4, 0.2, 0.1, 0.05], "max_points": 30000})
    s2, R2, t2, info = register_similarity(src, tgt, cfg)
    assert abs(s2 / s - 1) < 0.01, (s2, s)
    assert rotation_angle_deg(R2 @ R.T) < 1.0


def test_projection_rejects_distortion_foldover():
    # with k1 < 0, (1 + k1 r^2) < 0 for large r: a point far outside the FOV would fold into the image
    cam = Camera("SIMPLE_RADIAL", 960, 640, np.array([850, 480, 320, -0.04]))
    X = np.array([[0.0, 0.0, 5.0], [30.0, 0.0, 1.0]])  # on-axis, and 88 deg off-axis
    u, v, z = cam.project(X, np.eye(3), np.zeros(3))
    assert z[0] > 0 and z[1] <= 0
