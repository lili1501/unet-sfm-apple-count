"""Glue: build the common world frame, then vote -> cluster -> evaluate."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..data.discover import load_gt_apples
from ..geom.camera import View, apply_similarity, rodrigues
from ..geom.register import register_similarity
from ..utils import Timer, get_device, load_json, log, save_json
from .cloud_utils import camera_row_stats
from .clouds import load_dataset_cloud, read_ply, voxel_down
from .cluster import cluster_apples
from .evaluate import count_metrics, roi_mask, segment_counts
from .voting import MaskStore, label_apple_points, vote


def build_world(cfg, manifest):
    """Register every COLMAP model into the (centred) dataset frame and cache clouds + views."""
    work = Path(cfg.paths.work)
    wdir = work / "world"
    if (wdir / "views.json").exists():
        return load_world(cfg)
    wdir.mkdir(parents=True, exist_ok=True)
    xyz_d, rgb_d, offset = load_dataset_cloud(manifest["cloud"], work)
    centers, boxes = load_gt_apples(manifest["apple_files"])
    np.savez(wdir / "gt.npz", centers=centers - offset, boxes=boxes - offset)
    sfm_dir = work / "colmap"
    models = load_json(sfm_dir / "sfm_summary.json")["models"]
    views_all, dense_all, sparse_all, reg_info = [], [], [], []
    for m in models:
        if m["n_views"] < 10:
            log.warning("Skipping tiny model %s (%d views)", m["model"], m["n_views"])
            continue
        ex = sfm_dir / "export" / m["model"]
        views = [View.from_dict(d) for d in load_json(ex / "views.json")]
        sp = np.load(ex / "sparse.npz")
        sparse = sp["xyz"][sp["track"] >= 3]
        fused = sfm_dir / "dense" / m["model"] / "fused.ply"
        cams = np.array([v.center for v in views])
        dense, drgb = read_ply(fused) if fused.exists() else (None, None)
        src = dense if dense is not None and len(dense) > 1000 else sparse
        with Timer(f"register model {m['model']}"):
            s, R, t, info = register_similarity(src, xyz_d, cfg.register, cfg.seed, cam_centers=cams)
        info.update(model=m["model"], n_views=len(views))
        views_t = apply_similarity(views, s, R, t)
        for v in views_t:
            v.meta["sfm_model"] = m["model"]
        views_all += views_t
        sparse_all.append(s * sparse @ R.T + t)
        if dense is not None:
            dense_all.append(((s * dense @ R.T + t).astype(np.float32), drgb))
        info.update(camera_row_stats(views_t, centers - offset))
        reg_info.append(info)
    # consistency: separately registered side models must end up on opposite sides of the row
    if len(reg_info) >= 2:
        from .evaluate import row_frame
        c, V = row_frame(centers - offset)
        sides = {}
        for v in views_all:
            sides.setdefault(v.meta["sfm_model"], []).append(float((v.center - c) @ V[2]))
        signs = {m: float(np.sign(np.median(a))) for m, a in sides.items()}
        for r in reg_info:
            r["across_row_side"] = signs.get(r["model"])
        big = [r["model"] for r in reg_info if r["n_views"] >= 50]
        if len(big) == 2 and signs[big[0]] == signs[big[1]]:
            log.warning("Both side models were registered on the SAME side of the row: one is probably mirrored. "
                        "Inspect results/figures/scene_registration.png.")
            for r in reg_info:
                r["side_conflict"] = True
    names = [v.name for v in views_all]
    if len(set(names)) != len(names):  # an image registered in two models: keep the larger model's
        seen, keep = set(), []
        for v in views_all:
            if v.name not in seen:
                keep.append(v)
                seen.add(v.name)
        views_all = keep
    save_json([v.to_dict() for v in views_all], wdir / "views.json")
    save_json(reg_info, wdir / "registration.json")
    np.savez(wdir / "sparse.npz", xyz=np.concatenate(sparse_all).astype(np.float32))
    if dense_all:
        np.savez(wdir / "dense.npz", xyz=np.concatenate([d[0] for d in dense_all]),
                 rgb=np.concatenate([d[1] for d in dense_all]))
    log.info("World: %d registered views, dense=%s", len(views_all), bool(dense_all))
    return load_world(cfg)


def refine_world(cfg, manifest, force=False):
    """Photometrically refine every side model's alignment; keeps the ICP poses as views_icp.json."""
    import shutil
    from ..geom.refine import refine_side
    from ..utils import update_summary
    wdir = Path(cfg.paths.work) / "world"
    rc = cfg.get("refine", {})
    if (wdir / "views_icp.json").exists() and not force:
        log.info("World already refined (use --force to redo)")
        return
    if not (wdir / "views_icp.json").exists():
        shutil.copy(wdir / "views.json", wdir / "views_icp.json")
    world = load_world(cfg)
    start = "views.json" if rc.get("start", "icp") == "current" else "views_icp.json"
    log.info("Refinement starts from %s", start)
    views = [View.from_dict(d) for d in load_json(wdir / start)]
    _, xyz, rgb = get_cloud(world, "dataset", cfg.get("refine", {}).get("voxel", 0.01))
    paths = {it["name"]: it["path"] for it in manifest["sfm_images"]}
    device = get_device(cfg.device)
    out, infos = [], []
    for m in sorted({v.meta.get("sfm_model") for v in views}, key=str):
        side = [v for v in views if v.meta.get("sfm_model") == m]
        new, info = refine_side(side, paths, xyz, rgb, device, n_views=rc.get("n_views", 40), seed=cfg.seed,
                                use_scale=rc.get("scale", False))
        info.update(model=m, n_views=len(side))
        out += new
        infos.append(info)
    save_json([v.to_dict() for v in out], wdir / "views.json")
    save_json(infos, wdir / "refinement.json")
    update_summary(cfg.paths.results, "refinement", infos)


def load_world(cfg, poses=None):
    """poses=None: current (refined if the refine stage ran); poses='icp': the ICP-only poses."""
    work = Path(cfg.paths.work)
    wdir = work / "world"
    vf = wdir / ("views_icp.json" if poses == "icp" and (wdir / "views_icp.json").exists() else "views.json")
    w = {"views": [View.from_dict(d) for d in load_json(vf)], "poses_file": vf.name,
         "registration": load_json(wdir / "registration.json")}
    g = np.load(wdir / "gt.npz")
    w["gt_centers"], w["gt_boxes"] = g["centers"], g["boxes"]
    w["clouds"] = {"colmap_sparse": wdir / "sparse.npz", "dataset": work / "dataset_cloud.npz"}
    if (wdir / "dense.npz").exists():
        w["clouds"]["colmap_dense"] = wdir / "dense.npz"
    return w


def get_cloud(world, name, voxel):
    if name == "auto":
        name = "colmap_dense" if "colmap_dense" in world["clouds"] else "dataset"
    d = np.load(world["clouds"][name])
    xyz = d["xyz"].astype(np.float32)
    rgb = d["rgb"] if "rgb" in d else np.zeros_like(xyz, np.uint8)
    xyz, rgb = voxel_down(xyz, rgb, voxel)
    return name, xyz, rgb


def pose_noise_fn(sigma_deg, rng, sigma_pos=0.0):
    def f(v):
        w = rng.normal(0, np.radians(sigma_deg), 3)
        dR = rodrigues(w)
        R = dR @ v.R
        c = v.center + rng.normal(0, sigma_pos, 3)
        return R, -R @ c
    return f


class Counter:
    """Caches clouds and votes so ablations only redo what changed."""

    def __init__(self, cfg, world, mask_root):
        self.cfg, self.world, self.mask_root = cfg, world, Path(mask_root)
        self.device = get_device(cfg.device)
        self._clouds, self._votes, self._masks = {}, {}, {}

    def cloud(self, name):
        if name not in self._clouds:
            self._clouds[name] = get_cloud(self.world, name, self.cfg.count.voxel)
        return self._clouds[name]

    def masks(self, seg_model):
        if seg_model not in self._masks:
            meta = self.mask_root / seg_model / "meta.json"
            thr = load_json(meta).get("threshold", self.cfg.seg.threshold) if meta.exists() else self.cfg.seg.threshold
            self._masks[seg_model] = MaskStore(self.mask_root / seg_model, thr)
        return self._masks[seg_model]

    def votes(self, cloud, seg_model, visibility, noise_deg=0.0, noise_seed=0):
        key = (cloud, seg_model, visibility, noise_deg, noise_seed)
        if key not in self._votes:
            cname, xyz, _ = self.cloud(cloud)
            pert = pose_noise_fn(noise_deg, np.random.default_rng(noise_seed)) if noise_deg > 0 else None
            self._votes[key] = vote(xyz, self.world["views"], self.masks(seg_model), self.cfg.count, self.device,
                                    visibility=visibility, pose_perturb=pert)
        return self._votes[key]

    def run(self, cc=None, noise_deg=0.0, noise_seed=0, keep_points=False):
        cc = cc or self.cfg.count
        cname, xyz, rgb = self.cloud(cc.cloud)
        av, seen = self.votes(cc.cloud, cc.seg_model, cc.visibility, noise_deg, noise_seed)
        lab = label_apple_points(av, seen, cc.k, cc.min_ratio)
        P = xyz[lab]
        gt = self.world["gt_centers"]
        roi = roi_mask(P, gt, cc.roi_margin_row, cc.roi_margin_other)
        P = P[roi]
        clusters, plab = cluster_apples(P, cc.eps, cc.min_samples, cc.min_cluster_points, cc.split_large,
                                        cc.split_factor, self.cfg.seed)
        centers = np.array([c["center"] for c in clusters]).reshape(-1, 3)
        met, matches = count_metrics(centers, gt, cc.match_dist)
        edges, gh, ph = segment_counts(centers, gt, cc.segment_len)
        met.update(cloud=cname, n_cloud_points=int(len(xyz)), n_apple_points=int(lab.sum()),
                   n_apple_points_roi=int(len(P)))
        out = {"metrics": met, "centers": centers, "matches": matches, "clusters": clusters,
               "segments": {"edges": edges, "gt": gh, "pred": ph}}
        if keep_points:
            out.update(apple_points=P, point_labels=plab, votes=av, seen=seen, xyz=xyz, rgb=rgb, is_apple=lab)
        return out
