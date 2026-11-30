"""Run COLMAP (CLI with CUDA if available, pycolmap otherwise) and export poses."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ..utils import Timer, log, save_json
from .camera import Camera, View


def _colmap_help(binary, cmd):
    try:
        return subprocess.run([binary, cmd, "-h"], capture_output=True, text=True, timeout=60).stdout
    except Exception:  # noqa: BLE001
        return ""


def _opt(help_txt, candidates, value):
    """Pick whichever option name this COLMAP version understands (names changed across versions)."""
    for c in candidates:
        if f"--{c}" in help_txt:
            return [f"--{c}", str(value)]
    return []


def _run(args, log_file):
    log.info("$ %s", " ".join(args))
    with open(log_file, "a") as f:
        f.write("$ " + " ".join(args) + "\n")
        f.flush()
        r = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"COLMAP step failed ({args[1]}); see {log_file}")


def _link_images(manifest, img_dir: Path):
    """COLMAP wants one image root; symlink every SfM image with its relative path."""
    img_dir.mkdir(parents=True, exist_ok=True)
    for it in manifest["sfm_images"]:
        dst = img_dir / it["rel"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.symlink(os.path.abspath(it["path"]), dst)


def run_colmap_cli(cfg, manifest, ws: Path):
    sc = cfg.sfm
    b = sc.colmap_bin
    img_dir, db, sparse = ws / "images", ws / "database.db", ws / "sparse"
    logf = ws / "colmap.log"
    _link_images(manifest, img_dir)
    sparse.mkdir(parents=True, exist_ok=True)
    gpu = int(bool(sc.use_gpu))
    if not db.exists():
        h = _colmap_help(b, "feature_extractor")
        args = [b, "feature_extractor", "--database_path", str(db), "--image_path", str(img_dir),
                "--ImageReader.camera_model", sc.camera_model, "--ImageReader.single_camera", str(int(sc.single_camera))]
        args += _opt(h, ["SiftExtraction.max_image_size", "FeatureExtraction.max_image_size"], sc.max_image_size)
        args += _opt(h, ["SiftExtraction.max_num_features"], sc.max_num_features)
        args += _opt(h, ["FeatureExtraction.use_gpu", "SiftExtraction.use_gpu"], gpu)
        args += _opt(h, ["SiftExtraction.estimate_affine_shape"], 0)
        with Timer("colmap features"):
            _run(args, logf)
        mcmd = "exhaustive_matcher" if sc.matcher == "exhaustive" else "sequential_matcher"
        h = _colmap_help(b, mcmd)
        args = [b, mcmd, "--database_path", str(db)]
        args += _opt(h, ["FeatureMatching.use_gpu", "SiftMatching.use_gpu"], gpu)
        args += _opt(h, ["FeatureMatching.guided_matching", "SiftMatching.guided_matching"], 1)
        if sc.matcher != "exhaustive":
            args += _opt(h, ["SequentialMatching.overlap"], sc.sequential_overlap)
        with Timer("colmap matching"):
            _run(args, logf)
    if not any(sparse.iterdir()):
        with Timer("colmap mapper"):
            _run([b, "mapper", "--database_path", str(db), "--image_path", str(img_dir), "--output_path", str(sparse)],
                 logf)
    models = _split_all(sorted(p for p in sparse.iterdir() if p.is_dir()), ws, sc)
    if sc.dense:
        for m in models:
            dense = ws / "dense" / m.name
            fused = dense / "fused.ply"
            if fused.exists():
                continue
            try:
                _run([b, "image_undistorter", "--image_path", str(img_dir), "--input_path", str(m),
                      "--output_path", str(dense), "--max_image_size", str(sc.dense_max_image_size)], logf)
                with Timer(f"patch match {m.name}"):
                    _run([b, "patch_match_stereo", "--workspace_path", str(dense),
                          "--PatchMatchStereo.geom_consistency", "true"], logf)
                _run([b, "stereo_fusion", "--workspace_path", str(dense), "--output_path", str(fused)], logf)
            except RuntimeError as e:
                log.warning("Dense reconstruction failed (%s); continuing with sparse/dataset cloud.", e)
                break
    return models


def run_pycolmap(cfg, manifest, ws: Path):
    import pycolmap
    sc = cfg.sfm
    img_dir, db, sparse = ws / "images", ws / "database.db", ws / "sparse"
    _link_images(manifest, img_dir)
    sparse.mkdir(parents=True, exist_ok=True)
    if not db.exists():
        ext = pycolmap.FeatureExtractionOptions()
        try:
            ext.sift.max_num_features = sc.max_num_features
            ext.max_image_size = sc.max_image_size
        except AttributeError:
            pass
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = sc.camera_model
        with Timer("pycolmap features"):
            pycolmap.extract_features(db, img_dir, camera_mode=pycolmap.CameraMode.SINGLE if sc.single_camera
                                      else pycolmap.CameraMode.AUTO, reader_options=reader, extraction_options=ext)
        with Timer("pycolmap matching"):
            if sc.matcher == "exhaustive":
                pycolmap.match_exhaustive(db)
            else:
                pycolmap.match_sequential(db)
    if not any(sparse.iterdir()):
        with Timer("pycolmap mapping"):
            pycolmap.incremental_mapping(db, img_dir, sparse)
    return _split_all(sorted(p for p in sparse.iterdir() if p.is_dir()), ws, sc)


def _split_all(models, ws, sc):
    if not sc.get("split_sides", True):
        return models
    groups, info = side_groups_from_db(ws / "database.db")
    if info:
        save_json(info, ws / "side_split.json")
    if groups is None:
        return models
    out = []
    for m in models:
        subs, _ = split_model_by_side(m, ws / "sparse_sides", groups, ws / "database.db", ws / "images")
        out += subs
    return out


def side_groups_from_db(db_path, max_cut=0.15, min_images=10):
    """Partition images into the two sides of the row with a normalised spectral cut of
    COLMAP's verified-match graph (edge weight = geometric inlier count).

    Few features are shared across a canopy, so a single COLMAP model can join the two
    sides with a wrong (even mirrored) relative pose while each side stays internally
    accurate. The sides form two weakly linked communities in the match graph; if the
    cut is weak (cut / min(volume) < max_cut), each side is registered on its own.
    """
    import sqlite3
    from sklearn.cluster import SpectralClustering
    con = sqlite3.connect(str(db_path))
    names = dict(con.execute("select image_id, name from images"))
    ids = sorted(names)
    pos = {i: k for k, i in enumerate(ids)}
    W = np.zeros((len(ids), len(ids)))
    for pid, rows in con.execute("select pair_id, rows from two_view_geometries where rows > 0"):
        j = pid % 2147483647
        i = (pid - j) // 2147483647
        if i in pos and j in pos:
            W[pos[i], pos[j]] = W[pos[j], pos[i]] = rows
    con.close()
    if len(ids) < 2 * min_images or W.sum() == 0:
        return None, None
    lab = SpectralClustering(2, affinity="precomputed", random_state=0).fit_predict(W + 1e-6)
    cut = W[lab == 0][:, lab == 1].sum()
    vol = min(W[lab == 0].sum(), W[lab == 1].sum())
    ratio = float(cut / max(vol, 1e-9))
    sizes = np.bincount(lab, minlength=2)
    info = {"cut_ratio": ratio, "sizes": sizes.tolist()}
    log.info("Match-graph cut: ratio %.3f, group sizes %s", ratio, sizes.tolist())
    if ratio > max_cut or sizes.min() < min_images:
        return None, info
    return [{names[i] for i, l in zip(ids, lab) if l == k} for k in (0, 1)], info


def split_model_by_side(model_dir: Path, out_root: Path, name_groups, db=None, img_dir=None):
    """Write one sub-model per side (images of the other side deregistered). Returns dirs."""
    import pycolmap
    rec = pycolmap.Reconstruction(str(model_dir))
    reg = list(rec.reg_image_ids())
    groups = [[i for i in reg if rec.image(i).name in g] for g in name_groups]
    groups = [g for g in groups if len(g) >= 10]
    if len(groups) < 2:
        return [model_dir], None
    outs = []
    for g, keep in enumerate(groups):
        sub = pycolmap.Reconstruction(str(model_dir))
        keep = set(keep)
        for iid in list(sub.reg_image_ids()):
            if iid in keep:
                continue
            if hasattr(sub, "deregister_frame"):
                fid = sub.image(iid).frame_id
                if sub.exists_frame(fid) and fid in set(sub.reg_frame_ids()):
                    sub.deregister_frame(fid)
            else:
                sub.deregister_image(iid)
        for pid in list(sub.point3D_ids()):
            if sub.point3D(pid).track.length() < 2:
                sub.delete_point3D(pid)
        d = out_root / f"{model_dir.name}_side{g}"
        d.mkdir(parents=True, exist_ok=True)
        if db is not None:
            # points of a wrongly merged model may rest on cross-side mismatches: re-triangulate
            # every side from scratch with its (internally consistent) poses held fixed
            sub = pycolmap.triangulate_points(sub, str(db), str(img_dir), str(d), clear_points=True)
        sub.write(str(d))
        outs.append(d)
    log.info("Model %s split into %d sides: %s images", model_dir.name, len(groups), [len(g) for g in groups])
    return outs, [len(g) for g in groups]


def export_model(model_dir: Path):
    """COLMAP model -> list of View + sparse points (xyz, rgb, track length)."""
    import pycolmap
    rec = pycolmap.Reconstruction(str(model_dir))
    views = []
    for img in rec.images.values():
        if hasattr(img, "has_pose") and not img.has_pose:
            continue
        cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        cam = rec.cameras[img.camera_id]
        mname = cam.model_name if hasattr(cam, "model_name") else cam.model.name
        c = Camera(mname, int(cam.width), int(cam.height), np.asarray(cam.params, float))
        views.append(View(Path(img.name).stem, c, np.asarray(cfw.rotation.matrix()), np.asarray(cfw.translation),
                          {"rel": img.name}))
    pts = np.array([p.xyz for p in rec.points3D.values()], np.float64).reshape(-1, 3)
    rgb = np.array([p.color for p in rec.points3D.values()], np.uint8).reshape(-1, 3)
    tl = np.array([p.track.length() for p in rec.points3D.values()], np.int32)
    return views, pts, rgb, tl


def run_sfm(cfg, manifest, ws):
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    backend = cfg.sfm.backend
    if backend == "auto":
        backend = "colmap" if shutil.which(cfg.sfm.colmap_bin) else "pycolmap"
    log.info("SfM backend: %s", backend)
    models = run_colmap_cli(cfg, manifest, ws) if backend == "colmap" else run_pycolmap(cfg, manifest, ws)
    if not models:
        raise RuntimeError("COLMAP produced no model")
    summary = []
    for m in models:
        views, pts, rgb, tl = export_model(m)
        out = ws / "export" / m.name
        out.mkdir(parents=True, exist_ok=True)
        save_json([v.to_dict() for v in views], out / "views.json")
        np.savez_compressed(out / "sparse.npz", xyz=pts, rgb=rgb, track=tl)
        fused = ws / "dense" / m.name / "fused.ply"
        summary.append({"model": m.name, "n_views": len(views), "n_points": int(len(pts)),
                        "mean_track": float(tl.mean()) if len(tl) else 0, "dense": fused.exists()})
        log.info("Model %s: %d views, %d sparse points, dense=%s", m.name, len(views), len(pts), fused.exists())
    summary.sort(key=lambda s: -s["n_views"])
    save_json({"backend": backend, "models": summary, "n_images": len(manifest["sfm_images"])}, ws / "sfm_summary.json")
    return summary
