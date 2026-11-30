"""Experiment drivers. Each writes machine-readable results under results/."""
from __future__ import annotations

import copy
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .baselines import per_frame_sum, track_2d
from .count.pipeline import Counter, build_world, load_world
from .geom.two_view import estimate_pair, pose_errors, relative_pose_gt, sift_features
from .seg.infer import IMREAD_FLAGS
from .seg.train import evaluate_folder, load_model
from .utils import Timer, get_device, load_json, log, merged, save_json, to_cfg, update_summary


def _res(cfg, *p):
    d = Path(cfg.paths.results).joinpath(*p)
    d.parent.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- segmentation
def eval_segmentation(cfg, variants=None):
    device = get_device(cfg.device)
    work = Path(cfg.paths.work)
    data_dir = work / "seg_data"
    variants = variants or list(cfg.seg.variants)
    rows, all_res = [], {}
    for name in variants:
        ckpt = work / "seg_models" / name / "best.pt"
        if not ckpt.exists():
            log.warning("No checkpoint for %s", name)
            continue
        model, ck = load_model(ckpt, device)
        cs = to_cfg({**dict(cfg.seg), **ck["cs"]})
        thr = sorted({0.3, 0.4, 0.5, 0.6, 0.7, float(cs.threshold)})
        res = evaluate_folder(model, data_dir / "test", cs, device, methods=("cc", "watershed"), thresholds=thr)
        res["_tuned"] = {"threshold": float(cs.threshold), "min_distance": int(cs.min_distance)}
        all_res[name] = res
        for k, r in res.items():
            if k.startswith("_"):
                continue
            m, t = k.split("@")
            rows.append({"variant": name, "instances": m, "threshold": float(t), **r})
    df = pd.DataFrame(rows)
    df.to_csv(_res(cfg, "tables", "seg_test_metrics.csv"), index=False)
    main = {n: r.get(f"watershed@{r['_tuned']['threshold']:g}") for n, r in all_res.items()}
    main_cc = {n: r.get(f"cc@{r['_tuned']['threshold']:g}") for n, r in all_res.items()}
    tuned = {n: r["_tuned"] for n, r in all_res.items()}
    stats = load_json(data_dir / "stats.json")
    update_summary(cfg.paths.results, "segmentation", {"test_watershed": main, "test_cc": main_cc, "tuned": tuned,
                                                       "data": stats["summary"], "fg_fraction": stats["fg_fraction"]})
    log.info("Segmentation test (tuned watershed): %s",
             {n: (round(r["iou"], 3), round(r["inst_f1"], 3)) for n, r in main.items() if r})
    return df


# ---------------------------------------------------------------- SfM summary
def summarize_sfm(cfg):
    work = Path(cfg.paths.work)
    s = load_json(work / "colmap" / "sfm_summary.json")
    try:
        import pycolmap
        for m in s["models"]:
            rec = pycolmap.Reconstruction(str(work / "colmap" / "sparse" / m["model"]))
            m["mean_reproj_error_px"] = float(rec.compute_mean_reprojection_error())
            m["mean_obs_per_image"] = float(np.mean([im.num_points3D for im in rec.images.values()]))
    except Exception as e:  # noqa: BLE001
        log.warning("Could not compute reprojection stats: %s", e)
    s["n_registered"] = int(sum(m["n_views"] for m in s["models"] if m["n_views"] >= 10))
    reg_p = work / "world" / "registration.json"
    if reg_p.exists():
        s["registration"] = load_json(reg_p)
    update_summary(cfg.paths.results, "sfm", s)
    return s


# ---------------------------------------------------------------- two-view study
def two_view_study(cfg, manifest):
    tv = cfg.two_view
    world = load_world(cfg)
    views = {v.name: v for v in world["views"]}
    order = [it for it in manifest["sfm_images"] if it["name"] in views]
    rng = np.random.default_rng(cfg.seed)
    cand = [(i, i + g) for i in range(len(order)) for g in range(1, tv.max_gap + 1) if i + g < len(order)]
    sel = [cand[j] for j in rng.choice(len(cand), min(tv.n_pairs, len(cand)), replace=False)]
    feats = {}

    def feat(i):
        if i not in feats:
            g = cv2.cvtColor(cv2.imread(order[i]["path"], IMREAD_FLAGS), cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, None, fx=tv.feature_scale, fy=tv.feature_scale, interpolation=cv2.INTER_AREA)
            pts, des = sift_features(g, 8000)
            pts = (pts + 0.5) / tv.feature_scale  # OpenCV (centre at 0) -> COLMAP full-res convention
            feats[i] = (pts, des)
        return feats[i]

    rows = []
    with Timer(f"two-view study on {len(sel)} pairs"):
        for i, j in sel:
            vi, vj = views[order[i]["name"]], views[order[j]["name"]]
            Rg, tg, base = relative_pose_gt(vi, vj)
            (p1, d1), (p2, d2) = feat(i), feat(j)
            out = estimate_pair(p1, d1, p2, d2, vi.camera, vj.camera, tv, rng)
            row = {"i": order[i]["name"], "j": order[j]["name"], "gap": j - i, "baseline_m": base,
                   "gt_rot_deg": float(np.degrees(np.arccos(np.clip((np.trace(Rg) - 1) / 2, -1, 1)))),
                   "n_matches": out["n_matches"], "h_inlier_frac": out.get("h_inlier_frac", np.nan),
                   "spread_ratio": out.get("spread_ratio", np.nan)}
            for meth in ("own", "cv5"):
                if meth in out:
                    er, et = pose_errors(out[meth]["R"], out[meth]["t"], Rg, tg)
                    row.update({f"{meth}_rot_err": er, f"{meth}_trans_err": et,
                                f"{meth}_inliers": out[meth]["inliers"], f"{meth}_time": out[meth]["time"]})
            rows.append(row)
            if len(feats) > 64:
                feats.clear()
    df = pd.DataFrame(rows)
    df.to_csv(_res(cfg, "tables", "two_view_pairs.csv"), index=False)
    # categories: near-pure rotation (vertical-sweep neighbours: E is undefined), near-planar
    # matches (8-point degenerate), and general pairs on which the headline numbers are computed
    df["category"] = np.where(df.baseline_m < tv.get("min_baseline", 0.05), "pure_rotation",
                              np.where(df.h_inlier_frac > tv.get("planar_frac", 0.8), "planar", "general"))
    df.to_csv(_res(cfg, "tables", "two_view_pairs.csv"), index=False)
    summ = {"n_pairs": int(len(df)), "categories": df.category.value_counts().to_dict()}
    for meth in ("own", "cv5"):
        if f"{meth}_rot_err" not in df:
            continue
        summ[f"{meth}_by_category"] = {
            c: {"rot_err_median": float(g[f"{meth}_rot_err"].median()),
                "trans_err_median": float(g[f"{meth}_trans_err"].median()), "n": int(len(g))}
            for c, g in df.groupby("category")}
    gen = df[df.category == "general"] if (df.category == "general").any() else df
    for meth in ("own", "cv5"):
        if f"{meth}_rot_err" in gen:
            ok = gen[f"{meth}_rot_err"].notna()
            summ[meth] = {"success_rate": float(ok.mean()), "n_general": int(len(gen)),
                          "rot_err_median": float(gen.loc[ok, f"{meth}_rot_err"].median()),
                          "trans_err_median": float(gen.loc[ok, f"{meth}_trans_err"].median()),
                          "rot_err_mean": float(gen.loc[ok, f"{meth}_rot_err"].mean()),
                          "trans_err_mean": float(gen.loc[ok, f"{meth}_trans_err"].mean()),
                          "frac_rot_lt_1deg": float((gen.loc[ok, f"{meth}_rot_err"] < 1).mean()),
                          "frac_trans_lt_5deg": float((gen.loc[ok, f"{meth}_trans_err"] < 5).mean()),
                          "time_median_s": float(gen.loc[ok, f"{meth}_time"].median())}
    g = df[(df.category == "general") & df.own_rot_err.notna()] if "own_rot_err" in df else df.iloc[:0]
    if len(g) > 5:
        med = g.spread_ratio.median()
        summ["own_rot_err_median_narrow_spread"] = float(g[g.spread_ratio < med].own_rot_err.median())
        summ["own_rot_err_median_wide_spread"] = float(g[g.spread_ratio >= med].own_rot_err.median())
        summ["cv5_rot_err_median_narrow_spread"] = float(g[g.spread_ratio < med].cv5_rot_err.median())
        summ["cv5_rot_err_median_wide_spread"] = float(g[g.spread_ratio >= med].cv5_rot_err.median())
        summ["spread_ratio_median"] = float(med)
    update_summary(cfg.paths.results, "two_view", summ)
    log.info("Two-view: %s", summ)
    return df


# ---------------------------------------------------------------- counting
def _save_run(cfg, name, out):
    d = _res(cfg, "runs", f"{name}.npz")
    np.savez_compressed(d, centers=out["centers"], matches=out["matches"],
                        seg_edges=out["segments"]["edges"], seg_gt=out["segments"]["gt"],
                        seg_pred=out["segments"]["pred"],
                        n_points=np.array([c["n_points"] for c in out["clusters"]]))


def count_main(cfg, manifest):
    world = build_world(cfg, manifest)
    counter = Counter(cfg, world, Path(cfg.paths.work) / "masks")
    out = counter.run(keep_points=True)
    _save_run(cfg, "main", out)
    np.savez_compressed(_res(cfg, "runs", "main_points.npz"), apple_points=out["apple_points"],
                        point_labels=out["point_labels"])
    m = out["metrics"]
    from .count.evaluate import r2
    m["segment_r2"] = r2(out["segments"]["gt"], out["segments"]["pred"])
    update_summary(cfg.paths.results, "count_main", {"metrics": m, "config": dict(cfg.count)})
    log.info("3D count: %d (GT %d)  P %.3f R %.3f F1 %.3f", m["count"], m["gt"], m["precision"], m["recall"], m["f1"])
    count_cross_validated(cfg, counter)
    return counter, out


def count_cross_validated(cfg, counter, save=True):
    """Choose (k, rho, eps) without touching the evaluation apples: 2-fold cross-validation
    along the row. Parameters are tuned on one half of the row (by F1) and evaluated on the
    other half; TP/FP/FN of the two held-out halves are pooled into the reported metrics."""
    from .count.evaluate import count_metrics, row_frame
    cv = cfg.get("count_cv", {})
    grid_k = cv.get("k", [2, 3, 4, 6])
    grid_r = cv.get("min_ratio", [0.3, 0.5, 0.6, 0.75, 0.85])
    grid_e = cv.get("eps", [0.015, 0.02, 0.03])
    gt = counter.world["gt_centers"]
    c, V = row_frame(gt)
    g_al = (gt - c) @ V[0]
    mid = float(np.median(g_al))
    folds = [g_al < mid, g_al >= mid]
    runs = []
    for k in grid_k:
        for r in grid_r:
            for e in grid_e:
                o = counter.run(merged(cfg.count, k=k, min_ratio=r, eps=e))
                p_al = (o["centers"] - c) @ V[0] if len(o["centers"]) else np.zeros(0)
                per_fold = []
                for f in (0, 1):
                    pm = p_al < mid if f == 0 else p_al >= mid
                    m, _ = count_metrics(o["centers"][pm], gt[folds[f]], cfg.count.match_dist)
                    per_fold.append(m)
                runs.append({"k": k, "min_ratio": r, "eps": e, "folds": per_fold})
    tp = fp = fn = 0
    chosen = []
    for f in (0, 1):
        best = max(runs, key=lambda q: q["folds"][1 - f]["f1"])  # tuned on the other half
        m = best["folds"][f]
        tp, fp, fn = tp + m["tp"], fp + m["fp"], fn + m["fn"]
        chosen.append({"fold": f, "k": best["k"], "min_ratio": best["min_ratio"], "eps": best["eps"],
                       "tune_f1": best["folds"][1 - f]["f1"], "test_f1": m["f1"]})
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    ngt = len(gt)
    res = {"count": int(tp + fp), "gt": int(ngt), "rel_count_error": float((tp + fp - ngt) / ngt),
           "precision": float(P), "recall": float(R), "f1": float(2 * P * R / max(P + R, 1e-9)),
           "tp": int(tp), "fp": int(fp), "fn": int(fn), "chosen": chosen, "grid_size": len(runs)}
    if not save:
        return res
    pd.DataFrame([{"k": q["k"], "min_ratio": q["min_ratio"], "eps": q["eps"],
                   **{f"f1_fold{f}": q["folds"][f]["f1"] for f in (0, 1)}} for q in runs]).to_csv(
        _res(cfg, "tables", "count_cv_grid.csv"), index=False)
    update_summary(cfg.paths.results, "count_cv", res)
    log.info("Row-CV 3D count: %d (GT %d) P %.3f R %.3f F1 %.3f; chosen %s", res["count"], ngt, P, R, res["f1"],
             [(c_["k"], c_["min_ratio"], c_["eps"]) for c_ in chosen])
    return res


def run_baselines(cfg, manifest):
    mask_dir = Path(cfg.paths.work) / "masks" / cfg.count.seg_model
    pf, per = per_frame_sum(manifest, mask_dir)
    tr = track_2d(manifest, mask_dir, cfg.baselines)
    world = load_world(cfg)
    ngt = int(len(world["gt_centers"]))
    res = {"gt": ngt, "per_frame_sum": pf, "tracking_2d": tr}
    for k in ("per_frame_sum", "tracking_2d"):
        res[k]["rel_count_error"] = (res[k]["count"] - ngt) / ngt
    pd.Series(per).to_csv(_res(cfg, "tables", "per_frame_counts.csv"))
    update_summary(cfg.paths.results, "baselines", res)
    log.info("Baselines: per-frame %d, 2D tracking %d, GT %d", pf["count"], tr["count"], ngt)
    return res


def ablations(cfg, manifest, counter=None):
    world = load_world(cfg)
    counter = counter or Counter(cfg, world, Path(cfg.paths.work) / "masks")
    ab, rows = cfg.ablation, []
    base = cfg.count

    def run(tag, value, noise=0.0, seed=0, **over):
        cc = merged(base, **over)
        o = counter.run(cc, noise_deg=noise, noise_seed=seed)
        rows.append({"ablation": tag, "value": value, **{k: v for k, v in o["metrics"].items()
                                                         if not isinstance(v, (list, dict))}})
        return o

    for k in ab.k:
        run("k", k, k=k)
    for r in ab.min_ratio:
        run("min_ratio", r, min_ratio=r)
    for e in ab.eps:
        run("eps", e, eps=e)
    run("visibility", "off", visibility=False)
    run("visibility", "on", visibility=True)
    for vis in (True, False):  # k sweep without the occlusion test, to show the interaction
        if not vis:
            for k in ab.k:
                run("k_novis", k, k=k, visibility=False)
    run("split_large", "off", split_large=False)
    run("split_large", "on", split_large=True)
    for cl in [c for c in ("colmap_dense", "colmap_sparse", "dataset") if c in world["clouds"]]:
        run("cloud", cl, cloud=cl)
    for sm in cfg.seg.variants:
        if (Path(cfg.paths.work) / "masks" / sm).exists():
            run("seg_model", sm, seg_model=sm)
    if (Path(cfg.paths.work) / "world" / "views_icp.json").exists():
        c_icp = Counter(cfg, load_world(cfg, poses="icp"), Path(cfg.paths.work) / "masks")
        o = c_icp.run(base)
        rows.append({"ablation": "poses", "value": "icp", **{k: v for k, v in o["metrics"].items()
                                                              if not isinstance(v, (list, dict))}})
        run("poses", "refined")
        cv_icp = count_cross_validated(cfg, c_icp, save=False)
        update_summary(cfg.paths.results, "count_cv_icp_poses", cv_icp)
        del c_icp
    for nd in ab.pose_noise_deg:
        reps = 1 if nd == 0 else ab.pose_noise_repeats
        for s in range(reps):
            run("pose_noise_deg", nd, noise=nd, seed=s)
            counter._votes = {k: v for k, v in counter._votes.items() if k[3] == 0}  # free memory
    df = pd.DataFrame(rows)
    df.to_csv(_res(cfg, "tables", "count_ablations.csv"), index=False)
    update_summary(cfg.paths.results, "ablations_file", "tables/count_ablations.csv")
    return df
