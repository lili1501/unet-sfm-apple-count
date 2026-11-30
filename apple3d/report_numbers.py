"""Export results/summary.json + tables as LaTeX macros (results/numbers.tex).

The report never contains hand-typed results: every number is a macro such as
\\OursCount or \\SegFullIoU defined here. Missing values render as a red '??'.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import load_json, log


def _get(d, path, default=None):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def _fmt(v, kind):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return r"\textcolor{red}{??}"
    if kind == "int":
        return f"{int(round(v)):,}".replace(",", "{,}")
    if kind == "pct":
        return f"{100 * v:.1f}\\%"
    if kind == "spct":
        return f"{100 * v:+.1f}\\%"
    if kind == "f3":
        return f"{v:.3f}"
    if kind == "f2":
        return f"{v:.2f}"
    if kind == "f1":
        return f"{v:.1f}"
    if kind == "cm":
        return f"{100 * v:.1f}"
    return str(v)


def write_numbers(cfg):
    res = Path(cfg.paths.results)
    s = load_json(res / "summary.json") if (res / "summary.json").exists() else {}
    M = {}

    def put(name, path, kind, src=None):
        M[name] = _fmt(_get(s if src is None else src, path), kind)

    # data
    put("SegTrainTiles", "segmentation.data.train.tiles", "int")
    put("SegValTiles", "segmentation.data.val.tiles", "int")
    put("SegTestTiles", "segmentation.data.test.tiles", "int")
    put("SegTrainApples", "segmentation.data.train.apples", "int")
    put("SegTestApples", "segmentation.data.test.apples", "int")
    put("SegFgFrac", "segmentation.fg_fraction", "pct")
    # segmentation results
    for v, tag in (("full", "Full"), ("no_border", "NoBorder"), ("no_elastic", "NoElastic")):
        for m, mt in (("iou", "IoU"), ("dice", "Dice"), ("inst_f1", "InstFOne"), ("inst_precision", "InstP"),
                      ("inst_recall", "InstR"), ("count_mae_per_tile", "TileMAE")):
            kind = "f2" if m == "count_mae_per_tile" else "f3"
            put(f"Seg{tag}{mt}", f"segmentation.test_watershed.{v}.{m}", kind)
            put(f"Seg{tag}{mt}CC", f"segmentation.test_cc.{v}.{m}", kind)
    # SfM
    put("SfmImages", "sfm.n_images", "int")
    put("SfmRegistered", "sfm.n_registered", "int")
    put("SfmModels", "sfm.models", "str")
    M["SfmModels"] = _fmt(len(_get(s, "sfm.models", [])) or None, "int")
    models = _get(s, "sfm.models", []) or []
    if models:
        M["SfmSparsePoints"] = _fmt(sum(m["n_points"] for m in models), "int")
        e = [m.get("mean_reproj_error_px") for m in models if m.get("mean_reproj_error_px") is not None]
        M["SfmReproj"] = _fmt(float(np.mean(e)) if e else None, "f2")
    reg = _get(s, "sfm.registration", []) or []
    if reg:
        M["RegRMSE"] = _fmt(float(np.mean([r["inlier_rmse"] for r in reg])), "cm")
        M["RegFitness"] = _fmt(float(np.mean([r["fitness"] for r in reg])), "f2")
        M["RegCamDist"] = _fmt(float(np.median([r["cam_dist_to_row_median_m"] for r in reg])), "f2")
    # two view
    for meth, tag in (("own", "Own"), ("cv5", "Cv")):
        put(f"Tv{tag}RotMed", f"two_view.{meth}.rot_err_median", "f2")
        put(f"Tv{tag}TransMed", f"two_view.{meth}.trans_err_median", "f2")
        put(f"Tv{tag}RotOne", f"two_view.{meth}.frac_rot_lt_1deg", "pct")
        put(f"Tv{tag}TransFive", f"two_view.{meth}.frac_trans_lt_5deg", "pct")
        put(f"Tv{tag}Success", f"two_view.{meth}.success_rate", "pct")
    put("TvPairs", "two_view.n_pairs", "int")
    tvp = res / "tables" / "two_view_pairs.csv"
    if tvp.exists():  # comparison restricted to pairs both solvers can estimate (>= 15 inliers)
        d = pd.read_csv(tvp)
        if "own_inliers" in d and "cv5_inliers" in d:
            v = d[(d.own_inliers >= 15) & (d.cv5_inliers >= 15)]
            M["TvValidPairs"] = _fmt(len(v), "int")
            M["TvUnestimable"] = _fmt(float(((d.own_inliers < 15) & (d.cv5_inliers < 15)).mean()), "pct")
            for meth, tag in (("own", "Own"), ("cv5", "Cv")):
                M[f"TvV{tag}Rot"] = _fmt(float(v[f"{meth}_rot_err"].median()), "f2")
                M[f"TvV{tag}Trans"] = _fmt(float(v[f"{meth}_trans_err"].median()), "f2")
                M[f"TvV{tag}RotOne"] = _fmt(float((v[f"{meth}_rot_err"] < 1).mean()), "pct")
    # counting
    put("GT", "baselines.gt", "int")
    for k, tag in (("count", "Count"), ("precision", "P"), ("recall", "R"), ("f1", "FOne"), ("rel_count_error", "RelErr"),
                   ("loc_err_mean", "Loc"), ("segment_r2", "SegRTwo"), ("tp", "TP"), ("fp", "FP"), ("fn", "FN")):
        kind = {"count": "int", "tp": "int", "fp": "int", "fn": "int", "rel_count_error": "spct", "loc_err_mean": "cm",
                "segment_r2": "f2"}.get(k, "f3")
        put(f"Ours{tag}", f"count_main.metrics.{k}", kind)
    for k, tag in (("count", "Count"), ("precision", "P"), ("recall", "R"), ("f1", "FOne"), ("rel_count_error", "RelErr")):
        put(f"Cv{tag}", f"count_cv.{k}", {"count": "int", "rel_count_error": "spct"}.get(k, "f3"))
    ch = _get(s, "count_cv.chosen", []) or []
    M["CvChosen"] = "; ".join(f"$k{{=}}{c['k']}, \\rho{{=}}{c['min_ratio']:g}, \\varepsilon{{=}}{100 * c['eps']:g}$\\,cm"
                              for c in ch) if ch else _fmt(None, "str")
    put("PerFrameCount", "baselines.per_frame_sum.count", "int")
    put("PerFrameRelErr", "baselines.per_frame_sum.rel_count_error", "spct")
    put("PerFrameMean", "baselines.per_frame_sum.mean_per_frame", "f1")
    put("TrackCount", "baselines.tracking_2d.count", "int")
    put("TrackRelErr", "baselines.tracking_2d.rel_count_error", "spct")
    pf = _get(s, "baselines.per_frame_sum.count")
    gt = _get(s, "baselines.gt")
    if pf and gt:
        M["PerFrameRatio"] = _fmt(pf / gt, "f1")
    # photometric refinement and its effect
    ref = _get(s, "refinement", []) or []
    if ref:
        M["RefNccBefore"] = _fmt(float(np.mean([r["ncc_before"] for r in ref])), "f3")
        M["RefNccAfter"] = _fmt(float(np.mean([r["ncc_after"] for r in ref])), "f3")
        M["RefTransCm"] = _fmt(float(np.mean([r["trans_cm"] for r in ref])), "f1")
        M["RefRotDeg"] = _fmt(float(np.mean([r["rot_deg"] for r in ref])), "f2")
    for tag, mac in (("icp", "Icp"), ("refined", "Refined")):
        h = _get(s, f"diagnostics_{tag}.hit_rate", {}) or {}
        if h:
            M[f"Hit{mac}"] = _fmt(float(np.mean([v["apple_pts_mean"] for v in h.values()])), "f3")
            M[f"HitBg{mac}"] = _fmt(float(np.mean([v["non_apple_pts_mean"] for v in h.values()])), "f3")
    for k, tag in (("count", "Count"), ("precision", "P"), ("recall", "R"), ("f1", "FOne"), ("rel_count_error", "RelErr")):
        put(f"CvIcp{tag}", f"count_cv_icp_poses.{k}", {"count": "int", "rel_count_error": "spct"}.get(k, "f3"))
    fr = _get(s, "failures.fn_reasons", {}) or {}
    fk = _get(s, "failures.fp_kinds", {}) or {}
    M["FnTotal"] = _fmt(sum(fr.values()) if fr else None, "int")
    M["FnClustering"] = _fmt(fr.get("lost in clustering (merged / offset)", 0) if fr else None, "int")
    M["FnVoteRatio"] = _fmt(fr.get("vote ratio too low", 0) if fr else None, "int")
    M["FnFewVotes"] = _fmt(fr.get("too few apple votes (seg. miss / occlusion)", 0) if fr else None, "int")
    M["FpDuplicate"] = _fmt(fk.get("duplicate of a matched apple", 0) if fk else None, "int")
    M["FpNoApple"] = _fmt(fk.get("no apple nearby", 0) if fk else None, "int")
    M["FpOffset"] = _fmt(fk.get("offset from an unmatched apple", 0) if fk else None, "int")
    if ref:
        sc = [100 * (r["scale"] - 1) for r in ref]
        M["RefScaleMin"], M["RefScaleMax"] = _fmt(min(sc), "f1"), _fmt(max(sc), "f1")
        tr = [r["trans_cm"] for r in ref]
        M["RefTransMin"], M["RefTransMax"] = _fmt(min(tr), "f0") if False else f"{min(tr):.0f}", f"{max(tr):.0f}"
        ro = [r["rot_deg"] for r in ref]
        M["RefRotMin"], M["RefRotMax"] = _fmt(min(ro), "f2"), _fmt(max(ro), "f2")
    run = res / "runs" / "main.npz"
    if run.exists():
        r = np.load(run)
        g, pr = r["seg_gt"].astype(float), r["seg_pred"].astype(float)
        full = g >= 0.5 * np.median(g)
        if full.any():
            ratio = pr[full] / g[full]
            M["SegRatio"] = _fmt(float(pr[full].sum() / g[full].sum()), "f2")
            M["SegRatioMin"], M["SegRatioMax"] = _fmt(float(ratio.min()), "f1"), _fmt(float(ratio.max()), "f1")
            M["SegGtMin"], M["SegGtMax"] = _fmt(float(g[full].min()), "int"), _fmt(float(g[full].max()), "int")
    # failures
    put("RecallIsolated", "failures.recall_isolated", "pct")
    put("RecallClustered", "failures.recall_clustered", "pct")
    put("FracClustered", "failures.frac_gt_clustered_10cm", "pct")
    put("MedianViewsVisible", "failures.median_views_visible", "f1")
    # ablation highlights from the CSV
    p = res / "tables" / "count_ablations.csv"
    if p.exists():
        df = pd.read_csv(p)

        def ab(tag, value, col):
            d = df[(df.ablation == tag) & (df.value.astype(str) == str(value))]
            return float(d[col].mean()) if len(d) else None
        M["AbPosesIcpFOne"] = _fmt(ab("poses", "icp", "f1"), "f3")
        M["AbPosesIcpCount"] = _fmt(ab("poses", "icp", "count"), "int")
        M["AbPosesRefinedFOne"] = _fmt(ab("poses", "refined", "f1"), "f3")
        M["AbVisOffFOne"] = _fmt(ab("visibility", "off", "f1"), "f3")
        M["AbVisOnFOne"] = _fmt(ab("visibility", "on", "f1"), "f3")
        M["AbVisOffCount"] = _fmt(ab("visibility", "off", "count"), "int")
        M["AbSplitOffFOne"] = _fmt(ab("split_large", "off", "f1"), "f3")
        M["AbSplitOffCount"] = _fmt(ab("split_large", "off", "count"), "int")
        M["AbKOneCount"] = _fmt(ab("k", 1, "count"), "int")
        M["AbKOneFOne"] = _fmt(ab("k", 1, "f1"), "f3")
        for cl, tag in (("colmap_dense", "Dense"), ("colmap_sparse", "Sparse"), ("dataset", "Dataset")):
            M[f"AbCloud{tag}FOne"] = _fmt(ab("cloud", cl, "f1"), "f3")
            M[f"AbCloud{tag}Count"] = _fmt(ab("cloud", cl, "count"), "int")
        for sm, tag in (("full", "Full"), ("no_border", "NoBorder"), ("no_elastic", "NoElastic")):
            M[f"AbSeg{tag}FOne"] = _fmt(ab("seg_model", sm, "f1"), "f3")
            M[f"AbSeg{tag}Count"] = _fmt(ab("seg_model", sm, "count"), "int")
        kd = df[df.ablation == "k"]
        if len(kd):
            b = kd.loc[kd.f1.idxmax()]
            M["AbBestK"] = _fmt(float(b.value), "int")
            M["AbBestKFOne"] = _fmt(float(b.f1), "f3")
        ed = df[df.ablation == "eps"]
        if len(ed):
            b = ed.loc[ed.f1.idxmax()]
            M["AbBestEps"] = _fmt(float(b.value), "cm")
        for nd, tag in ((0.25, "Quarter"), (0.5, "Half"), (1.0, "One"), (2.0, "Two")):
            M[f"AbNoise{tag}FOne"] = _fmt(ab("pose_noise_deg", nd, "f1"), "f3")
    # every macro the report uses must exist, even before (or without) the result behind it
    tex = Path(__file__).resolve().parents[1] / "report" / "report.tex"
    if tex.exists():
        import re
        defined_elsewhere = {"todo", "figorbox", "IfFileExists", "LaTeX", "TeX", "Big", "Bigg"}
        used = set(re.findall(r"\\([A-Z][A-Za-z]+)", tex.read_text()))
        for name in used - defined_elsewhere:
            M.setdefault(name, _fmt(None, "str"))
    if p.exists():
        rows = [("Default ($k{=}3$, $\\rho{=}0.5$, $\\varepsilon{=}2$\\,cm)", "k", "3"),
                ("No occlusion test", "visibility", "off"), ("No cluster splitting", "split_large", "off"),
                ("$k=1$ (any single view)", "k", "1"), ("$k=10$", "k", "10"),
                ("$\\rho=0$ (no vote ratio)", "min_ratio", "0.0"), ("$\\rho=0.75$", "min_ratio", "0.75"),
                ("$\\varepsilon=1$\\,cm", "eps", "0.01"), ("$\\varepsilon=4$\\,cm", "eps", "0.04"),
                ("U-Net without border loss", "seg_model", "no_border"),
                ("U-Net without elastic aug.", "seg_model", "no_elastic"),
                ("Cloud: COLMAP sparse", "cloud", "colmap_sparse"), ("Poses: ICP only (no refinement)", "poses", "icp")]
        out = []
        for label, tag, val in rows:
            d = df[(df.ablation == tag) & (df.value.astype(str) == val)]
            if not len(d):
                continue
            q = d.mean(numeric_only=True)
            out.append(f"{label} & {_fmt(q['count'], 'int')} & {q['precision']:.3f} & {q['recall']:.3f} & {q['f1']:.3f}\\\\")
        tab = ["\\begin{tabular}{lrccc}", "\\toprule", "Setting & Count & P & R & F1\\\\", "\\midrule"] + out + \
              ["\\bottomrule", "\\end{tabular}"]
        (res / "ablation_table.tex").write_text("\n".join(tab) + "\n")
    lines = ["% auto-generated by `python -m apple3d.cli numbers` -- do not edit"]
    for k, v in sorted(M.items()):
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (res / "numbers.tex").write_text("\n".join(lines) + "\n")
    missing = [k for k, v in M.items() if "??" in v]
    log.info("Wrote %d macros to %s (%d missing: %s)", len(M), res / "numbers.tex", len(missing), missing[:12])
    return M
