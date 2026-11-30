"""All report figures. Reads only work/ caches and results/ files."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .utils import load_json, log  # noqa: E402

# validated categorical palette (fixed order) + text tokens
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
APPLE, GT_C, FP_C, FN_C = "#e34948", "#2a78d6", "#eb6834", "#6250d6"


def style():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "figure.constrained_layout.use": True, "savefig.bbox": "tight", "font.size": 9,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "lines.linewidth": 2,
        "lines.markersize": 5, "legend.frameon": False, "axes.prop_cycle": matplotlib.cycler(color=C)})


def _save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    log.info("figure %s", name)


def _overlay(img, inst, alpha=0.45):
    rng = np.random.default_rng(1)
    cols = rng.integers(60, 255, (int(inst.max()) + 1, 3))
    cols[0] = 0
    o = img.copy()
    m = inst > 0
    o[m] = (alpha * cols[inst[m]] + (1 - alpha) * img[m]).astype(np.uint8)
    edges = cv2.morphologyEx((inst > 0).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3))) > 0
    b = cv2.morphologyEx(inst.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3))) > 0
    o[edges | b] = (255, 255, 255)
    return o


# ---------------------------------------------------------------- segmentation
def fig_weight_map(work, out):
    files = sorted((work / "seg_data" / "train").glob("*.npz"))
    if not files:
        return
    best = max(files[:60], key=lambda f: np.load(f)["inst"].max())
    d = np.load(best)
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.1))
    for a in ax:
        a.axis("off")
    ax[0].imshow(d["img"]); ax[0].set_title("Image tile")
    ax[1].imshow(d["target"], cmap="gray"); ax[1].set_title("Target (gaps between touching apples)")
    im = ax[2].imshow(d["w_border"].astype(np.float32), cmap="magma"); ax[2].set_title("Border weight map w(x)")
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    _save(fig, out, "seg_weight_map")


def fig_seg_examples(cfg, work, out):
    import torch  # noqa: F401
    from .seg.postprocess import instances_from_prob
    from .seg.train import evaluate_folder, load_model
    from .utils import get_device, to_cfg
    device = get_device(cfg.device)
    rows = []
    for name in ("full", "no_border"):
        ck = work / "seg_models" / name / "best.pt"
        if ck.exists():
            model, c = load_model(ck, device)
            cs = to_cfg({**dict(cfg.seg), **c["cs"]})
            _, preds = evaluate_folder(model, work / "seg_data" / "test", cs, device, return_preds=True)
            rows.append((name, cs, preds))
    if not rows:
        return
    preds0 = rows[0][2]
    order = np.argsort([-p[2].max() for p in preds0])[:3]  # most crowded tiles
    ncol = 2 + len(rows)
    fig, ax = plt.subplots(len(order), ncol, figsize=(2.4 * ncol, 2.4 * len(order)))
    ax = np.atleast_2d(ax)
    for r, i in enumerate(order):
        name0, img, gt, _ = preds0[i]
        ax[r, 0].imshow(img); ax[r, 1].imshow(_overlay(img, gt))
        for j, (name, cs, preds) in enumerate(rows):
            prob = preds[i][3]
            inst = instances_from_prob(prob, cs.threshold, cs.instance_method, cs.min_area, cs.min_distance)
            ax[r, 2 + j].imshow(_overlay(img, inst))
            if r == 0:
                ax[r, 2 + j].set_title({"full": "U-Net (border loss)", "no_border": "U-Net (no border loss)"}[name])
        if r == 0:
            ax[r, 0].set_title("Test tile"); ax[r, 1].set_title(f"Ground truth")
    for a in ax.ravel():
        a.axis("off")
    _save(fig, out, "seg_examples")


def fig_training_curves(cfg, work, out):
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
    for j, name in enumerate(cfg.seg.variants):
        p = work / "seg_models" / name / "history.csv"
        if not p.exists():
            continue
        h = pd.read_csv(p)
        ax[0].plot(h.epoch, h.loss, color=C[j], label=name, lw=1.2)
        e = h.dropna(subset=["val_iou"])
        ax[1].plot(e.epoch, e.val_iou, color=C[j], label=name)
        ax[2].plot(e.epoch, e.val_inst_f1, color=C[j], label=name)
    ax[0].set(title="Training loss", xlabel="epoch", yscale="log")
    ax[1].set(title="Validation IoU", xlabel="epoch")
    ax[2].set(title="Validation instance F1", xlabel="epoch")
    ax[2].legend()
    _save(fig, out, "seg_training_curves")


# ---------------------------------------------------------------- geometry
def _row_proj(world, X):
    from .count.evaluate import row_frame
    c, V = row_frame(world["gt_centers"])
    return (X - c) @ V.T


def fig_scene(cfg, world, out):
    from .count.pipeline import get_cloud
    _, xyz, rgb = get_cloud(world, "dataset", 0.02)
    P = _row_proj(world, xyz)
    G = _row_proj(world, world["gt_centers"])
    Cc = _row_proj(world, np.array([v.center for v in world["views"]]))
    # choose the "up" axis as the one along which cameras vary least... cameras sweep vertically; use the
    # axis with the largest GT spread after the row axis as height
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True)
    ax[0].scatter(P[:, 0], P[:, 2], s=0.05, c=rgb / 255, rasterized=True)
    ax[0].scatter(Cc[:, 0], Cc[:, 2], s=4, c=C[0], label="registered cameras")
    ax[0].set(title="Top view: dataset cloud, registered COLMAP cameras", ylabel="across row (m)")
    ax[0].set_aspect("equal"); ax[0].legend(loc="upper right")
    ax[1].scatter(P[:, 0], P[:, 1], s=0.05, c=rgb / 255, rasterized=True)
    ax[1].scatter(G[:, 0], G[:, 1], s=2, c=GT_C, label=f"GT apples (n={len(G)})")
    ax[1].set(title="Side view with ground-truth apple centres", xlabel="along row (m)", ylabel="2nd axis (m)")
    ax[1].set_aspect("equal"); ax[1].legend(loc="upper right")
    _save(fig, out, "scene_registration")


def fig_two_view(cfg, out):
    p = Path(cfg.paths.results) / "tables" / "two_view_pairs.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.9))
    for j, (meth, lab) in enumerate([("own", "own 8-pt + RANSAC"), ("cv5", "OpenCV 5-pt (reference)")]):
        for k, (col, a) in enumerate([("rot_err", ax[0]), ("trans_err", ax[1])]):
            v = np.sort(df[f"{meth}_{col}"].dropna().values)
            if len(v):
                a.plot(v, np.arange(1, len(v) + 1) / len(df), color=C[j], label=lab)
    ax[0].set(xscale="log", title="Rotation error vs COLMAP (all pairs)", xlabel="degrees", ylabel="fraction of pairs")
    ax[1].set(xscale="log", title="Translation direction error", xlabel="degrees")
    ax[0].legend(loc="lower right")
    cats = [("general", C[0]), ("planar", C[3]), ("pure_rotation", C[6])]
    if "category" in df:
        for cname, col in cats:
            d = df[df.category == cname]
            if len(d):
                ax[2].scatter(d.spread_ratio, d.own_rot_err, s=12, color=col, label=cname.replace("_", " "))
        ax[2].set(yscale="log", title="Own pipeline: error vs match spread", ylabel="rotation error (deg)",
                  xlabel="match spread ratio (minor / major std)")
        ax[2].legend(fontsize=7)
    _save(fig, out, "two_view_errors")


# ---------------------------------------------------------------- counting
def fig_count_cloud(cfg, world, out):
    res = Path(cfg.paths.results)
    p = res / "runs" / "main_points.npz"
    if not p.exists():
        return
    d = np.load(p)
    r = np.load(res / "runs" / "main.npz")
    A = _row_proj(world, d["apple_points"])
    G = _row_proj(world, world["gt_centers"])
    Pc = _row_proj(world, r["centers"])
    m = r["matches"]
    matched_gt = np.zeros(len(G), bool); matched_gt[m[:, 1]] = True
    matched_p = np.zeros(len(Pc), bool)
    if len(m):
        matched_p[m[:, 0]] = True
    xs = G[:, 0]
    lo = np.percentile(xs, 40); hi = lo + 2.0  # 2 m zoom window
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.4))
    ax[0].scatter(A[:, 0], A[:, 1], s=0.05, c=APPLE, alpha=0.4, rasterized=True)
    ax[0].scatter(G[:, 0], G[:, 1], s=3, facecolors="none", edgecolors=GT_C, lw=0.4)
    ax[0].axvspan(lo, hi, color=GRID, zorder=-1)
    ax[0].set(title="Apple-labelled points (red) and GT centres (blue), whole row", ylabel="m")
    ax[0].set_aspect("equal")
    sel = lambda X: (X[:, 0] > lo) & (X[:, 0] < hi)  # noqa: E731
    sa = sel(A)
    lab = d["point_labels"]
    rng = np.random.default_rng(0)
    cols = np.array(C)[rng.integers(0, len(C), max(lab.max() + 1, 1))] if lab.max() >= 0 else np.array([INK2])
    cc = np.where(lab[sa] >= 0, cols[np.maximum(lab[sa], 0)], "#bbbbbb")
    ax[1].scatter(A[sa, 0], A[sa, 1], s=0.4, c=cc, rasterized=True)
    sg, sp = sel(G), sel(Pc)
    ax[1].scatter(G[sg & matched_gt, 0], G[sg & matched_gt, 1], s=40, facecolors="none", edgecolors=GT_C, lw=1,
                  label="GT matched")
    ax[1].scatter(G[sg & ~matched_gt, 0], G[sg & ~matched_gt, 1], s=40, marker="s", facecolors="none",
                  edgecolors=FN_C, lw=1.2, label="GT missed (FN)")
    ax[1].scatter(Pc[sp & ~matched_p, 0], Pc[sp & ~matched_p, 1], s=40, marker="x", c=FP_C, lw=1.2,
                  label="false positive")
    ax[1].set(title="Zoom (2 m): DBSCAN clusters coloured by id", xlabel="along row (m)", ylabel="m",
              xlim=(lo, hi))
    ax[1].set_aspect("equal", adjustable="datalim")
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    _save(fig, out, "count_clusters")


def fig_count_bars(cfg, out):
    s = load_json(Path(cfg.paths.results) / "summary.json")
    if "baselines" not in s or "count_main" not in s:
        return
    gt = s["baselines"]["gt"]
    names = ["Ground truth", "Per-frame sum", "2D tracking", "Ours (3D)"]
    ours = s["count_cv"]["count"] if "count_cv" in s else s["count_main"]["metrics"]["count"]
    vals = [gt, s["baselines"]["per_frame_sum"]["count"], s["baselines"]["tracking_2d"]["count"], ours]
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    cols = [INK2, C[1], C[3], C[0]]
    b = ax.barh(names[::-1], vals[::-1], color=cols[::-1], height=0.6)
    for bar, v in zip(b, vals[::-1]):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f"  {v:,} ({(v - gt) / gt:+.0%})" if v != gt
                else f"  {v:,}", va="center", color=INK, fontsize=8)
    ax.set(xscale="log", title="Apple count for the 11-tree row", xlabel="apples (log scale)")
    ax.grid(axis="y", visible=False)
    _save(fig, out, "count_vs_baselines")


def fig_ablations(cfg, out):
    p = Path(cfg.paths.results) / "tables" / "count_ablations.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    gt = df["gt"].iloc[0]

    def panel(ax_c, ax_f, tag, xlabel, extra=None, log_x=False):
        d = df[df.ablation == tag].groupby("value", as_index=False).mean(numeric_only=True)
        d = d.sort_values("value")
        ax_c.plot(d.value, d["count"], "o-", color=C[0], label="visibility on" if extra else None)
        ax_f.plot(d.value, d.f1, "o-", color=C[0], label="F1")
        ax_f.plot(d.value, d.precision, "s--", color=C[2], lw=1.2, label="precision")
        ax_f.plot(d.value, d.recall, "^--", color=C[1], lw=1.2, label="recall")
        if extra is not None:
            e = df[df.ablation == extra].groupby("value", as_index=False).mean(numeric_only=True).sort_values("value")
            ax_c.plot(e.value, e["count"], "o:", color=C[6], label="visibility off")
            ax_f.plot(e.value, e.f1, "o:", color=C[6], lw=1.2, label="F1 (vis. off)")
            ax_c.legend()
        ax_c.axhline(gt, color=INK2, lw=1, ls="--")
        ax_c.text(ax_c.get_xlim()[0], gt, " GT", va="bottom", color=INK2, fontsize=7)
        ax_c.set(xlabel=xlabel, ylabel="count")
        ax_f.set(xlabel=xlabel, ylim=(0, 1))
        if log_x:
            ax_c.set_xscale("log"); ax_f.set_xscale("log")

    fig, ax = plt.subplots(2, 3, figsize=(10.5, 5.2))
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    panel(ax[0, 0], ax[1, 0], "k", "minimum agreeing views k", extra="k_novis")
    panel(ax[0, 1], ax[1, 1], "eps", "DBSCAN radius eps (m)")
    panel(ax[0, 2], ax[1, 2], "min_ratio", "min. vote ratio (apple / visible)")
    ax[1, 0].legend(fontsize=7)
    ax[0, 0].set_title("Agreeing views k"); ax[0, 1].set_title("DBSCAN radius"); ax[0, 2].set_title("Vote ratio")
    _save(fig, out, "count_ablations")


def fig_pose_noise(cfg, out):
    p = Path(cfg.paths.results) / "tables" / "count_ablations.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    d = df[df.ablation == "pose_noise_deg"].copy()
    d["value"] = d.value.astype(float)
    g = d.groupby("value").agg(f1=("f1", "mean"), f1s=("f1", "std"), cnt=("count", "mean")).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
    ax[0].errorbar(g.value, g.f1, yerr=g.f1s.fillna(0), fmt="o-", color=C[0], capsize=2)
    ax[0].set(xscale="symlog", xlabel="rotation noise per camera (deg, σ)", ylabel="F1", ylim=(0, 1),
              title="Counting F1 vs pose error")
    ax[1].plot(g.value, g.cnt, "o-", color=C[0])
    ax[1].axhline(df["gt"].iloc[0], color=INK2, lw=1, ls="--")
    ax[1].set(xscale="symlog", xlabel="rotation noise per camera (deg, σ)", ylabel="count", title="Count vs pose error")
    s = load_json(Path(cfg.paths.results) / "summary.json")
    tv = s.get("two_view", {}).get("own")
    if tv:
        for a in ax:
            a.axvline(tv["rot_err_median"], color=C[1], lw=1, ls=":")
        ax[0].text(tv["rot_err_median"], 0.05, " own two-view\n median error", color=C[1], fontsize=7)
    _save(fig, out, "pose_noise")


def fig_segments(cfg, out):
    p = Path(cfg.paths.results) / "runs" / "main.npz"
    if not p.exists():
        return
    r = np.load(p)
    gt, pr = r["seg_gt"], r["seg_pred"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 2.9), gridspec_kw={"width_ratios": [2, 1]})
    x = np.arange(len(gt))
    ax[0].bar(x - 0.2, gt, 0.38, color=INK2, label="ground truth")
    ax[0].bar(x + 0.2, pr, 0.38, color=C[0], label="ours (3D)")
    ax[0].set(xlabel=f"row segment ({cfg.count.segment_len:g} m each)", ylabel="apples", title="Counts along the row")
    ax[0].legend()
    m = max(gt.max(), pr.max()) * 1.05
    ax[1].plot([0, m], [0, m], color=GRID, lw=1)
    ax[1].scatter(gt, pr, s=18, color=C[0])
    from .count.evaluate import r2
    ax[1].set(xlabel="GT per segment", ylabel="predicted", title=f"R² = {r2(gt, pr):.2f}", xlim=(0, m), ylim=(0, m))
    ax[1].set_aspect("equal")
    _save(fig, out, "segment_counts")


def fig_failures(cfg, out):
    p = Path(cfg.paths.results) / "tables" / "gt_apple_analysis.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.9))
    bins = np.array([0, 0.05, 0.075, 0.1, 0.15, 0.25, 10])
    df["nn_bin"] = pd.cut(df.nn_gt_dist, bins)
    g = df.groupby("nn_bin", observed=True).matched.agg(["mean", "size"])
    ax[0].bar(range(len(g)), g["mean"], color=C[0], width=0.6)
    ax[0].set_xticks(range(len(g)), [f"{b.left*100:.0f}-{b.right*100:.0f}" if b.right < 5 else f">{b.left*100:.0f}"
                                     for b in g.index], rotation=0, fontsize=7)
    ax[0].set(xlabel="distance to nearest other apple (cm)", ylabel="recall", ylim=(0, 1), title="Clustered fruit")
    vb = np.array([-1, 0, 2, 4, 8, 16, 1000])
    df["vis_bin"] = pd.cut(df.n_views_visible, vb)
    g = df.groupby("vis_bin", observed=True).matched.agg(["mean", "size"])
    ax[1].bar(range(len(g)), g["mean"], color=C[0], width=0.6)
    ax[1].set_xticks(range(len(g)), [f"{int(b.left)+1}-{int(b.right)}" if b.right < 1000 else f">{int(b.left)}"
                                     for b in g.index], fontsize=7)
    ax[1].set(xlabel="views in which the apple centre is unoccluded", ylabel="recall", ylim=(0, 1),
              title="Occlusion")
    cats = df[~df.matched].fn_reason.value_counts() if "fn_reason" in df else pd.Series(dtype=int)
    if len(cats):
        ax[2].barh(cats.index[::-1], cats.values[::-1], color=C[1], height=0.6)
    else:
        ax[2].text(0.5, 0.5, "no missed apples", ha="center", va="center", transform=ax[2].transAxes, color=INK2)
    ax[2].set(title=f"Why apples were missed (n={int((~df.matched).sum())})", xlabel="apples")
    ax[2].grid(axis="y", visible=False)
    _save(fig, out, "failure_analysis")


def make_all(cfg):
    style()
    work, out = Path(cfg.paths.work), Path(cfg.paths.results) / "figures"
    for f in (lambda: fig_pipeline(out), lambda: fig_weight_map(work, out), lambda: fig_training_curves(cfg, work, out),
              lambda: fig_seg_examples(cfg, work, out), lambda: fig_two_view(cfg, out),
              lambda: fig_count_bars(cfg, out), lambda: fig_ablations(cfg, out), lambda: fig_pose_noise(cfg, out),
              lambda: fig_segments(cfg, out), lambda: fig_failures(cfg, out)):
        try:
            f()
        except Exception as e:  # noqa: BLE001
            log.exception("figure failed: %s", e)
    try:
        from .count.pipeline import load_world
        world = load_world(cfg)
        fig_scene(cfg, world, out)
        fig_count_cloud(cfg, world, out)
    except Exception as e:  # noqa: BLE001
        log.exception("3D figures failed: %s", e)


def fig_pipeline(out):
    """Static schematic of the method (Fig. 1)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    style()
    fig, ax = plt.subplots(figsize=(10.5, 2.6))
    ax.set_xlim(0, 10.75); ax.set_ylim(-0.3, 2.75); ax.axis("off")
    boxes = [
        (0.1, 1.45, "582 images\n(both sides of row)", INK2),
        (2.2, 1.45, "U-Net\n(border loss, elastic aug.)\n+ watershed", C[1]),
        (2.2, 0.15, "COLMAP SfM\n(one model per side;\nmatch-graph split as fallback)", C[0]),
        (4.5, 0.15, "ICP + photometric\nrefinement to the\ngeoreferenced cloud", C[0]),
        (4.5, 1.45, "Apple masks\nper image", C[1]),
        (6.6, 0.8, "Multi-view voting on\nthe coloured cloud\nx = K[R|t]X + distortion\nz-buffer occlusion test", C[2]),
        (8.85, 0.8, "DBSCAN clusters\n= apples\n(count + 3D position)", C[6]),
    ]
    w, h = 1.85, 1.0
    for x, y, txt, col in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=col, lw=1.6))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.6, color=INK)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, lw=1.2, color=INK2))
    arrow(0.1 + w, 1.95, 2.2, 1.95)
    arrow(1.0, 1.45, 2.2, 0.65)
    arrow(2.2 + w, 1.95, 4.5, 1.95)
    arrow(2.2 + w, 0.65, 4.5, 0.65)
    arrow(4.5 + w, 1.95, 6.6, 1.45)
    arrow(4.5 + w, 0.65, 6.6, 1.15)
    arrow(6.6 + w, 1.3, 8.85, 1.3)
    ax.text(4.4, 2.6, "2D segmentation", color=C[1], fontsize=8.5, fontweight="bold", ha="center")
    ax.text(4.4, -0.2, "camera geometry", color=C[0], fontsize=8.5, fontweight="bold", ha="center")
    ax.text(8.6, 2.05, "3D association and counting", color=C[2], fontsize=8.5, fontweight="bold", ha="center")
    _save(fig, out, "pipeline")
