"""Report figures built from results/ only (run after `python -m apple3d.cli figures numbers`).

  python scripts/extra_figures.py            # writes into results/figures/

- alignment_diagnostics: GT-apple mask hit rate and shift scans, ICP vs refined poses
- segment_counts: counts per 1 m row segment and predicted/true ratio
- count_row_overview: the whole-row panel of count_clusters.png
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apple3d import viz  # noqa: E402

res = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
out = res / "figures"
viz.style()
s = json.load(open(res / "summary.json"))

# ---- alignment diagnostics
if all(f"diagnostics_{t}" in s for t in ("icp", "refined")):
    D = {t: s[f"diagnostics_{t}"]["hit_rate"] for t in ("icp", "refined")}
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.9))
    a = [np.mean([h["apple_pts_mean"] for h in D[t].values()]) for t in ("icp", "refined")]
    b = [np.mean([h["non_apple_pts_mean"] for h in D[t].values()]) for t in ("icp", "refined")]
    x = np.arange(2)
    ax[0].bar(x - 0.18, a, 0.34, color=viz.C[0], label="GT apple points")
    ax[0].bar(x + 0.18, b, 0.34, color=viz.INK2, label="all other points")
    for xi, (ai, bi) in enumerate(zip(a, b)):
        ax[0].text(xi - 0.18, ai, f"{ai:.2f}", ha="center", va="bottom", fontsize=7)
        ax[0].text(xi + 0.18, bi, f"{bi:.2f}", ha="center", va="bottom", fontsize=7)
    ax[0].set_xticks(x, ["ICP only", "+ photometric\nrefinement"])
    ax[0].set(ylabel="fraction of views on apple mask", title="Mask hit rate", ylim=(0, 0.5))
    ax[0].legend(fontsize=7)
    ax[0].grid(axis="x", visible=False)
    names = {"along_row": "along row", "vertical_2nd": "vertical", "across_row": "across row"}
    for j, t in enumerate(("icp", "refined")):
        for k, (axn, nm) in enumerate(names.items()):
            sc = np.mean([[h["shift_scan_cm"][axn][str(d)] for d in range(-3, 4)] for h in D[t].values()], 0)
            ax[1 + j].plot(range(-3, 4), sc, "o-", color=viz.C[k], label=nm)
        ax[1 + j].axvline(0, color=viz.INK2, lw=0.8, ls=":")
        ax[1 + j].set(xlabel="shift of the cloud (cm)", title=["Shift scan, ICP poses", "Shift scan, refined poses"][j])
    ax[1].set_ylabel("GT apple hit rate")
    ax[2].legend(fontsize=7)
    viz._save(fig, out, "alignment_diagnostics")

# ---- per-segment counts
run = res / "runs" / "main.npz"
if run.exists():
    r = np.load(run)
    g, p = r["seg_gt"], r["seg_pred"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 2.9), gridspec_kw={"width_ratios": [2, 1]})
    x = np.arange(len(g))
    ax[0].bar(x - 0.2, g, 0.38, color=viz.INK2, label="ground truth")
    ax[0].bar(x + 0.2, p, 0.38, color=viz.C[0], label="ours (default parameters)")
    ax[0].set(xlabel="row segment (1 m each; last one partial)", ylabel="apples", title="Counts along the row")
    ax[0].legend(loc="lower left", fontsize=7)
    full = g >= 0.5 * np.median(g)
    ratio = p / np.maximum(g, 1)
    ax[1].bar(x[full], ratio[full], color=viz.C[0], width=0.6)
    ax[1].axhline(1, color=viz.INK2, lw=1, ls="--")
    ax[1].set(xlabel="row segment", ylabel="predicted / ground truth", ylim=(0, 2.2),
              title=f"Overcount ratio (mean {p[full].sum() / g[full].sum():.2f})")
    viz._save(fig, out, "segment_counts")

# ---- whole-row overview (top panel of count_clusters)
cc = out / "count_clusters.png"
if cc.exists():
    from PIL import Image
    im = Image.open(cc)
    w, h = im.size
    im.crop((0, 0, w, int(h * 0.445))).save(out / "count_row_overview.png")
print("extra figures written to", out)
