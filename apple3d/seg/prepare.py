"""Build the cached segmentation dataset (resized tiles, targets, border weight maps)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..data.discover import raw_image_id
from ..data.masks import binary_target, border_weight_map, polygons_to_instances
from ..utils import log, save_json


def make_split(tiles, cfg_seg, seed=0):
    rng = np.random.default_rng(seed)
    if cfg_seg.split == "official" and any(t["official_split"] == "val" for t in tiles):
        test = [t for t in tiles if t["official_split"] in ("val", "test")]
        rest = [t for t in tiles if t not in test]
        idx = rng.permutation(len(rest))
        nval = max(1, int(round(0.1 * len(rest))))
        val = [rest[i] for i in idx[:nval]]
        train = [rest[i] for i in idx[nval:]]
    else:
        raws = sorted({raw_image_id(t["name"]) for t in tiles})
        order = [raws[i] for i in rng.permutation(len(raws))]
        nt, nv = cfg_seg.n_test_images, cfg_seg.n_val_images
        if len(raws) < nt + nv + 1:  # tiny datasets (synthetic tests)
            nt, nv = 1, 1
        test_r, val_r = set(order[:nt]), set(order[nt:nt + nv])
        test = [t for t in tiles if raw_image_id(t["name"]) in test_r]
        val = [t for t in tiles if raw_image_id(t["name"]) in val_r]
        train = [t for t in tiles if raw_image_id(t["name"]) not in test_r | val_r]
    return {"train": train, "val": val, "test": test}


def prepare_seg_data(manifest, cfg, out_dir):
    cs = cfg.seg
    out_dir = Path(out_dir)
    split = make_split(manifest["tiles"], cs, cfg.seed)
    info = {k: [t["name"] for t in v] for k, v in split.items()}
    log.info("Segmentation split: %s", {k: len(v) for k, v in info.items()})
    # first pass: rasterise, then class frequencies on the training set
    cache = {}
    for name, tiles in split.items():
        for t in tiles:
            img = cv2.imread(t["image"], cv2.IMREAD_COLOR)[:, :, ::-1]
            h0, w0 = img.shape[:2]
            h, w = int(round(h0 * cs.scale)), int(round(w0 * cs.scale))
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            inst = polygons_to_instances(t["polygons"], h, w, scale=cs.scale)
            tgt = binary_target(inst, cs.separate_touching)
            cache[(name, t["name"])] = (img, inst, tgt)
    fg = np.mean([cache[("train", t["name"])][2].mean() for t in split["train"]])
    class_w = (0.5 / (1 - fg), 0.5 / fg)  # balance so both classes have equal total weight
    log.info("Foreground fraction %.4f -> class weights bg=%.3f fg=%.3f", fg, *class_w)
    stats = {"fg_fraction": float(fg), "class_w": class_w, "split": info,
             "n_instances": {}, "instance_area_px": {}}
    for (name, tname), (img, inst, tgt) in cache.items():
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        wb = border_weight_map(inst, tgt, cs.w0, cs.sigma, class_w)
        wc = np.where(tgt > 0, class_w[1], class_w[0]).astype(np.float32)
        np.savez_compressed(d / f"{tname}.npz", img=img, inst=inst, target=tgt,
                            w_border=wb.astype(np.float16), w_class=wc.astype(np.float16))
        stats["n_instances"].setdefault(name, []).append(int(inst.max()))
        if inst.max() > 0:
            areas = np.bincount(inst.ravel())[1:]
            stats["instance_area_px"].setdefault(name, []).extend(areas[areas > 0].tolist())
    summ = {k: {"tiles": len(v), "apples": int(np.sum(stats["n_instances"].get(k, [0]))),
                "median_area_px": float(np.median(stats["instance_area_px"].get(k, [0])))}
            for k, v in split.items()}
    stats["summary"] = summ
    save_json(stats, out_dir / "stats.json")
    log.info("Prepared segmentation data: %s", summ)
    return stats
