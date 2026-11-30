"""Tiled U-Net inference over the full-resolution SfM image sequence."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..utils import Timer, get_device, log, save_json
from .postprocess import instances_from_prob
from .train import load_model, predict_prob

# COLMAP reads the stored pixel grid; ignore EXIF orientation so masks and poses agree.
IMREAD_FLAGS = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION


def read_sfm_image(path, scale):
    img = cv2.imread(str(path), IMREAD_FLAGS)
    if img is None:
        raise IOError(path)
    img = img[:, :, ::-1]
    full_hw = img.shape[:2]
    if scale != 1.0:
        img = cv2.resize(img, (int(round(img.shape[1] * scale)), int(round(img.shape[0] * scale))),
                         interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img), full_hw


class _ImgDS(Dataset):
    def __init__(self, items, scale):
        self.items, self.scale = items, scale

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, full_hw = read_sfm_image(self.items[i]["path"], self.scale)
        return i, img, np.array(full_hw)


def _tiles(h, w, tile, overlap):
    step = tile - overlap
    ys = list(range(0, max(h - tile, 0) + 1, step)) or [0]
    xs = list(range(0, max(w - tile, 0) + 1, step)) or [0]
    if ys[-1] + tile < h:
        ys.append(h - tile)
    if xs[-1] + tile < w:
        xs.append(w - tile)
    return [(y, x) for y in ys for x in xs]


def tiled_prob(model, img, device, tile, overlap, batch, amp):
    h, w = img.shape[:2]
    tile_h, tile_w = min(tile, h), min(tile, w)
    acc = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    # cosine window so tile seams do not show
    wy = np.sin(np.linspace(0, np.pi, tile_h + 2)[1:-1]) ** 2 + 1e-3
    wx = np.sin(np.linspace(0, np.pi, tile_w + 2)[1:-1]) ** 2 + 1e-3
    win = np.outer(wy, wx).astype(np.float32)
    coords = [(y, x) for y, x in _tiles(h, w, tile, overlap)]
    t = torch.from_numpy(img).permute(2, 0, 1).float()
    for i in range(0, len(coords), batch):
        cb = coords[i:i + batch]
        x = torch.stack([t[:, y:y + tile_h, xx:xx + tile_w] for y, xx in cb])
        p = predict_prob(model, x, device, amp)
        for (y, xx), pp in zip(cb, p):
            acc[y:y + tile_h, xx:xx + tile_w] += pp * win
            cnt[y:y + tile_h, xx:xx + tile_w] += win
    return acc / np.maximum(cnt, 1e-6)


def infer_sequence(cfg, ckpt, manifest, out_dir):
    device = get_device(cfg.device)
    model, ck = load_model(ckpt, device)
    from ..utils import to_cfg
    cs = to_cfg({**dict(cfg.seg), "threshold": ck["cs"]["threshold"], "min_distance": ck["cs"]["min_distance"],
                 "min_area": ck["cs"].get("min_area", cfg.seg.min_area)})
    log.info("Inference post-processing: threshold %.2f, min_distance %d", cs.threshold, cs.min_distance)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = manifest["sfm_images"]
    todo = [it for it in items if not (out_dir / f"{it['name']}_inst.png").exists()]
    log.info("Segmenting %d/%d SfM images -> %s", len(todo), len(items), out_dir)
    dl = DataLoader(_ImgDS(todo, cs.scale), batch_size=None, num_workers=min(cfg.num_workers, 8))
    counts = {}
    with Timer("inference"):
        for i, img, full_hw in dl:
            it = todo[i]
            prob = tiled_prob(model, img.numpy(), device, cs.tile, cs.overlap, cs.infer_batch, cs.amp)
            inst = instances_from_prob(prob, cs.threshold, cs.instance_method, cs.min_area, cs.min_distance)
            cv2.imwrite(str(out_dir / f"{it['name']}_prob.png"), np.round(prob * 255).astype(np.uint8))
            cv2.imwrite(str(out_dir / f"{it['name']}_inst.png"), inst.astype(np.uint16))
            counts[it["name"]] = int(inst.max())
    meta_p = out_dir / "meta.json"
    old = {}
    if meta_p.exists():
        import json
        old = json.load(open(meta_p)).get("counts", {})
    old.update(counts)
    save_json({"scale": cs.scale, "ckpt": str(ckpt), "counts": old, "threshold": cs.threshold,
               "min_distance": cs.min_distance, "min_area": cs.min_area}, meta_p)
    return out_dir


def reinstance_sequence(cfg, ckpt, mask_dir):
    """Rebuild *_inst.png from the saved *_prob.png with the (re-)tuned post-processing."""
    import json
    from concurrent.futures import ThreadPoolExecutor
    _, ck = load_model(ckpt, torch.device("cpu"))
    t, md, ma = ck["cs"]["threshold"], ck["cs"]["min_distance"], ck["cs"].get("min_area", cfg.seg.min_area)
    mask_dir = Path(mask_dir)
    probs = sorted(mask_dir.glob("*_prob.png"))
    log.info("Re-instancing %d masks in %s (threshold %.2f, min_distance %d, min_area %d)", len(probs), mask_dir,
             t, md, ma)

    def one(p):
        prob = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        inst = instances_from_prob(prob, t, "watershed", ma, md)
        name = p.name[:-len("_prob.png")]
        cv2.imwrite(str(mask_dir / f"{name}_inst.png"), inst.astype(np.uint16))
        return name, int(inst.max())

    with ThreadPoolExecutor(max(cfg.num_workers, 1)) as ex:
        counts = dict(ex.map(one, probs))
    meta_p = mask_dir / "meta.json"
    meta = json.load(open(meta_p)) if meta_p.exists() else {}
    meta.update(counts=counts, threshold=t, min_distance=md, min_area=ma)
    save_json(meta, meta_p)
