"""Train / evaluate the U-Net on the Fuji-SfM mask set."""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ..utils import Timer, get_device, log, save_json, set_seed
from .augment import augment
from .metrics import InstanceMeter, SemanticMeter
from .postprocess import instances_from_prob
from .unet import UNet, count_params


class TileDataset(Dataset):
    def __init__(self, folder, cs, train=True, seed=0, repeats=1):
        self.files = sorted(Path(folder).glob("*.npz"))
        self.data = [dict(np.load(f)) for f in self.files]
        self.cs, self.train, self.seed, self.repeats = cs, train, seed, repeats
        self.wkey = {"border": "w_border", "class": "w_class", "none": None}[cs.weight_mode]

    def __len__(self):
        return len(self.data) * (self.repeats if self.train else 1)

    def __getitem__(self, i):
        d = self.data[i % len(self.data)]
        img, tgt = d["img"], d["target"]
        w = d[self.wkey].astype(np.float32) if self.wkey else np.ones_like(tgt, np.float32)
        if self.train:
            rng = np.random.default_rng((self.seed, i, int(time.time() * 1e6) % (2 ** 31)))
            cs = self.cs
            img, tgt, w = augment(img, tgt, w, rng, cs.crop, cs.elastic, cs.elastic_grid, cs.elastic_sigma,
                                  cs.color_jitter)
        return (torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float(),
                torch.from_numpy(np.ascontiguousarray(tgt)).long(),
                torch.from_numpy(np.ascontiguousarray(w)).float())


def weighted_ce(logits, target, weight):
    ce = F.cross_entropy(logits.float(), target, reduction="none")
    return (ce * weight).sum() / weight.sum().clamp_min(1e-6)


@torch.no_grad()
def predict_prob(model, img_t, device, amp=True):
    """img_t: (B,3,H,W) float in [0,255]. Returns apple probability (B,H,W) as numpy."""
    model.eval()
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
        logits = model(img_t.to(device, non_blocking=True))
    return torch.softmax(logits.float(), 1)[:, 1].cpu().numpy()


@torch.no_grad()
def evaluate_folder(model, folder, cs, device, methods=("watershed",), thresholds=None, return_preds=False):
    files = sorted(Path(folder).glob("*.npz"))
    thresholds = thresholds or [cs.threshold]
    res, preds = {}, []
    meters = {(m, t): (SemanticMeter(), InstanceMeter()) for m in methods for t in thresholds}
    for f in files:
        d = np.load(f)
        img = torch.from_numpy(d["img"]).permute(2, 0, 1)[None].float()
        prob = predict_prob(model, img, device, cs.amp)[0]
        gt_inst = d["inst"].astype(np.int32)
        for (m, t), (sm, im) in meters.items():
            sm.update(prob >= t, gt_inst > 0)
            im.update(instances_from_prob(prob, t, m, cs.min_area, cs.min_distance), gt_inst)
        if return_preds:
            preds.append((f.stem, d["img"], gt_inst, prob))
    for (m, t), (sm, im) in meters.items():
        res[f"{m}@{t:g}"] = {**sm.result(), **im.result()}
    return (res, preds) if return_preds else res


def train_unet(cfg, cs, data_dir, out_dir, name="full"):
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(data_dir)
    ds = TileDataset(data_dir / "train", cs, train=True, seed=cfg.seed, repeats=4)
    dl = DataLoader(ds, batch_size=cs.batch_size, shuffle=True, num_workers=cfg.num_workers,
                    pin_memory=device.type == "cuda", drop_last=len(ds) > cs.batch_size,
                    persistent_workers=cfg.num_workers > 0)
    model = UNet(base=cs.base_channels, dropout=cs.dropout).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    log.info("[%s] U-Net with %.1fM parameters on %s, %d training tiles", name, count_params(model) / 1e6,
             device, len(ds.data))
    opt = torch.optim.AdamW(model.parameters(), lr=cs.lr, weight_decay=cs.weight_decay)
    steps = cs.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cs.lr, total_steps=max(steps, 1), pct_start=0.05)
    hist, best, best_ep = [], -1.0, -1
    with Timer(f"train[{name}]"):
        for ep in range(1, cs.epochs + 1):
            model.train()
            losses = []
            for img, tgt, w in dl:
                img, tgt, w = img.to(device, non_blocking=True), tgt.to(device), w.to(device)
                if device.type == "cuda":
                    img = img.to(memory_format=torch.channels_last)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                    enabled=cs.amp and device.type == "cuda"):
                    logits = model(img)
                loss = weighted_ce(logits, tgt, w)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                losses.append(loss.item())
            row = {"epoch": ep, "loss": float(np.mean(losses))}
            if ep % cs.eval_every == 0 or ep == cs.epochs:
                r = evaluate_folder(model, data_dir / "val", cs, device)[f"{cs.instance_method}@{cs.threshold:g}"]
                row.update({"val_iou": r["iou"], "val_dice": r["dice"], "val_inst_f1": r["inst_f1"]})
                score = r["inst_f1"] + r["iou"]
                if score > best:
                    best, best_ep = score, ep
                    torch.save({"model": model.state_dict(), "cs": dict(cs), "epoch": ep}, out_dir / "best.pt")
                log.info("[%s] ep %d loss %.4f val IoU %.3f Dice %.3f instF1 %.3f", name, ep, row["loss"],
                         r["iou"], r["dice"], r["inst_f1"])
            hist.append(row)
    torch.save({"model": model.state_dict(), "cs": dict(cs), "epoch": cs.epochs}, out_dir / "last.pt")
    with open(out_dir / "history.csv", "w", newline="") as f:
        keys = sorted({k for h in hist for k in h}, key=lambda k: (k != "epoch", k))
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        wr.writerows(hist)
    save_json({"best_epoch": best_ep, "params": count_params(model)}, out_dir / "train_info.json")
    best_model, _ = load_model(out_dir / "best.pt", device)
    pp, table = tune_postprocess(best_model, data_dir / "val", cs, device)
    save_json({"best": pp, "grid": table}, out_dir / "postprocess.json")
    return out_dir / "best.pt"


@torch.no_grad()
def tune_postprocess(model, folder, cs, device, distances=(8, 12, 16, 20, 25, 30, 40),
                     thresholds=(0.4, 0.5, 0.6), min_areas=(30, 100, 200, 400)):
    """Pick probability threshold, watershed peak spacing and minimum blob area on the
    validation tiles (instance F1)."""
    files = sorted(Path(folder).glob("*.npz"))
    probs = []
    for f in files:
        d = np.load(f)
        img = torch.from_numpy(d["img"]).permute(2, 0, 1)[None].float()
        probs.append((predict_prob(model, img, device, cs.amp)[0], d["inst"].astype(np.int32)))
    best, table = None, []
    for t in thresholds:
        for md in distances:
            for ma in min_areas:
                im = InstanceMeter()
                for prob, gt in probs:
                    im.update(instances_from_prob(prob, t, "watershed", ma, md), gt)
                r = im.result()
                table.append({"threshold": t, "min_distance": md, "min_area": ma, **r})
                if best is None or r["inst_f1"] > best["inst_f1"]:
                    best = {"threshold": t, "min_distance": md, "min_area": ma, "inst_f1": r["inst_f1"]}
    log.info("Post-processing tuned on validation: %s", best)
    return best, table


def retune_postprocess(cfg, work, variants):
    """Re-run the post-processing search for already-trained models (no retraining)."""
    device = get_device(cfg.device)
    for v in variants:
        ck = Path(work) / "seg_models" / v / "best.pt"
        if not ck.exists():
            continue
        pp = ck.parent / "postprocess.json"
        if pp.exists():
            pp.rename(ck.parent / "postprocess_v1.json")
        model, c = load_model(ck, device)
        from ..utils import to_cfg
        cs = to_cfg({**dict(cfg.seg), **c["cs"]})
        best, table = tune_postprocess(model, Path(work) / "seg_data" / "val", cs, device)
        save_json({"best": best, "grid": table}, pp)


def load_model(ckpt, device):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cs = ck["cs"]
    pp = Path(ckpt).parent / "postprocess.json"
    if pp.exists():  # validation-tuned post-processing overrides the config defaults
        import json
        b = json.load(open(pp))["best"]
        ck["cs"] = {**cs, "threshold": b["threshold"], "min_distance": b["min_distance"],
                    "min_area": b.get("min_area", cs.get("min_area", 30))}
    model = UNet(base=cs["base_channels"], dropout=cs["dropout"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck
