"""Semantic (IoU / Dice) and instance-level (matching F1, count error) metrics."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


class SemanticMeter:
    def __init__(self):
        self.tp = self.fp = self.fn = 0
        self.per_image = []

    def update(self, pred, gt):
        pred, gt = pred.astype(bool), gt.astype(bool)
        tp, fp, fn = np.sum(pred & gt), np.sum(pred & ~gt), np.sum(~pred & gt)
        self.tp += tp
        self.fp += fp
        self.fn += fn
        denom = tp + fp + fn
        self.per_image.append((tp / denom if denom else 1.0, 2 * tp / (2 * tp + fp + fn) if denom else 1.0))

    def result(self):
        iou = self.tp / max(self.tp + self.fp + self.fn, 1)
        dice = 2 * self.tp / max(2 * self.tp + self.fp + self.fn, 1)
        pi = np.array(self.per_image) if self.per_image else np.zeros((0, 2))
        return {"iou": float(iou), "dice": float(dice),
                "iou_mean_per_image": float(pi[:, 0].mean()) if len(pi) else 0.0,
                "dice_mean_per_image": float(pi[:, 1].mean()) if len(pi) else 0.0,
                "precision": float(self.tp / max(self.tp + self.fp, 1)),
                "recall": float(self.tp / max(self.tp + self.fn, 1))}


def instance_iou_matrix(pred, gt):
    """IoU between every predicted and GT instance via a joint histogram."""
    npd, ngt = int(pred.max()), int(gt.max())
    if npd == 0 or ngt == 0:
        return np.zeros((npd, ngt))
    joint = np.bincount(pred.ravel().astype(np.int64) * (ngt + 1) + gt.ravel(),
                        minlength=(npd + 1) * (ngt + 1)).reshape(npd + 1, ngt + 1)
    inter = joint[1:, 1:].astype(np.float64)
    ap = joint[1:, :].sum(1, keepdims=True)
    ag = joint[:, 1:].sum(0, keepdims=True)
    return inter / np.maximum(ap + ag - inter, 1)


class InstanceMeter:
    def __init__(self, iou_thr=0.5):
        self.thr = iou_thr
        self.tp = self.fp = self.fn = 0
        self.count_err = []
        self.matched_iou = []

    def update(self, pred, gt):
        m = instance_iou_matrix(pred, gt)
        npd, ngt = m.shape
        tp = 0
        if npd and ngt:
            r, c = linear_sum_assignment(-m)
            ok = m[r, c] >= self.thr
            tp = int(ok.sum())
            self.matched_iou.extend(m[r, c][ok].tolist())
        self.tp += tp
        self.fp += npd - tp
        self.fn += ngt - tp
        self.count_err.append(npd - ngt)

    def result(self):
        p = self.tp / max(self.tp + self.fp, 1)
        r = self.tp / max(self.tp + self.fn, 1)
        ce = np.array(self.count_err)
        return {"inst_precision": float(p), "inst_recall": float(r),
                "inst_f1": float(2 * p * r / max(p + r, 1e-9)),
                "count_mae_per_tile": float(np.abs(ce).mean()) if len(ce) else 0.0,
                "count_bias_per_tile": float(ce.mean()) if len(ce) else 0.0,
                "matched_iou_mean": float(np.mean(self.matched_iou)) if self.matched_iou else 0.0}
