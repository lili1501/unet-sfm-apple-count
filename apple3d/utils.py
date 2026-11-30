"""Small shared helpers: config handling, seeding, JSON I/O, logging."""
from __future__ import annotations

import ast
import copy
import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import yaml

log = logging.getLogger("apple3d")


def setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")


class Cfg(dict):
    """dict with attribute access (recursive)."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return v

    def __setattr__(self, k, v):
        self[k] = v

    def __deepcopy__(self, memo):
        return to_cfg(copy.deepcopy(dict(self), memo))


def to_cfg(d):
    if isinstance(d, dict):
        return Cfg({k: to_cfg(v) for k, v in d.items()})
    if isinstance(d, list):
        return [to_cfg(v) for v in d]
    return d


def _parse_value(s: str):
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError):
        if s.lower() in ("true", "false"):
            return s.lower() == "true"
        return s


def load_config(path=None, overrides=None) -> Cfg:
    path = Path(path) if path else Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val)
    return to_cfg(cfg)


def merged(cfg_section: dict, **over) -> Cfg:
    c = copy.deepcopy(dict(cfg_section))
    c.update(over)
    return to_cfg(c)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(pref="auto"):
    import torch
    if pref == "cpu":
        return torch.device("cpu")
    if pref in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "cuda":
        raise RuntimeError("CUDA requested but not available")
    return torch.device("cpu")


class _NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, cls=_NpEncoder)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def update_summary(results_dir, key, value):
    """Merge one block of results into results/summary.json (used by the report)."""
    p = Path(results_dir) / "summary.json"
    s = load_json(p) if p.exists() else {}
    s[key] = value
    save_json(s, p)


class Timer:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.dt = time.time() - self.t0
        log.info("%s took %.1fs", self.name, self.dt)
