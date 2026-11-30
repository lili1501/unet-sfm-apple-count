"""Locate the parts of the Fuji-SfM dataset on disk and build a manifest.

The Data-in-Brief paper documents three top-level folders (1-Mask-set, 2-SfM-set,
3-3D_data), VIA-style polygon annotations (JSON + CSV), one TXT file per apple
(centre + 8 bounding-box corners) and a coloured point cloud TXT (x y z R G B).
Exact file names inside the folders are not documented, so everything here is
discovered by content rather than hard-coded paths.
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..utils import log, save_json

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def _find_dir(root: Path, pattern: str):
    rx = re.compile(pattern, re.I)
    hits = [p for p in root.rglob("*") if p.is_dir() and rx.search(p.name)]
    hits.sort(key=lambda p: len(p.parts))
    return hits[0] if hits else None


# ------------------------------------------------------------------ VIA parsing
def _shape_to_polygon(sa: dict):
    name = sa.get("name", "polygon")
    if name in ("polygon", "polyline"):
        xs, ys = sa.get("all_points_x", []), sa.get("all_points_y", [])
        return np.stack([xs, ys], 1).astype(np.float64) if len(xs) >= 3 else None
    if name == "rect":
        x, y, w, h = sa["x"], sa["y"], sa["width"], sa["height"]
        return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)
    if name in ("circle", "ellipse"):
        cx, cy = sa["cx"], sa["cy"]
        rx = sa.get("r", sa.get("rx"))
        ry = sa.get("r", sa.get("ry"))
        th = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        return np.stack([cx + rx * np.cos(th), cy + ry * np.sin(th)], 1)
    return None


def parse_via_json(path: Path) -> dict[str, list[np.ndarray]]:
    with open(path) as f:
        d = json.load(f)
    if "_via_img_metadata" in d:  # VIA project file
        d = d["_via_img_metadata"]
    out = {}
    for _, entry in d.items():
        if not isinstance(entry, dict) or "filename" not in entry:
            continue
        regions = entry.get("regions", [])
        if isinstance(regions, dict):
            regions = [regions[k] for k in sorted(regions, key=lambda s: int(s) if str(s).isdigit() else s)]
        polys = [p for p in (_shape_to_polygon(r.get("shape_attributes", {})) for r in regions) if p is not None]
        out[entry["filename"]] = polys
    return out


def parse_via_csv(path: Path) -> dict[str, list[np.ndarray]]:
    out = defaultdict(list)
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    for row in rows[1:]:
        if len(row) < 6:
            continue
        fname, shape = row[0], row[5]
        out.setdefault(fname, [])
        try:
            sa = json.loads(shape)
        except json.JSONDecodeError:
            continue
        p = _shape_to_polygon(sa) if sa else None
        if p is not None:
            out[fname].append(p)
    return dict(out)


def _split_of(path: Path):
    s = "/".join(path.parts).lower()
    if re.search(r"(^|[/_\-])(val|valid|validation)([/_\-]|$)", s):
        return "val"
    if re.search(r"(^|[/_\-])test([/_\-]|$)", s):
        return "test"
    if re.search(r"train", s):
        return "train"
    return "unknown"


def discover_mask_set(mask_dir: Path):
    images = {p.name: p for p in mask_dir.rglob("*") if p.suffix.lower() in IMG_EXT}
    stems = {p.stem: p for p in images.values()}
    ann = {}
    jsons = sorted(mask_dir.rglob("*.json"))
    csvs = sorted(mask_dir.rglob("*.csv"))
    for j in jsons:
        try:
            ann.update(parse_via_json(j))
        except Exception as e:  # noqa: BLE001
            log.warning("Could not parse %s as VIA JSON: %s", j, e)
    if not ann:
        for c in csvs:
            ann.update(parse_via_csv(c))
    tiles = []
    for fname, polys in ann.items():
        p = images.get(fname) or images.get(Path(fname).name) or stems.get(Path(fname).stem)
        if p is None:
            continue
        tiles.append({"image": str(p), "name": p.stem, "polygons": [q.tolist() for q in polys],
                      "official_split": _split_of(p.relative_to(mask_dir))})
    log.info("Mask set: %d images found, %d annotated (%d JSON, %d CSV files)",
             len(images), len(tiles), len(jsons), len(csvs))
    return sorted(tiles, key=lambda t: t["name"])


def raw_image_id(tile_name: str):
    """'_MG_3004_02' -> '_MG_3004' (tiles are named <raw image>_<tile index>)."""
    m = re.match(r"(.+?)[_\-](\d{1,2})$", tile_name)
    return m.group(1) if m else tile_name


# ------------------------------------------------------------------ 3D data
def _peek_numeric(path: Path, nlines=12):
    rows = []
    with open(path, errors="ignore") as f:
        for _ in range(nlines):
            line = f.readline()
            if not line:
                break
            toks = re.split(r"[,\s;]+", line.strip())
            try:
                rows.append([float(t) for t in toks if t])
            except ValueError:
                return None
    return rows


def discover_3d(d3: Path):
    txts = sorted(d3.rglob("*.txt"))
    cloud, apples = None, []
    sizes = {p: p.stat().st_size for p in txts}
    for p in sorted(txts, key=lambda q: -sizes[q]):
        rows = _peek_numeric(p, 4)
        if rows and all(len(r) >= 6 for r in rows) and sizes[p] > 10_000_000:
            cloud = p
            break
    for p in txts:
        if p == cloud or sizes[p] > 100_000:
            continue
        rows = _peek_numeric(p, 20)
        if rows and len(rows) >= 9 and all(len(r) >= 3 for r in rows[:9]):
            apples.append(p)
    # some releases might bundle all apples in one file: rows of 3 * 9 values or 27 columns
    log.info("3D data: cloud=%s, %d apple annotation files", cloud, len(apples))
    return cloud, apples


def load_gt_apples(apple_files):
    centers, boxes = [], []
    for p in apple_files:
        rows = _peek_numeric(Path(p), 20)
        centers.append(rows[0][:3])
        boxes.append([r[:3] for r in rows[1:9]])
    return np.asarray(centers, np.float64), np.asarray(boxes, np.float64)


# ------------------------------------------------------------------ main entry
def discover(data_root, out_path=None):
    root = Path(data_root)
    mask_dir = _find_dir(root, r"^1[-_ ]?mask")
    sfm_dir = _find_dir(root, r"^2[-_ ]?sfm")
    d3_dir = _find_dir(root, r"^3[-_ ]?3d")
    missing = [n for n, d in [("1-Mask-set", mask_dir), ("2-SfM-set", sfm_dir), ("3-3D_data", d3_dir)] if d is None]
    if missing:
        raise FileNotFoundError(f"Could not find {missing} under {root}. Run `python -m apple3d.cli download` "
                                "or unzip the Zenodo archive there.")
    tiles = discover_mask_set(mask_dir)
    sfm_images = sorted(p for p in sfm_dir.rglob("*") if p.suffix.lower() in IMG_EXT)
    sfm = []
    for p in sfm_images:
        rel = p.relative_to(sfm_dir)
        low = str(rel).lower()
        side = "east" if "east" in low else "west" if "west" in low else "unknown"
        sfm.append({"path": str(p), "rel": str(rel), "name": p.stem, "side": side})
    cloud, apples = discover_3d(d3_dir)
    man = {"root": str(root), "mask_dir": str(mask_dir), "sfm_dir": str(sfm_dir), "d3_dir": str(d3_dir),
           "tiles": tiles, "sfm_images": sfm, "cloud": str(cloud) if cloud else None,
           "apple_files": [str(a) for a in apples]}
    log.info("SfM set: %d images (%s)", len(sfm),
             {s: sum(1 for x in sfm if x["side"] == s) for s in ("east", "west", "unknown")})
    if len(apples) == 0:
        log.warning("No apple ground-truth files found; evaluation will be disabled.")
    if out_path:
        save_json(man, out_path)
    return man
