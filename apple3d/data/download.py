"""Download and unpack the Fuji-SfM dataset from Zenodo (record 3712808, CC-BY 4.0)."""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

from ..utils import log

ZENODO_RECORD = "3712808"


def _md5(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _download(url, dest: Path, size=None):
    import requests
    from tqdm import tqdm
    done = dest.stat().st_size if dest.exists() else 0
    if size and done == size:
        return
    headers = {"Range": f"bytes={done}-"} if done else {}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        mode = "ab" if done and r.status_code == 206 else "wb"
        if mode == "wb":
            done = 0
        with open(dest, mode) as f, tqdm(total=size, initial=done, unit="B", unit_scale=True,
                                         desc=dest.name) as bar:
            for b in r.iter_content(1 << 20):
                f.write(b)
                bar.update(len(b))


def download_fuji_sfm(data_root, record=ZENODO_RECORD, keep_zip=True):
    import requests
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    if any(data_root.rglob("1-Mask-set")):
        log.info("Dataset already present under %s", data_root)
        return
    meta = requests.get(f"https://zenodo.org/api/records/{record}", timeout=60).json()
    for f in meta["files"]:
        key = f["key"]
        url = f["links"]["self"]
        dest = data_root / key
        log.info("Downloading %s (%.2f GB)", key, f["size"] / 1e9)
        _download(url, dest, f["size"])
        algo, _, checksum = f.get("checksum", "").partition(":")
        if algo == "md5":
            got = _md5(dest)
            if got != checksum:
                raise RuntimeError(f"MD5 mismatch for {key}: {got} != {checksum}. Delete it and retry.")
        if key.lower().endswith(".zip"):
            log.info("Unzipping %s", key)
            with zipfile.ZipFile(dest) as z:
                z.extractall(data_root)
            if not keep_zip:
                dest.unlink()
    log.info("Done. Contents: %s", [p.name for p in data_root.iterdir()])
