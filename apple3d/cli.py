"""Command-line entry point.  python -m apple3d.cli <stage> [--config ...] [--set key=value ...]

Stages (run `all` to execute them in order):
  download    fetch Fuji-SfM from Zenodo into paths.data_root
  discover    locate dataset parts, write work/manifest.json
  prepare     build cached segmentation tiles + border weight maps
  train       train U-Net variants (seg.variants)
  evalseg     test-set IoU / Dice / instance F1 (CC vs watershed, thresholds)
  infer       segment the 582-image SfM sequence (main variant + ablation variants)
  retune      (optional) re-search watershed/min-area post-processing and rebuild instance masks
  sfm         COLMAP: features, matching, mapping, dense MVS; export poses
  world       register COLMAP models to the georeferenced dataset frame
  refine      photometric refinement of each side's registration (no ground truth used)
  diagnose    (optional) GT-apple mask hit rate + shift scan for the current poses
  twoview     own essential-matrix pipeline vs COLMAP relative poses
  count       multi-view voting + DBSCAN counting (main result)
  baselines   per-frame sum and 2D tracking
  failures    per-apple failure analysis
  ablate      k, ratio, eps, visibility, cluster split, cloud, seg model, pose noise
  figures     all report figures
  numbers     export results/numbers.tex for the LaTeX report
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .utils import Cfg, load_config, load_json, log, merged, setup_logging

STAGES = ["download", "discover", "prepare", "train", "evalseg", "infer", "sfm", "world", "refine", "twoview", "count",
          "baselines", "failures", "ablate", "figures", "numbers"]


def _manifest(cfg):
    p = Path(cfg.paths.work) / "manifest.json"
    if not p.exists():
        from .data.discover import discover
        return discover(cfg.paths.data_root, p)
    return load_json(p)


def stage(name, cfg, args):
    work = Path(cfg.paths.work)
    if name == "download":
        from .data.download import download_fuji_sfm
        download_fuji_sfm(cfg.paths.data_root)
    elif name == "discover":
        from .data.discover import discover
        discover(cfg.paths.data_root, work / "manifest.json")
    elif name == "prepare":
        from .seg.prepare import prepare_seg_data
        prepare_seg_data(_manifest(cfg), cfg, work / "seg_data")
    elif name == "train":
        from .seg.train import train_unet
        for v in (args.variants or list(cfg.seg.variants)):
            out = work / "seg_models" / v
            if (out / "best.pt").exists() and not args.force:
                log.info("variant %s already trained (use --force to retrain)", v)
                continue
            cs = merged(cfg.seg, **cfg.seg.variants[v])
            train_unet(cfg, cs, work / "seg_data", out, name=v)
    elif name == "evalseg":
        from .experiments import eval_segmentation
        eval_segmentation(cfg, args.variants)
    elif name == "retune":
        from .seg.infer import reinstance_sequence
        from .seg.train import retune_postprocess
        vs = args.variants or list(cfg.seg.variants)
        retune_postprocess(cfg, work, vs)
        for v in vs:
            ck = work / "seg_models" / v / "best.pt"
            if ck.exists() and (work / "masks" / v).exists():
                reinstance_sequence(cfg, ck, work / "masks" / v)
    elif name == "infer":
        from .seg.infer import infer_sequence
        man = _manifest(cfg)
        for v in (args.variants or list(cfg.seg.variants)):
            ck = work / "seg_models" / v / "best.pt"
            if ck.exists():
                infer_sequence(cfg, ck, man, work / "masks" / v)
    elif name == "sfm":
        from .geom.colmap_run import run_sfm
        run_sfm(cfg, _manifest(cfg), work / "colmap")
    elif name == "world":
        from .count.pipeline import build_world
        from .experiments import summarize_sfm
        build_world(cfg, _manifest(cfg))
        summarize_sfm(cfg)
    elif name == "refine":
        from .count.pipeline import refine_world
        refine_world(cfg, _manifest(cfg), force=args.force)
    elif name == "diagnose":
        from .diagnose import run_diagnostics
        run_diagnostics(cfg)
    elif name == "twoview":
        from .experiments import two_view_study
        two_view_study(cfg, _manifest(cfg))
    elif name == "count":
        from .experiments import count_main
        count_main(cfg, _manifest(cfg))
    elif name == "baselines":
        from .experiments import run_baselines
        run_baselines(cfg, _manifest(cfg))
    elif name == "failures":
        from .analysis import failure_analysis
        from .count.pipeline import Counter, load_world
        failure_analysis(cfg, Counter(cfg, load_world(cfg), work / "masks"))
    elif name == "ablate":
        from .experiments import ablations
        ablations(cfg, _manifest(cfg))
    elif name == "figures":
        from .viz import make_all
        make_all(cfg)
    elif name == "numbers":
        from .report_numbers import write_numbers
        write_numbers(cfg)
    else:
        raise SystemExit(f"unknown stage {name}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", nargs="+", help="stage name(s), or 'all', or 'from:<stage>'")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    setup_logging()
    cfg: Cfg = load_config(args.config, args.set)
    Path(cfg.paths.results).mkdir(parents=True, exist_ok=True)
    stages = []
    for s in args.stage:
        if s == "all":
            stages += STAGES
        elif s.startswith("from:"):
            stages += STAGES[STAGES.index(s[5:]):]
        else:
            stages.append(s)
    for s in stages:
        log.info("===== stage: %s =====", s)
        stage(s, cfg, args)


if __name__ == "__main__":
    main()
