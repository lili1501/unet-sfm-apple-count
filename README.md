# Counting apples without double-counting: U-Net + multi-view geometry

ABE 6165 final project, Shesadree Priyadarshani.

When a camera moves along a tree row, each apple shows up in many frames. Adding up
per-frame detections therefore overcounts. This pipeline places every detection in 3D
so that each physical apple is counted once. The steps:

1. **Segmentation.** A U-Net, implemented from scratch in PyTorch, is trained with
   elastic deformation and the border-weighted loss of Ronneberger et al. (2015).
   Touching apples are split into instances with watershed.
2. **Camera poses.** COLMAP estimates intrinsics, per-image poses and a dense cloud.
   A from-scratch two-view pipeline (8-point + LO-RANSAC with Sampson error,
   E decomposition, DLT triangulation, cheirality check) is benchmarked against COLMAP.
3. **Registration.** Each COLMAP model is mapped into the georeferenced Fuji-SfM frame
   with a 7-DoF similarity (PCA initialisation + ICP). This is where the 1455
   ground-truth apples live.
4. **Multi-view voting.** Every 3D point is projected into every image with an
   in-house implementation of `x = K[R|t]X` plus lens distortion. A z-buffer handles
   occlusion. A point counts as apple when at least `k` views see it on an apple mask
   and the apple votes make up at least `min_ratio` of the views that see it.
5. **Counting.** DBSCAN groups the apple points (oversized clusters are split), and
   each cluster becomes one apple. Clusters are matched one-to-one to the ground truth
   (Hungarian assignment, 5 cm gate). The vote thresholds `(k, rho)` and the DBSCAN radius
   are chosen by **2-fold cross-validation along the row**: tune on one half, evaluate on
   the other, then swap. No evaluated apple influences its own parameters. Results with
   fixed defaults are reported as well.
6. **Baselines and ablations.** The baselines are a per-frame sum and 2D frame-to-frame
   tracking (homography warp plus IoU association). The ablations cover k, the vote
   ratio, the DBSCAN radius, the occlusion test, cluster splitting, the cloud source,
   the segmentation variant, and the sensitivity of counting to pose noise.

## Running it (GPU workstation)

```bash
conda env create -f environment.yml && conda activate apple3d
python -m pytest -q tests/test_units.py      # 11 geometry/preprocessing unit tests, ~2 min
bash run_all.sh                              # download (6.9 GB) ... figures, numbers.tex
```

`run_all.sh` runs every stage in order and caches each result under `work/`, so
re-running only redoes what is missing. To resume from a given stage, use
`bash run_all.sh from:count`. To run a single stage:
`python -m apple3d.cli ablate --set count.k=4`. All parameters are in
`configs/default.yaml`.

When the run finishes, upload **`results_bundle.tgz`** (a few MB: JSON, CSV, figures,
logs). The report and slides are built from it.

### Expected run time on one B200

| Stage | Notes | Time |
|---|---|---|
| download + unzip | 6.9 GB from Zenodo | network-bound |
| prepare | 288 tiles, border weight maps | ~2 min (CPU) |
| train | 3 U-Net variants × 200 epochs | ~10–20 min each |
| infer | 582 images × 3 variants, tiled | ~5 min each |
| sfm | SIFT on GPU, exhaustive matching (169k pairs), mapping, patch-match MVS | 1–3 h |
| world, count, baselines, ablate | voting runs on GPU | ~30 min |

### COLMAP notes

* The `colmap` CLI needs a **CUDA build** for GPU SIFT and dense MVS. The conda-forge
  package, or the `colmap/colmap` Docker image, both work: `--set sfm.colmap_bin="docker run ..."`
  is *not* supported, so install the binary or put a wrapper script on `PATH`.
  If the build lacks Blackwell (sm_100) kernels, set `--set sfm.use_gpu=false`.
  SIFT then runs on CPU, which is fine on a many-core machine.
* Without CUDA COLMAP, dense MVS is skipped automatically and voting falls back to the
  dataset's own (registered) cloud. Use `--set count.cloud=dataset` to choose it explicitly.
* Older and newer COLMAP releases renamed several options (`SiftExtraction.*` became
  `FeatureExtraction.*`). The runner checks `colmap <cmd> -h` and uses whichever
  name the installed version supports.
* If the mapper splits the row into several models (for example east and west sides),
  each model is registered to the dataset frame separately. They then share one frame.

### Sanity checks printed during the run

* `Registration: scale ... fitness ... rmse ...`. A good alignment has an RMSE of a few
  centimetres, and the cameras should sit **≈3 m from the row**, which is the
  acquisition distance reported in the dataset paper. This value is stored as
  `cam_dist_to_row_median_m` in `results/summary.json`.
* `Mask/camera aspect mismatch` aborts with a clear message if EXIF rotation ever
  makes the masks and the COLMAP cameras disagree.

## Synthetic end-to-end test (CPU, no dataset needed)

`tests/synthetic.py` renders a small orchard row. It has leaf discs, trunks, textured
ground and red apple spheres, some of them touching. Cameras follow the real
acquisition pattern (both sides, vertical sweeps, 3 m from the row) and use radial
distortion. The script writes the same folder layout as Fuji-SfM: VIA polygon tiles,
an image sequence, a UTM-offset cloud TXT, and one ground-truth TXT per apple. It also
saves ground-truth masks ("oracle") so the geometry can be checked on its own.

```bash
python tests/synthetic.py synth/Fuji-SfM_dataset           # ~1 min
python -m apple3d.cli from:discover --config tests/synthetic.yaml   # ~40 min on 2 CPU cores
```
Use `--set count.seg_model=oracle` (after the symlink noted in the config) to count with
ground-truth masks. This isolates the geometry from segmentation errors.

See `tests/SYNTHETIC_VALIDATION.md` for what the synthetic run verified, and the bugs it caught.

## Layout

```
apple3d/data/       dataset discovery (VIA JSON/CSV, 3D GT), download, rasterisation, border weights
apple3d/seg/        U-Net, elastic augmentation, training, tiled inference, watershed, metrics
apple3d/geom/       camera model + distortion, two-view geometry, COLMAP runner, similarity registration
apple3d/count/      clouds/frame, multi-view voting, DBSCAN clustering, evaluation, pipeline
apple3d/baselines.py  per-frame sum, 2D tracking
apple3d/analysis.py   per-apple failure analysis
apple3d/viz.py        report figures
report/               LaTeX report (numbers come from results/numbers.tex)
```

## Third-party code and data

All components are written for this project except the following, which are used as
libraries: COLMAP / pycolmap (SfM and MVS), OpenCV (SIFT, homography, and the 5-point
reference solver used **only** as a comparison baseline), Open3D (ICP), scikit-learn
(DBSCAN, k-means), scikit-image (watershed), and PyTorch. The data is the Fuji-SfM
dataset (Gené-Mola et al., 2020, CC-BY 4.0).
