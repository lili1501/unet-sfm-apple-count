# Synthetic validation (CPU, before the real run)

`tests/synthetic.py` renders a 3-tree row: 105 apples (about 25% in touching pairs), leaf
discs, trunks, textured ground and far walls. It uses 90 images from both sides of the row
(15 positions × 3 pitches × 2 sides, 3 m from the row, SIMPLE_RADIAL camera with
k1 = −0.04), plus a Fuji-SfM-style mask set, a georeferenced cloud (UTM-sized offset) and
one ground-truth TXT per apple. Ground-truth cameras and oracle masks make it possible to
test each stage on its own.

Configuration: `tests/synthetic.yaml` (CPU, pycolmap, a tiny U-Net of 1.9M parameters
trained for 15 epochs).

## What was verified

| Stage | Check | Result |
|---|---|---|
| Unit tests (11) | projection = OpenCV, distortion inverse, similarity transport, 8-point exact, RANSAC with 40% outliers, E decomposition, DLT, border weights, Hungarian matching, 7-DoF registration, distortion fold-over | all pass |
| COLMAP (pycolmap) | 90/90 images registered; Umeyama fit to the true camera centres | 4 mm mean residual |
| Side split | match-graph cut ratio: 0.078 when the sides were wrongly merged (split happens); 0.22 when they were correctly joined (no split) | both branches exercised |
| Registration | registered camera centres vs truth; rotation error; scale error | 1.4 cm, 0.22°, 0.3% |
| Voting + DBSCAN (oracle masks) | count / precision / recall / F1 | 104 vs 105 GT; 0.92 / 0.91 / 0.92 |
| Baselines (oracle masks) | per-frame sum; 2D tracking | 4,898 and 2,501 for 105 apples |
| Fresh end-to-end run, U-Net masks (`from:discover`, one command) | 3D count with defaults; with 2-fold row-CV parameters | 225 (F1 0.64); **115 vs 105 (P 0.85, R 0.93, F1 0.89)** |
| Same run: baselines with U-Net masks | per-frame sum; 2D tracking | 4,861; 2,668 |
| Same run: U-Net ablation (tiny model, 15 epochs) | test IoU / instance F1, border loss vs none | 0.715 / 0.594 vs 0.642 / 0.486 |
| Two-view (own vs OpenCV 5-pt) | median rotation error on general pairs, wide vs narrow match spread | own 1.3° vs 2.2° (wide); 4.3° vs 3.6° (narrow) |

## Bugs the synthetic test caught (all fixed)

1. **PCA basis with det = −1:** registration hypotheses were reflections. The basis is now kept right-handed.
2. **Scaled-ICP collapse:** shrinking the source makes every point an inlier. The hypothesis search now runs at fixed scale, with a bounded final scale update.
3. **Wrongly merged sides:** COLMAP joined the two sides with a mirrored relative pose while each side stayed accurate to 1 cm. Fix: match-graph spectral cut, per-side re-triangulation, a camera free-space prior, and a cross-side consistency warning.
4. **Distortion fold-over:** with k1 < 0, points far outside the field of view wrapped back into the image. The projection now rejects them, which also affects voting on real data.
5. **pycolmap 4 API:** the camera model is an enum, and a metadata key collided with the camera model field.
6. **RANSAC overflow** when w⁸ underflows.
7. **Two-view on narrow match bands:** the linear 8-point estimate is poorly conditioned there. Added MSAC, nonlinear Sampson refinement, and refinement of the top-K distinct hypotheses before selection.
8. **Failure-analysis radius** was smaller than an apple radius.
9. **Synthetic-only issues** (fixed in the generator, not the pipeline): per-point colour noise flooding SIFT, and a mask set rendered at a different scale and context than the sequence.
