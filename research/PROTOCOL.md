# Two experiments on image leakage

## 1. Can the scanner retrieve known copies?

We permuted source indices once with NumPy seed 2026. The first 400 digits were for development, the next 400 for the subsequent evaluation and the next 96 for the example report. Source IDs are disjoint across these three partitions. The separate classifier study reuses the full dataset. It does not consume scanner output.

In each 400-source partition, 300 images form a gallery. There are 100 unrelated queries plus 120 modified copies of the first 120 gallery items. Every query is compared to every gallery item. The positive key is source identity, independent of visual similarity. The detector receives images, and filenames are used only to score known pairings. Each source is scaled from 8 × 8 to 96 × 96 pixels using bicubic interpolation. Enlargement adds no new visual information.

| Query type | Development | Evaluation | Positives per partition |
|---|---|---|---:|
| Exact copy | unchanged | unchanged | 20 |
| JPEG | quality 45 | quality 35 | 20 |
| Mirror | horizontal | horizontal | 20 |
| Contrast | ×0.72 | ×0.80 | 20 |
| Crop and resize | 6 px per edge | 5 px per edge | 20 |
| Rotation | +12° | −8° | 20 |

The initial mirror-aware method missed all 20 development rotations. We then added small rotations and center zoom, tightened correlation, relaxed the hash radius and ran the evaluation on fresh source IDs. Both partitions use the same families of edits, so this measures nearby parameter changes, not unseen transformation families.

| Evaluation method | True hits | False hits | Missed | F1 |
|---|---:|---:|---:|---:|
| Exact bytes | 20 | 0 | 100 | 0.286 |
| Hash distance ≤ 8 | 80 | 55 | 40 | 0.627 |
| Add correlation ≥ 0.90 | 80 | 52 | 40 | 0.635 |
| Also try reflection | 100 | 53 | 20 | 0.733 |
| Radius 12, correlation ≥ 0.975, reflection | 83 | 3 | 37 | 0.806 |
| Add rotations and zoom | 120 | 3 | 0 | 0.988 |

The last row checks original, horizontal mirror, ±10° and center 28/32 crops with resize. The asymmetric views are checked on either side. A candidate must pass both thresholds in a single view. We use the highest passing correlation per pair. Byte equality bypasses the correlation check. Precision is 120/123 and recall is 120/120 on 66,000 candidate pairs. Precision will depend on how many real duplicates exist in a deployment.

[Development](results/development.csv) · [Evaluation](results/detection.csv)

## 2. What happens to reported accuracy?

For seeds 11, 23, 37, 41 and 53, independently permute each class and draw 60 training, 40 test and 40 untouched holdout examples. At 0%, 10%, 20% and 40% overlap, replace 0, 4, 8 or 16 training examples per class with exact examples from the fixed test set. Holdout rows never enter training. Training set size and class counts remain fixed while the specific training examples change.

Fit a Euclidean 1-nearest-neighbor classifier and a 64-hidden-unit ReLU MLP with L-BFGS on intensities divided by 16. Compare the test minus holdout accuracy gap against the same seed at zero overlap. Report mean changes in percentage points and the sample standard deviation across five seeds.

| Overlap | 1-NN change ± SD | MLP change ± SD |
|---:|---:|---:|
| 0% | 0 | 0 |
| 10% | 0.75 ± 0.64 | 1.00 ± 0.92 |
| 20% | 0.95 ± 0.51 | 0.65 ± 1.18 |
| 40% | 0.90 ± 0.88 | 2.75 ± 0.71 |

At 40%, the MLP averaged 96.70% on the exposed test set and 93.90% on the untouched set. At baseline those figures were 94.45% and 94.40%. Thus the change in gap is 2.75 percentage points. The effect is not monotonic. These seeds reuse source examples across splits and do not constitute independent datasets. The study controls sample overlap only, with no separation by writer. The effect of replacing training items is included in the result. Scores may vary across numerical libraries.

[Per-run scores](results/impact.csv) · [Aggregate scores](results/summary.csv) · [Implementation](experiment.py)

## Data credit and reuse

Alpaydin, E. & Kaynak, C. (1998). [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We used the 1,797 samples bundled with [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Thumbnails in the demo and preview are resized, transformed and recompressed derivatives. No private coursework data is included.
