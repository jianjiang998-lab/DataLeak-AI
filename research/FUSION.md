# DataLeak AI v0.3 · Learning to verify image copies

[Interactive results in Chinese](../docs/fusion.html) · [Scores](results/phase3/scores.csv) · [By edit](results/phase3/edits.csv) · [Paired intervals](results/phase3/paired_intervals.csv) · [Errors](results/phase3/errors.csv) · [Weights](results/phase3/models.json) · [Timings](results/phase3/timings.csv)

## What changed

The question was whether a high similarity score means the same thing in a gallery full of similar pictures as it does in a diverse gallery. We implemented and trained a small verifier to combine absolute similarity with the difference from the next available match. The two image encoders from [phase 2](VISION.md) are frozen. The contribution here is the project-specific combination, fitting procedure and evaluation. No claim of first publication is intended.

Every mode keeps all classical detections. The new verifier adds further pairs for human review.

1. Compare each pair of splits separately. For each pair of images, compute DINOv2 cosine, projected CLIP cosine and maximum grayscale correlation. The last feature uses the original, horizontal flip, ±10° rotation and center zoom, transforming one side at a time. Each grayscale view is centered and normalized at 16 × 16 resolution.
2. Retrieve eight neighbors per image, in each direction, under each feature. Take their union. The gallery and query sets are both indexed. There is no global one-to-one assignment.
3. For channel similarity s(i,j), compute the gap to the best other match in that row and in that column. Retain the larger of the two gaps. At a tie the corresponding gap is zero. If a direction has no competitor, use the other direction. If both have none, use zero.
4. Exclude pairs already found by the classical checks from fitting. Train a logistic classifier on the three similarities and their gaps using standardized features, nonnegative coefficients, summed binary cross-entropy and an L2 penalty of half the squared coefficient norm. The intercept is unconstrained. SciPy L-BFGS-B fits the parameters. Standardization is folded into a plain JSON artifact for NumPy inference.
5. Maximize F1 on the entire development split, including missed candidates and the fixed classical results. Keep tied scores together and prefer the stricter cutoff at equal F1. The frozen fusion threshold is 0.300804. The sigmoid is a ranking score. It has not been calibrated as a posterior probability.

An initial single-scale fit gave negative weights on absolute similarities. On the exploratory multi-scale development check it accepted 728 negatives outside the classical results. We enforced nonnegative coefficients and recomputed neighborhoods on training gallery blocks of 40, 200 and 2,000 images, keeping each known copy with its source. The revised check accepted 141 negatives. These are repeated observations of the development sources. We changed both the constraints and training groups together, so this diagnostic cannot isolate either effect.

The final fit used 1,116 positive and 144,513 negative candidate observations across the three training scales. They reuse 800 source-copy pairs. All candidates were retrieved without filenames, class labels or source IDs. Source IDs were used for group construction during fitting and to generate supervision. The fitted weights for DINOv2, CLIP and structure are 4.549, 4.685 and 2.292. Their gap weights are 14.019, 0 and 9.306. The intercept is −10.839. A zero CLIP gap weight still allows CLIP to contribute via retrieval and absolute similarity.

## Data and independence

We repurposed the published test files to build a separate copy-detection experiment. These are not classification benchmark scores. Each of five partitions uses 2,800 distinct source rows. The first 2,000 form a gallery. A seeded sample of 800 of those gallery images receives one derivative per source, and 800 other source rows provide distractor queries. Each partition has 3,600 files, 3.2 million cross-split pairs and 800 positives. In total there are 14,000 source images plus 4,000 derivatives. Of 16 million pairs, 9.6 million belong to the three held-out partitions.

| Dataset | Partition | Role | Image size |
|---|---|---|---|
| [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) | train | Fit weights | 32 × 32 |
| CIFAR-10 | dev | Set thresholds and inspect design | 32 × 32 |
| CIFAR-10 | test | Unseen sources, same edit families | 32 × 32 |
| [STL-10](https://cs.stanford.edu/~acoates/stl10/) | external | Transfer without tuning | 96 × 96 |
| STL-10 | stress | Transfer with new edits or strengths | 96 × 96 |

Seed 2026 orders each source file. We skipped the first 1,200 shuffled CIFAR-10 rows used previously, rejected byte-identical decoded RGB content within each dataset and checked disjoint source IDs across its partitions. Seeds 4100 through 4104 generate filenames, derived samples and edits. A separate fit command freezes the models before the evaluation command runs. Subsequent review of the held-out data did not change the weights or thresholds.

The first four partitions each contain 100 copies per category. We used exact duplication, JPEG quality 28–75, horizontal reflection, saturation and brightness adjustment, random square crop at 68–92% side length, rotation by 8–24° in either direction, square occlusion at 25–50% side length, and crop with JPEG. The stress partition has eight groups of 100 using crop with reflection, rotation with JPEG, crop with grayscale, blur with JPEG, reflected occlusion, 42–65% side-length crop, rotation with color adjustment, and white framing with resizing.

## Held-out results

Each entry gives F1 as a percentage. All thresholds were fixed before scoring the three columns. The original photo presets use 0.746 for DINOv2 and 0.746 / 0.875 for dual agreement. The re-tuned baselines use 0.802 and 0.802 / 0.837, chosen on the new development data.

| Detector | CIFAR-10 test | STL-10 external | STL-10 stress |
|---|---:|---:|---:|
| Classical | 71.59 | 69.86 | 34.60 |
| v0.2 DINOv2 preset | 80.19 | 55.33 | 59.56 |
| v0.2 dual preset | 79.95 | 65.39 | 62.40 |
| Re-tuned DINOv2 | 84.26 | 80.53 | 73.98 |
| Re-tuned dual | 84.18 | 81.16 | 73.38 |
| Fusion without CLIP | **92.08** | 94.45 | 86.60 |
| Fusion without structure channel | 88.83 | 94.60 | **87.19** |
| Fusion without gaps | 86.28 | 82.83 | 71.16 |
| Full fusion | 91.52 | **95.18** | 86.55 |

Ablations retrain on the fitting partition and select fresh development thresholds. Removing a channel removes it from retrieval and scoring. The initial classical pass stays in every ablation. Removing the gaps keeps the same retrieval stage.

The full model improved F1 over re-tuned DINOv2 by 7.26, 14.65 and 12.57 percentage points. This involved different tradeoffs. On CIFAR-10 it recovered 102 extra copies at seven additional false positives. On STL-10 external it recovered 15 extra at 272 fewer false positives. Under stress it recovered 66 extra at 144 fewer false positives. Against the original v0.2 DINOv2 preset the full model missed eight more external copies and 18 more stress copies while substantially reducing false alarms.

The clearest consistent gain was from the gap features. Removing them reduced F1 in all three tests. Removing CLIP slightly improved CIFAR-10 F1. The effect of CLIP depends on the dataset. Intervals are paired 2.5th and 97.5th percentiles from 2,000 resamples of the 1,600 query indices, seed 930. They condition on the observed gallery, computed rankings and one fitted model. They do not cover changes in gallery composition, retraining or multiple comparisons.

## Remaining failure modes

- Only 21 of 100 severe crops were found. In the stress set, 799 of 800 positives reached the classifier or the classical pass, and 146 were rejected after retrieval. The next experiment should test local patch alignment for borderline matches on new source data.
- Every full-model false alarm in the three tests had the same class label on both sides. Different source IDs count as distinct even if the source archive contains natural near-duplicates. Scores reflect generated provenance, not hand-verified identity.
- The experiment has one copy per positive source. Bursts, many copies of one image, tiny folders, documents, non-square photos and large real galleries may behave differently. Nearby alternatives can suppress a correct gap. Pretraining overlap is unknown. The method still materializes three cross-split similarity matrices. Its time and memory scale quadratically for balanced splits.

## Local cost and replication

Apple M5, 16 GiB unified memory, MPS, float32, batches of 16. Data preparation, both encoders and classical scans took 255.95 seconds with a 2.28 GiB peak process footprint. Fitting and development selection took 3.53 seconds. Evaluation took 3.56 seconds. A separate 3,600-image external rescan through the Mac launcher took 72.37 seconds including startup and HTML output. All 818 candidates matched the evaluation records, with 770 true hits and 48 false alarms.

From a Python 3.12 environment in the repository root, run the following in a fresh directory layout. The weight download is optional if both files already exist in .models. The input files are checked against pinned hashes.

```sh
python -m pip install -c research/vision-constraints.txt ".[vision,benchmark,research,test]"
python -c 'from dataleak.embeddings import weights,MODELS; [weights(k,".models",True) for k in MODELS]'
mkdir -p data
curl -fL https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/test-00000-of-00001.parquet -o data/cifar.parquet
curl -fL https://huggingface.co/datasets/tanganke/stl10/resolve/49ae7f94508f7feae62baf836db284306eab0b0f/data/test-00000-of-00001.parquet -o data/stl10.parquet
python research/prepare_fusion.py --cifar data/cifar.parquet --stl data/stl10.parquet --device mps --out data/phase3
python research/train_fusion.py fit --features data/phase3 --out reports/fitted
python research/train_fusion.py evaluate --features data/phase3 --out reports/fitted
python research/report_fusion.py reports/fitted reports/fusion.html
python -m pytest -q
```

Use new output directories for data preparation and fitting. Evaluation reads the frozen models in the specified results directory and writes its CSV summaries there. The CLI uses the packaged model in src/dataleak/fusion.json. Reproduction does not replace that model. Different floating point libraries can slightly change rankings and threshold ties.

CIFAR-10 was created by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton. STL-10 was introduced by Adam Coates, Honglak Lee and Andrew Y. Ng. The parquet mirrors are [uoft-cs/cifar10](https://huggingface.co/datasets/uoft-cs/cifar10) and [tanganke/stl10](https://huggingface.co/datasets/tanganke/stl10). The repository contains aggregate scores and error records. Keep source data, downloaded weights, feature caches and thumbnail reports local.
