# Local vision encoders · v0.2

**Question.** Can a frozen visual encoder recover transformed copies missed by the classical scanner without making the review queue impractical?

On our final CIFAR-10 partition, the classical scan plus DINOv2 surfaced 29 additional pairs. Of those, 28 were true copies and one was a different image in the same class. Requiring CLIP at its separately fitted threshold removed four true copies and retained that false alarm. The simpler DINOv2 extension was faster and at least as accurate here. On handwritten digits the classical scan already recovered every positive.

## Frozen encoders

The optional vision pipeline reads original first frames, corrects orientation, converts to RGB and scales the full image to 224 × 224 with bicubic resampling. This can distort nonsquare images. It applies model-specific normalization and L2-normalizes the output. Cosine scores are calculated across splits in blocks of 128 rows.

| Encoder | Representation | Checkpoint |
|---|---|---|
| DINOv2 ViT-S/14 | 384-dimensional CLS with position embeddings resampled to the 224 grid | [timm weights](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/tree/4610ca143709d58a633b6397a74412c2c3842454) |
| OpenAI CLIP ViT-B/32 | 512-dimensional projected visual vector with QuickGELU | [timm weights](https://huggingface.co/timm/vit_base_patch32_clip_224.openai/tree/a6f597a30f7b82c51704746581f9a4e41421e878) |

No training or text prompts are involved. The client verifies pinned SHA-256 values, loads safetensors locally and ignores CLIP text parameters. No photos or embeddings are uploaded. The HTML report embeds image thumbnails. Embeddings are discarded after each scan.

## Protocol

The Digits setup follows the [earlier study](PROTOCOL.md). The photographic pilot uses the [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) test file distributed by [uoft-cs](https://huggingface.co/datasets/uoft-cs/cifar10). Credit goes to Alex Krizhevsky, Vinod Nair and Geoffrey Hinton. These are 32 × 32 images.

Shuffle the CIFAR-10 test rows with NumPy seed 2026. Each of three successive 400-source blocks provides 300 gallery images and 100 unrelated queries. The first 120 gallery images also yield one edited query each. Every query is compared against every gallery image. Labels only count same-class false positives. Source row IDs determine ground truth. A natural duplicate across two source IDs would count as a false positive.

| Transformation | Development | First evaluation and final validation |
|---|---|---|
| Exact, horizontal flip | unchanged, mirrored | same methods |
| JPEG | quality 50 | quality 45 |
| Color saturation multiplier | 0.3 | 0.2 |
| Crop, then resize | (4, 2, 31, 29) | (2, 3, 28, 29) |
| Rotation | +15° | −16° |

Each edit has 20 positives. In each partition 120 of 66,000 pairs are positive. This is a constructed challenge. The source IDs of the partitions are disjoint, but pretraining overlap is unknown. These few edits cannot establish performance on high-resolution or real-world private data.

All threshold searches use development pairs only. Search [0.500, 1.000] in increments of 0.001 for maximum pairwise F1. Break ties toward the highest threshold, DINOv2 first in the two-dimensional search. The initial evaluation showed little difference between the shared threshold and DINOv2. We then added a two-dimensional search and single-encoder union baselines, retained the original development data, and evaluated on a fresh third block. The older Digits results remain exploratory.

## Results on the fresh CIFAR-10 block

| Method | DINOv2 / CLIP cutoffs | TP | FP | FN | F1 |
|---|---|---:|---:|---:|---:|
| Classical | — | 80 | 0 | 40 | 0.800 |
| DINOv2 alone | 0.746 / — | 92 | 1 | 28 | 0.864 |
| CLIP alone | — / 0.950 | 71 | 9 | 49 | 0.710 |
| Classical + DINOv2 | 0.746 / — | 108 | 1 | 12 | 0.943 |
| Classical + CLIP | — / 0.950 | 97 | 9 | 23 | 0.858 |
| Classical + both, shared | 0.746 / 0.746 | 108 | 1 | 12 | 0.943 |
| Classical + both, separate | 0.746 / 0.875 | 104 | 1 | 16 | 0.924 |
| Classical + both, strict | 0.980 / 0.980 | 80 | 0 | 40 | 0.800 |

“Classical +” preserves all classical candidates. With two models, an additional pair must pass both cutoffs. The CLI always keeps the classical checks. Model-only rows are ablations computed by the benchmark. The separately calibrated mode is named `joint` in the [complete scores](results/vision.csv), including all 45 method and partition combinations. The two models share a threshold in `both` and `hybrid`. The strict thresholds are fixed across datasets. Similarity is not a probability of leakage. On the Digits evaluation, the fixed 0.98 hybrid adds one false positive to the classical scanner's three.

## Apple M5 measurements

Local macOS 26.6.2, 16 GiB unified memory, Python 3.12.14, float32, MPS, sequential encoders and batches of 16. The final 520 images took 2.983 s for DINOv2 feature extraction and 2.206 s for CLIP. Model construction and transfer added 0.234 s and 0.831 s respectively. These times exclude downloads, checkpoint verification, initial imports, pair comparisons and report writing. A separate scan may have a different startup cost.

The full five-partition benchmark took 36.85 s in one run. macOS `/usr/bin/time -l` reported 2,080,999,512 bytes peak memory footprint (1.94 GiB). The [timing CSV](results/speed.csv) records samples of MPS driver allocation after each batch. These differ from process footprint and can miss transient peaks. The classical timing is shared by the two rows per split. No rental service was used.

## Reproduce from the repository root

Use Python 3.12 in a virtual environment. The first command installs the tested versions. The optional CIFAR-10 file is verified before reading. Omit `--cifar` for Digits alone.

```sh
python -m pip install -c research/vision-constraints.txt ".[vision,benchmark,research,test]"
mkdir -p data
curl -fL 'https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/test-00000-of-00001.parquet' -o data/cifar.parquet
python research/vision_benchmark.py --device mps --batch-size 16 --download --cifar data/cifar.parquet --out reports/vision
python research/experiment.py --vision-results reports/vision/vision.csv --out reports/combined
python -m pytest -q
```

Remove `--download` once weights exist. Use `--device cpu` without an Apple GPU. Choose unused report directories. Small score differences near a cutoff are possible across hardware and software versions.
