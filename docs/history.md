# Research archive and advanced modes

[DataLeak AI](../README.md) · [中文](../README.zh-CN.md) · [Research index](index.html)

## v0.25.5 · Localizing extreme crops

Run `dataleak "/path/to/dataset" --encoder native --download --out reports/native01` with the local extras. This mode retries multiple locations in shortlisted images and sends supplemental findings for manual review. [Interactive results](localization.html) · [Evaluation and limits](../research/PHASE21.md)

The latest native mode also checks competing translations. In a fresh scene panel it localized 41 of 120 synthetic crops, up from 19 with v0.19.5. Two wrong sources and one misplaced match remained. [Final verification](../research/PHASE25.md)

For unresolved queries, native searches the entire gallery for up to five additional candidates. On the pixel-checked COCO panel, correct localization increased from 67 to 115 of 240 and misplaced regions increased from five to seven. [Evaluation](../research/PHASE23.md)

[Spatial verification](../research/PHASE24.md) localized 150 of 360 synthetic COCO crops in a separate stress test, with two wrong sources.

The native mode now rejects ambiguous weak matches. Scene localization improved from 42 to 71 of 240 versus v0.19.5. Wrong sources increased from one to two. [Stress test](../research/PHASE22.md)

v0.19.5 decodes a gallery image once per alignment group. [Local benchmark](../research/PHASE195.md) · [Real-world regression](../research/PHASE17.md)

## v0.18.0 · Shear correction

With the local extras installed, run `dataleak "/path/to/dataset" --encoder shear --download --out reports/shear01`. Unresolved queries get up to 12 additional sources. This recovered 14 more of 288 synthetic copies at a 12.9% increase in candidate count. Review additional pairs manually. [Interactive results](scale.html) · [Protocol](../research/PHASE18.md) · [False match audit](../research/PHASE19.md)

## v0.16.0 · Multiple alignment starts

Use `--encoder footprint` to retry existing windows at several angles and scales. Additional matches go to manual review. [Compare results](scale.html) · [Reproduction](../research/PHASE16.md)

The [v0.15.5 stricter rule](../research/PHASE155.md) missed three more copies without cutting false positives on a fresh panel.

v0.15.0 adds an experimental low-contrast path. The four additional pairs included one false match. [Results](../research/PHASE15.md)

## v0.14.5 · Source resolution checks

Install the local extras and run `dataleak "/path/to/dataset" --encoder footprint --download --out reports/footprint01`. This mode compares local detail at the scale of the original region. Review supplemental matches manually. [Protocol and limitations](../research/PHASE145.md)

## v0.12.0 · Local consistency checks

Install the local extras below and run `dataleak "/path/to/dataset" --encoder consensus --download --out reports/consensus01`. The scanner checks gradients and color differences in aligned regions. Extra matches require manual review. [Interactive comparison](verification.html) · [Protocol and limitations](../research/PHASE12.md)

## v0.11.5 · Screenshot and local verification

Install the local extras below and use `--encoder precise` to locate photos on flat backgrounds and check additional aligned candidates. Review both groups before taking action. [Tests and limitations](../research/PHASE115.md)

## v0.11.0 · Joint ranking for severe crops

[Interactive comparison](joint.html) · [Measured results and reproduction](../research/PHASE11.md) · [Earlier offline ranking study](../research/PHASE10.md)

Install `python -m pip install ".[local]"` and run `dataleak "/path/to/dataset" --encoder joint --download --out reports/joint01`. Omit `--download` once DINOv2 is available. Optional `--cache-dir` must be outside your dataset. The default mode is unchanged.

Unresolved queries get an extra search using two local descriptors, a learned candidate ranking and smaller windows. This adds computation. Review both result groups and treat the ranking scores as relative evidence only.

## v0.9.5 · Window search efficiency

The `robust` and `micro` modes skip resolved queries and retain only the winning orientation per image. The offline report can filter matches by descriptor. [Paired timing and reproduction](../research/PHASE95.md)

## v0.9 · Compound crops and colour shifts

[Interactive comparison](robust.html) · [Reproduction](../research/PHASE9.md)

Install `.[local]` and run `dataleak /path/to/dataset --encoder robust --download --out reports/robust`. The optional local cache works with this mode. Unmatched queries receive a second pass with a colour-normalized descriptor.

On new compound edits, verified hits rose from 116 to 170 out of 480 with five false pairs in each version. On the previous mixed-crop set, v0.8, v0.8.5 and v0.9 recovered 160, 242 and 289 of 480 sources respectively. The smallest crops remain challenging.

## v0.8.5 · Extreme crop retrieval

[Interactive results](micro.html) · [Training, ablations and reproduction](../research/PHASE85.md)

Install `.[local]` and run `dataleak /path/to/dataset --encoder micro --download --out reports/micro`. The new local descriptor and geometric checks filter ambiguous matches. The original `priority` mode remains available for comparison.

With a 10,000-image gallery and 624 synthetic queries, verified matches rose from 160 to 242 out of 480 known sources. False pairs fell from 11 to 5. At 0.25%–0.75% retained area, matches rose from 11 to 63 out of 160. Candidate volume grew by about 50%. Most compound edits were still missed.

## v0.8 · Incremental rescans

[Offline results hub](index.html) · [Cache protocol](../research/PHASE8.md)

For optional local retrieval, install the extras and use an explicit cache directory outside the dataset. Reuse that directory across runs. Keep each output folder separate.

```sh
python -m pip install ".[local]"
dataleak /path/to/dataset --encoder priority --cache-dir .cache-local --download --out reports/first-local
dataleak /path/to/dataset --encoder priority --cache-dir .cache-local --out reports/recheck
```

Omit `--cache-dir` to run without persistent caching. Treat the local feature database and HTML reports as sensitive. Choose `efficient` for ranked retrieval and screenshot localization, `tiny` for very small crops or `priority` to flag ambiguous crop matches. All three use DINOv2 weights. Experimental `retrieve` uses additional [external models](../research/PHASE6.md).

<details>
<summary>Previous experiments and retained controls</summary>

## v0.7.5 · Open-set review

[Interactive results](priority.html) · [Reproduction](../research/PHASE75.md)

Use `--encoder priority` to flag ambiguous crop matches. In a 960-query evaluation with 768 missing sources, the regular review list contained 103 correct pairs and 12 errors. The extra review list held another 6 correct pairs and 21 errors. All 142 pairs remain available for review and export.

## v0.7 · Tiny crops

[Interactive results](tiny.html) · [Reproduction](../research/PHASE7.md)

Use `--encoder tiny` to supplement the ranked candidates with small rotated windows and local alignment. On 600 new synthetic crops from the fixed gallery, verified matches rose from 316 to 379, with 11 false positives instead of 6. The smallest area band improved from 42/200 to 82/200. Review the aligned source preview before excluding an image.

## v0.6.5 · Candidate ranking and screenshot localization

[Interactive results](efficiency.html) · [Reproduction](../research/PHASE65.md)

Use `--encoder efficient` with the local dependencies and DINOv2 weights. A four-branch ranker reduced geometric checks by 32.5% on new queries against a fixed 10,000-image gallery. Both candidate policies recovered 290 of 600 crops after verification. Tiny crops remain difficult. A separate desktop screenshot panel recovered 24 of 24 known copies with zero false positives on this sample. Keep `retrieve` for the previous pipeline.

## v0.6 · Local candidate retrieval

[Interactive results](retrieval.html) · [Setup, experiments and limitations](../research/PHASE6.md)

Use `--encoder retrieve` after installing the additional SuperPoint and DISK weights. Keep `rectify` for the v0.5.5 control. Across 10,000 gallery images, the expanded candidate pool covered 1,073 of 1,294 known copies, up from 859 for the comparison branches. This stage increased the number of pairs to verify from 12,529 to 20,659. In a separate full scan of 768 images, both versions found all 48 re-shared copies and false positives fell from eight to one.

## v0.5.5 · Geometric verification

[Dashboard](geometry.html) · [Methods, sources and reproduction](../research/PHASE55.md)

Use `--encoder rectify` with the existing [LightGlue setup](../research/PHASE45.md). It retains `generalize-angle` matches and adds affine and projective checks using both traditional and learned correspondences. On a fresh mixed gallery, detections rose from 491 to 587 of 800 generated copies, with 38 vs 39 false positives. In a separate test of 94 real copies, one more screenshot was found at the cost of two additional false positives. Review the extra pairs before excluding any files.

## v0.5 · Cross-dataset evaluation

[Results](transfer.html) · [Methods and reproduction](../research/PHASE5.md)

Use `--encoder generalize` for the larger scorer trained with hard negatives or `--encoder generalize-angle` to also search rotated crops. Both require the [LightGlue setup](../research/PHASE45.md). On fresh Flowers and DTD galleries with 600 generated copies retaining 2–10% of the original area, rotation search plus the new scorer recovered 477 copies with 44 false positives. The frozen v0.4.5 LightGlue control recovered 461 with 44 false positives. Performance varies by dataset and edit.

## v0.4.5 · Adaptive scoring

[Benchmark](adaptive.html) · [Training and reproduction](../research/PHASE45.md)

Install `.[local]` and run `dataleak /path/to/dataset --encoder adaptive --download --out reports/adaptive01`. Omit `--download` with cached weights. The optional `adaptive-glue` mode requires the separate LightGlue setup. Use `hybrid` for the v0.4 control. On 1,200 generated crops the compact network found 1,055 with 24 false alarms. The LightGlue version found 1,070 with 47 false alarms.

## v0.4 · Photo generalization

[Explore the comparisons](generalization.html) · [Protocol and reproduction](../research/PHASE4.md) · [Results](../research/results/phase4/scores.csv)

Install with `python -m pip install ".[local]"` and run `dataleak /path/to/dataset --encoder hybrid --download --out reports/hybrid01`. Omit `--download` with cached weights. Hybrid keeps the v0.3.5 local scanner and adds a RootSIFT visual vocabulary, DINOv2-assisted retrieval and geometric verification. Switch to `--encoder local` for the v0.3.5 control. LightGlue is a separate research comparison.

On 7,138 files from COCO and Copydays, hybrid recovered 1,613 of 2,029 copies with 39 false alarms. The control recovered 539 with 30 false alarms. Recall reached 93.4% for the four simulated compound edits and 77.7% for Copydays Strong. Crops retaining only 5–10% of the original area remain difficult at 36% recall. These are controlled benchmarks. Review candidates before excluding images.

## v0.3.5 · Experimental crop matching

[Explore results](local.html) · [Method and reproduction](../research/LOCAL.md) · [Error analysis](../research/results/phase35/misses.csv)

Install with `python -m pip install ".[local]"`. Run `dataleak /path/to/dataset --encoder local --download --out reports/crops01` and omit `--download` with cached weights. Select 局部新增 in the offline report to inspect predicted crop boxes. Use `--encoder fusion` for the frozen v0.3 control.

On 250 new severe square crops the scanner recovered 238 copies, up from 55. Across 1,000 generated crops it recovered 936 with 33 false alarms, compared with 307 and 30 for fusion. Local alignment accounted for most of the gain. The DINOv2 spatial check tied the relaxed pixel-only check on this test. The benchmark uses small STL-10 images and synthetic edits. Review results before excluding any data.

## v0.3 · Experimental fusion

[Explore the held-out results](fusion.html) · [Protocol and reproduction](../research/FUSION.md) · [All scores](../research/results/phase3/scores.csv)

Run `dataleak /path/to/dataset --encoder fusion --download --out reports/fusion01` after installing `.[vision]`. Drop `--download` with cached weights. A trained logistic verifier ranks candidates using DINOv2, CLIP, grayscale structure and gaps to competing matches. It keeps classical detections. This mode uses its packaged weights and threshold independently of the v0.2 cosine cutoffs.

On the 3,600-file STL-10 external challenge it found 770 of 800 copies with 48 false alarms. The re-tuned DINOv2 baseline found 755 with 320 false alarms. Severe crops remain difficult. Only 21 of 100 were found on a separate stress split. These are controlled image transformations. Always review candidates before acting.

</details>

## Optional vision modes

The Mac launcher offers photo presets and a classical mode. From the project root, these commands reproduce the separately calibrated photo mode and the faster DINOv2 preset.

```sh
python -m pip install ".[vision]"
dataleak /path/to/dataset --encoder both --dino-min 0.746 --clip-min 0.875 --download --out reports/dual
dataleak /path/to/dataset --encoder dinov2 --dino-min 0.746 --out reports/dino
```

The first command with `--download` can fetch missing weights from Hugging Face. The two files total about 693 MB and live in `.models/` by default. Later scans work offline. The command line defaults to classical checks. The basic vision presets above retain classical candidates. Research modes re-evaluate approximate matches and keep exact files. Unspecified cutoffs default to 0.98. The report shows per-model cosine scores and allows filtering for candidates added by the encoders.

In one 520-image CIFAR-10 challenge, adding DINOv2 recovered 28 extra true pairs with one additional false alarm. Combining both models at separate cutoffs recovered 24 extra true pairs with one false alarm. These are exploratory thresholds. Review new matches and calibrate for your own data. [Methods, limitations, per-model scores and performance](../research/VISION.md)

## Evidence and limits

- Equal SHA-256 digests flag byte-identical files. Other classical matches require a 63-bit perceptual hash distance of at most 12 and centered grayscale correlation of at least 0.975 in one view. Use `--radius`, `--min-corr`, `--no-mirror` and `--no-geometry` to adjust the search.
- The review proposes excluding the lower-priority side of each exact or confirmed pair. Priority is test, then val, then train. The scanner never deletes, moves or relabels images. Review the manifest and class balance before applying changes yourself.
- Formats include JPEG, PNG, WebP, TIFF and BMP. The first frame is used. Unsupported extensions and symbolic links are ignored. Corrupt or oversized images are listed as skips when the scan can proceed.
- The search compares all cross-split pairs in blocks. The default limit is 10,000 images. Retrieval modes including `native` accept up to 12,000. The match limit is 5,000. Images above 40 megapixels are skipped. This prototype does not identify people, verify source groups, infer labels or establish that a dataset is leakage-free.

## Controlled results

On a held-out digit-copy challenge, 120 of 123 proposed pairs were true copies. Three pairs would have been incorrectly merged without review. In a separate five-seed experiment, 40% test overlap widened the MLP test–holdout gap by 2.75 percentage points relative to zero overlap. These small synthetic interventions do not establish performance on natural photographs.

```sh
python -m pip install -c research/constraints.txt ".[research,test]"
python -m pytest -q
python research/experiment.py --out reports/replication
```

The replication writes four CSVs and a fresh demo in a new directory. For design choices, uncertainty, limitations and dataset attribution, see the [protocol](../research/PROTOCOL.md).
