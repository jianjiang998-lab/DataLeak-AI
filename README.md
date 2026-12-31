# DataLeak AI

[中文](README.zh-CN.md) · [Downloads](https://github.com/jianjiang998-lab/DataLeak-AI/releases/tag/v0.30.0) · [Experiments](docs/history.md) · [MIT](LICENSE)

**Find images that cross the train, validation and test splits of a dataset.** DataLeak AI runs locally and produces a reviewable HTML report. It detects exact duplicates, suggests visually similar pairs and can locate a small crop inside a larger photo.

![Offline review of a rotated digit and its source](docs/preview.png)

**[Try the English demo](https://jianjiang998-lab.github.io/DataLeak-AI/demo.en.html)** or [use Chinese](https://jianjiang998-lab.github.io/DataLeak-AI/demo.html). Review 24 sample pairs without installing Python. For offline use, download the standalone demo HTML from Releases. The [research index](docs/index.html) includes the crop benchmarks.

## Apple Silicon desktop preview

[Download the Mac app](https://github.com/jianjiang998-lab/DataLeak-AI/releases/download/v0.30.0/DataLeak-AI-v0.30.0-macOS-arm64.zip) for macOS 14 or later. Choose or drop the parent folder of your splits. Classic and identical-file checks run offline without installing Python. The app is locally signed and **not notarized**. macOS may block launch. [Build it locally](desktop/macos/README.md) or use the CLI below.

## Scan a dataset

Use Python 3.12 for the tested setup. From the extracted source directory, run the following on macOS or Linux.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
dataleak /path/to/dataset --lang en --out reports/first
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell. Alternatively, install the wheel from the GitHub release with `python -m pip install dataleak_ai-0.30.0-py3-none-any.whl`.

Point the scanner at the parent of at least two split directories. Nested class folders are supported.

```text
dataset/
├── train/cats/a.jpg
├── val/cats/b.jpg
└── test/cats/c.jpg
```

Open `reports/first/report.html`. Review a pair, confirm or reject it and export the decisions before closing the tab. The proposed exclusions prefer keeping test images, then validation, then training. **The scanner never moves or deletes your originals.** Use a fresh output directory for each run. Keep reports private because the HTML embeds thumbnails and `findings.json` includes relative filenames.

## Review a scan

Choose `--lang en` for an English report or `--lang zh` for Chinese (default). Run `dataleak /path/to/dataset --lang en --progress --open` to see scan stages and open the finished report. Without `--out`, consecutive scans use `reports/audit`, `reports/audit-2` and so on. An explicit output path never overwrites an earlier report.

Search either filename or path. Use the arrow keys to move between pairs, **Y** to confirm a copy and **N** to reject it. Undo reverses the last change. Export `review.json` before closing, then import it into the same HTML file to resume. The report checks every pair before applying decisions. No decisions are stored in browser storage.

## Export results or check a build

The **CSV** button exports just the visible pairs, including their current statuses. Use the full JSON export to resume. Both exports contain filenames. The CSV prefixes potentially formula-like cells with an apostrophe for spreadsheet use.

```sh
dataleak ./dataset --json --fail-on exact --fail-on-skipped
```

On success, stdout contains one JSON object with counts, report paths and `failed_checks`. Progress goes to stderr. The default is exit 0 for a completed scan. With the flags above, exact copies or unreadable files cause exit 1 **after** both reports are written. Use `--fail-on any` to flag every suggested match, including unconfirmed similarities. Invalid input or scan errors use exit 2. Keep build logs private if paths are sensitive.

## Choose a mode

| Goal | Mode | Requirements |
|---|---|---|
| Exact copies, mirrors, small rotations and near duplicates | `classic` (default) | Base install, no model download |
| Byte-identical files across up to 100,000 images | `exact` | Base install, no model download |
| Photo similarity | `dinov2`, `clip`, `both` | Vision extras and selected checkpoints |
| Match screenshots and verify local geometry | `efficient` | Local extras and DINOv2 |
| Search for extremely small crops | `native` (experimental) | Local extras and DINOv2, higher runtime |
| Check two more sources after an unresolved crop search | `extended` (experimental) | Same as native, extra local verification |

Use the **Second-pass matches** filter to inspect any additional results. The first five supplemental candidates and the original verification thresholds are preserved. See the [comparison and limitations](research/PHASE28.md).

For the experimental crop scanner, run the following from the source directory.

```sh
python -m pip install ".[local]"
dataleak /path/to/dataset --encoder native --download --out reports/crops
```

The explicit `--download` flag allows missing model weights to be fetched into `.models/`. Later runs can omit it. Use `--device cpu`, `mps` or `cuda` to override automatic selection. On macOS the included [launcher](扫描图片.command) uses the project's `.venv` and already downloaded weights. See [all modes and cache settings](docs/history.md).

The [local scoring study](research/PHASE29.md) compares two experimental classifiers outside the shipping scanner.

## What the beta detects

In one end-to-end test, 240 queries were compared with 800 photos. Half had a source in the gallery. The crops retained **0.10%–0.20% of the original area** before further edits.

| Method | Correct source | Correct location | Wrong source | Right source, wrong location |
|---|---:|---:|---:|---:|
| v0.19.5 · shear | 22/120 | 19/120 | 3 | 3 |
| v0.25.5 Beta · native | 42/120 | 41/120 | 2 | 1 |

The crops were generated from existing scene images. At 0.10%–0.13% area the beta localized only 7 of 40. A clean report cannot rule out leakage. Review all suggested matches. [Method and limitations](research/PHASE25.md) · [Per-pair results](research/results/phase25/scenes/pairs.csv) · [Latest ablation](research/PHASE27.md)

The scanner reads the first frame of JPEG, PNG, WebP, BMP and TIFF images. It skips images above 40 megapixels. The default mode accepts up to 10,000 images and native accepts up to 12,000. The [100,000-file test](research/PHASE30.md) used tiny synthetic PNGs and applies only to `--encoder exact`. The output limit is 5,000 pairs.

## Development and credits

[Contributing and tests](CONTRIBUTING.md) · [Controlled leakage experiment](research/PROTOCOL.md) · [Research history](docs/history.md) · [Third-party credits](NOTICE.md)

Original project code is available under the [MIT license](LICENSE). The digit example uses modified [UCI data](research/PROTOCOL.md) under CC BY 4.0. External model checkpoints and photographic datasets are separate downloads.
