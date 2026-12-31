# Changelog

## v0.30.0

- Add a standalone bilingual Apple Silicon desktop preview for macOS 14+. Scan a folder locally and open a private report without installing Python. The app uses an ad hoc signature and is not notarized.
- Add `--encoder exact` for cross-split byte duplicates in up to 100,000 files. Generate thumbnails only for matches. Near-copy and neural modes retain their existing limits.
- Verify all 100 seeded copies among 100,000 tiny synthetic PNGs on the command line and in the packaged engine.

## v0.29.0

- Export a filtered review as CSV, keeping JSON as the complete resumable export.
- Add machine-readable CLI summaries and optional exit checks for duplicates, review pairs and unreadable inputs. Reports remain available after a check fails.
- Train and compare two experimental scoring models on 5,996 crop windows. Keep the new models outside the scanner while evaluating transfer.

## v0.28.0

- Add optional `--encoder extended` and a matching macOS launcher entry. Reuse thumbnail scores to verify up to two extra sources only after the existing supplemental search fails.
- Filter second-pass matches in English or Chinese. Keep `native` unchanged for comparisons.
- Share mode definitions across cached and uncached scans. Publish a [three-panel replay and separate end-to-end comparison](research/PHASE28.md).

## v0.27.0

- Generate an English offline report with `--lang en`. Chinese remains the default. Exported decisions use the same format across both languages.
- Review 24 public sample pairs in either language on GitHub Pages or download either self-contained HTML file.
- Add a source distribution and an opt-in release validation and publishing workflow for PyPI. GitHub Releases remains the verified download source.

## v0.26.0

- Resume a review by importing its exported JSON into the same report. Invalid or mismatched files leave all decisions intact.
- Search paths on either side, undo decisions and use arrow keys, Y and N to review faster.
- Show scan progress and the installed version. Add `--open` and `--quiet`. Repeated scans automatically use fresh default output folders.
- Check explicit output collisions before loading the models. Handle interrupted writes and add offline browser tests for mobile and desktop widths.
- The macOS launcher now starts with four common choices and keeps all research modes available under More.

## v0.25.5 Beta

First public beta. The Python package version is `0.25.5b1`.

- Scan across train, validation and test folders locally. Review exact, mirrored and near-duplicate images in an offline HTML report.
- Use optional DINOv2 and CLIP encoders for photo similarity. The experimental native mode combines candidate retrieval, local alignment and ambiguity checks for extreme crops.
- Inspect the [offline demo](docs/demo.html), [research dashboards](docs/index.html) and [per-pair localization results](research/PHASE25.md).
- The beta retains single-scale supplemental retrieval. [Multiscale replay](research/PHASE27.md) gained five correct locations in aggregate but lost one on the scene panel.

The synthetic benchmarks do not guarantee detection in the wild. Private reports may contain filenames and thumbnails. Review suggestions before changing a dataset.
