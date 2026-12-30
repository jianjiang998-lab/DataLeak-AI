# Changelog

## v0.25.5 Beta

First public beta. The Python package version is `0.25.5b1`.

- Scan across train, validation and test folders locally. Review exact, mirrored and near-duplicate images in an offline HTML report.
- Use optional DINOv2 and CLIP encoders for photo similarity. The experimental native mode combines candidate retrieval, local alignment and ambiguity checks for extreme crops.
- Inspect the [offline demo](docs/demo.html), [research dashboards](docs/index.html) and [per-pair localization results](research/PHASE25.md).
- The beta retains single-scale supplemental retrieval. [Multiscale replay](research/PHASE27.md) gained five correct locations in aggregate but lost one on the scene panel.

The synthetic benchmarks do not guarantee detection in the wild. Private reports may contain filenames and thumbnails. Review suggestions before changing a dataset.
