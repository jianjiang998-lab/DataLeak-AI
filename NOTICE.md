# Attribution and external materials

The [MIT license](LICENSE) covers the original DataLeak AI code, documentation and project-authored components. It does not relicense third-party content.

## Offline demonstration

The handwritten digits in [the demo](docs/demo.html) and [preview](docs/preview.png) come from E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project uses the [scikit-learn subset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Demo images have been enlarged, transformed and recompressed. See the [experiment protocol](research/PROTOCOL.md).

## Models and benchmarks

The small JSON and NumPy parameter files under `src/dataleak` implement the project's scoring, projection and ranking stages. The [descriptor](research/PHASE6.md), [micro-window](research/PHASE85.md), [colour](research/PHASE9.md) and [joint ranking](research/PHASE11.md) notes describe their development.

Third-party checkpoints are separate downloads. The [encoder configuration](src/dataleak/embeddings.py) pins the model revisions and expected checksums for [DINOv2 ViT-S/14](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m) and [CLIP ViT-B/32](https://huggingface.co/timm/vit_base_patch32_clip_224.openai). See the [LightGlue setup](research/PHASE45.md) and [SuperPoint and DISK setup](research/PHASE6.md) for additional research modes. Dependencies and external weights retain their respective terms.

The repository contains experiment scripts and measurements. Photo datasets and private scan reports are excluded. Follow the original providers' terms when obtaining data. Source references include [CIFAR-10 and STL-10](research/FUSION.md), [COCO and Copydays](research/PHASE4.md), [Flowers 102 and DTD](research/PHASE5.md), [Oxford-IIIT Pet](research/PHASE16.md) and [scene datasets](research/PHASE17.md).
