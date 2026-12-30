# 第五阶段 · 跨数据集泛化与极端裁剪

[交互对照](../docs/transfer.html) · [首轮结果](results/phase5/scores.csv) · [独立复验](results/phase5/confirmation/scores.csv) · [变换分项](results/phase5/confirmation/edits.csv) · [逐对结果](results/phase5/confirmation/pairs.csv) · [配对区间](results/phase5/confirmation/intervals.csv)

## 用新来源复验

在两套外部图库上，跨域评分加旋转搜索比 v0.4.5 LightGlue 多找到 16 对真副本，两者各误报 44 对。按查询配对重采样 2,000 次，F1 差值的 95% 区间为 +0.20 至 +3.14 个百分点。区间以这两套固定图库为条件，不涵盖换图库或重新训练的不确定性。

| 复验方法 | 找回 / 600 | 误报 | 精确率 | 召回率 | F1 |
|---|---:|---:|---:|---:|---:|
| v0.4.5 轻量版 | 430 | 26 | 94.30% | 71.67% | 81.44% |
| v0.4.5 LightGlue | 461 | 44 | 91.29% | 76.83% | 83.44% |
| 新评分网络 | 459 | 36 | 92.73% | 76.50% | 83.84% |
| 新评分网络和旋转搜索 | 477 | 44 | 91.55% | 79.50% | 85.10% |
| 新评分网络和宽松旋转搜索 | 484 | 86 | 84.91% | 80.67% | 82.74% |

与旧版 LightGlue 相比，花卉从 245 提升到 257 对，纹理从 216 提升到 220 对。纹理组的误报从 15 增到 18，F1 差值区间跨零。仅保留 2%–5% 面积时，找回数从 210/300 提高到 225/300。五类复合编辑合计从 365/500 提高到 381/500。其中旋转、透视和调色叠加从 37/100 提高到 47/100，仍漏掉过半。透视加水印从 83/100 降至 79/100。

## 数据与实验顺序

1. 冻结 v0.4.5 源码包，SHA-256 为 `976612fa51bcded0fb90f5f641b650c4510f44d975979c4ea9876ec315c7d190`。两个旧模式沿用原模型及阈值。为扩大训练，本轮把上阶段的 COCO 测试集纳入训练，旧成绩只作历史记录。新增 300 张复合与普通裁剪副本来自其中 500 个训练来源组成的图库与查询集。
2. 首轮另取 COCO 同域来源，并用 [Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) 和 [Describable Textures Dataset](https://www.robots.ox.ac.uk/~vgg/data/dtd/) 测跨域效果。外部两组的宽松旋转搜索找回 495 对，误报 83 对。检查误报后收紧旋转验证条件，固定网络和规则，在花卉和纹理上各换 500 个来源复验。两轮结果分开报告。首轮 CSV 的 v5 指宽松规则，复验的 wide 为同一规则，复验的 v5 为最终规则。
3. 每组单独建索引，500 个来源分给 360 张图库原图和 140 张无对应查询，再从图库中 300 个不同来源各生成一个副本。每组共 800 张图，158,400 个可能配对。按图片对统计，未进入候选的正例也算漏检。每组普通裁剪、调色、镜像模糊、旋转、透视加水印、旋转透视调色各 50 例，各半保留 2%–5% 或 5%–10% 面积。裁剪后放大，普通组 JPEG 质量为 95，其他组为 30–55。
4. [来源检查](results/phase5/audit.json)对方向校正后的 RGB 字节去重。开发池 7,509 个唯一来源与两轮共 2,500 个测试来源未发现完全相同的原图，测试组间也无重复。无法排除近重复和编码器预训练重叠。这里验证的是在真实照片上程序生成的副本，尚未测量自然上传、混合大图库或未知编辑流程。

## 训练与消融

训练从 12,590 对扩至 30,961 对，包含 2,678 个正例。按来源隔离监督训练与开发样本，沿用旧图库的共享检索索引。22 维特征输入两层隐藏层，宽度从 32、12 增至 64、24。使用 ReLU、0.12 dropout、AdamW、学习率 0.003，每批 512 对，训练 24 轮。第 5、9、13、17、21 轮开始时重排训练负例，把得分最高的 2% 的损失权重调至 3 倍，直到下次重排。随包模型每次选 565 对，累计选中 [813 对不同负例](results/phase5/hard_pairs.csv)。在开发候选上优先选择精确率至少 98.5% 且命中至少 10 对的最高 F1 阈值，无合格阈值时用最高 F1。随包模型用种子 5101，阈值 0.225。

[完整消融](results/phase5/confirmation/ablations.csv)覆盖 10 种配置，每种用 5101、5102、5103 三个种子重训。下表为不含额外旋转搜索的复验 F1 均值。各配置独立在开发集选阈值。

| 配置 | F1 | 配置 | F1 |
|---|---:|---|---:|
| 完整评分网络 | 83.83% | 恢复小网络 | 83.05% |
| 不挖掘 | 83.62% | 恢复小训练集 | 82.37% |
| 随机负例加权 | 83.61% | 去掉本轮新增裁剪训练样本 | 83.80% |
| 去掉 LightGlue 评分特征 | 82.52% | 去掉分块候选扩展及特征 | 54.37% |
| 去掉 SIFT 评分特征 | 79.98% | 去掉全局评分特征 | 82.61% |

难负样本挖掘相对等权训练平均少误报 9.33 对，同时少找回 4.67 对。种子 5101 的 F1 差值区间为 −1.18 至 +0.57 个百分点，未能确定它单独带来稳定提升。分块消融同时改变了检索和评分，其余特征消融仍共享检索结果。

额外旋转搜索以 ±15°、±25° 校正查询缩略图，再放大 1.12 倍，每个角度核对前两个候选。宽松规则要求对齐分数至少 0.94、细节分数至少 0.58。复验规则要求细节分数至少 0.70，且在 192 像素网格上匹配框两边都至少 24 像素。相对宽松规则，复验中少误报 42 对，少找回 7 对。

## Mac 使用与复现

在 Mac M5、16 GB 内存上用 MPS 提取特征并检索，CPU 训练评分网络。在同一环境重复训练得到完全一致的 30 份参数。启动器实扫复验花卉组 800 张图片，输出 283 对，与离线记录一致。日常扫描可选 `generalize` 或 `generalize-angle`，对照用 `adaptive` 或 `adaptive-glue`。新增模式都需要 LightGlue。

使用 Python 3.12，先按[第四阶段](PHASE4.md)和[第四点五阶段](PHASE45.md)准备依赖、LightGlue 权重、data/p4、data/p45 及对应特征缓存。保留 data/p45/input.parquet。以下命令从项目根目录执行，使用空的 data/p5。照片、外部模型和特征缓存不随源码分发。

```sh
export TORCH_HOME="$PWD/data/p4/torch"
mkdir -p data/p5
curl -fL https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz -o data/p5/102flowers.tgz
curl -fL https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz -o data/p5/dtd-r1.0.1.tar.gz
for g in augment coco flowers textures; do
  python -m research.phase5.prepare "$g" data/p5 data/p45
  bash research/phase5/extract.sh "data/p5/$g" mps
done
python -m research.phase5.train data/p4 data/p45 data/p5 data/p5/final
for g in coco flowers textures; do
  python -m research.phase5.angles "data/p5/$g"
done
for g in flowers textures; do
  python -m research.phase5.prepare "$g" data/p5 data/p45 --confirm
  bash research/phase5/extract.sh "data/p5/confirm/$g" mps
  python -m research.phase5.angles "data/p5/confirm/$g"
done
python -m research.phase5.check_sources data/p4 data/p45 data/p5 --confirm
python -m research.phase5.evaluate data/p5 data/p5/final src/dataleak/adaptive.json reports/phase5
python -m research.phase5.evaluate data/p5 data/p5/final src/dataleak/adaptive.json reports/phase5/confirmation --confirm
python -m research.phase5.report
```

复跑结果写入 reports/phase5。最后一条命令从随包的 research/results/phase5 统计重建无照片看板。如使用相同来源、文件名和种子，可执行 `python -m research.phase5.report --photos data/p5 --output ../private.html` 生成含缩略图的本地复核页。
