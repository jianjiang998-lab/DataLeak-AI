# 第 4.5 阶段 · 极端裁剪与特征融合

[交互报告](../docs/adaptive.html) · [独立测试](results/phase45/scores.csv) · [分项统计](results/phase45/edits.csv) · [损失曲线数据](results/phase45/loss.csv) · [训练参数](results/phase45/training.json)

双击扫描图片.command，选择「实验 · 自适应轻量版」或「实验 · 自适应 LightGlue」。前者适合减少人工复核。用「实验 · 复合变换匹配」重跑 v0.4。命令行对应 adaptive、adaptive-glue、hybrid。自适应模式重评候选，只有完全相同文件始终保留。分数未经概率校准，框为推测位置。

## 方法与结果

使用 v0.4 的冻结检索结果，另将图库图像缩放至 32、24、19、15、12、9 像素见方，在每层滑动 5×5 RGB 窗口，匹配原方向和镜像查询。每个查询取四个图库近邻，在 48、192 像素两级核对灰度及高频细节。几何分支采用 RootSIFT。跳过已经通过几何核对的配对，其余只对 DINOv2 首选或有至少四个 SIFT 匹配点的方向调用 LightGlue。冻结特征提取器与 LightGlue 权重。

用第四阶段的 5,109 个来源划分 3,320 个训练来源与 1,789 个调参来源，共享无监督检索库，排除跨组监督配对。训练 12,590 对，其中正例 1,281。完整网络为 22→32→12→1，ReLU、Dropout 0.12、二元交叉熵、AdamW，学习率 0.003，批量 256，训练 40 轮，种子 4517。轻量版去掉五项 LightGlue 特征后单独训练。调参候选精确率至少 98.5% 时最大化 F1，轻量版阈值 0.665，完整版 0.49。该限制不保证测试精确率。模型保存在 src/dataleak/adaptive.json。

新测试从另一份 COCO 分片抽取 2,400 个来源，排除与开发图库及无对应查询解码 RGB 完全相同的图片。1,500 张图库图，1,200 张人工裁剪副本，900 张无对应查询。各组 200 对。仅保留面积 2%–5%、5%–10%、10%–20% 三组，以及保留 5%–10% 后调色压缩或镜像、保留 10%–20% 后旋转压缩三组。结果限于这些程序生成的变换，不能外推到自然上传流量。

| 方法 | 找回 | 误报 | 精确率 | 召回率 | F1 |
|---|---:|---:|---:|---:|---:|
| v0.4 | 493 | 11 | 97.82% | 41.08% | 57.86% |
| v0.4 加固定分块规则 | 945 | 34 | 96.53% | 78.75% | 86.74% |
| 轻量评分网络 | 1,055 | 24 | 97.78% | 87.92% | 92.58% |
| 含 LightGlue 的评分网络 | 1,070 | 47 | 95.79% | 89.17% | 92.36% |

召回候选从 877 增至 1,131。完整版漏掉 130 对，69 对未检索到，61 对未达评分阈值。完整版比轻量版多找回 15 对，多误报 23 对。2,000 次按查询配对重采样下，F1 差的 95% 区间为 −0.81 至 +0.35 个百分点。两者差异不确定。LightGlue 核对方向从 8,030 降至 4,389。固定规则下 v0.4 与全量 LightGlue 取并集找回 570 对、误报 153 对，按需调用并采用调参选出的 10 内点时找回 532 对、误报 29 对。这里同时改变调用策略与阈值。

Mac M5，16 GiB。MPS 运行编码器、分块检索和 LightGlue，CPU 训练小网络。重放全测试时复用全局编码、旧版配对与关键点，两种模式分别与记录中的 1,079 和 1,117 对完全一致。另用启动器各实扫 162 张，均无跳过。整组测试未做串行端到端计时。

## 复现

先按 [第四阶段说明](PHASE4.md) 安装依赖、准备照片及 data/p4 的 base 和 kp 缓存。轻量日常扫描只需 .[local] 和原有两份模型。完整版还需第四阶段的 LightGlue 包及校验通过的 SIFT 权重，按下面的路径放置。所有命令在项目根目录执行，使用新建目录。

```sh
export TORCH_HOME="$PWD/data/p4/torch"
mkdir -p .models/lightglue/checkpoints data/p45
cp "$TORCH_HOME/hub/checkpoints/sift_lightglue_v0-1_arxiv.pth" .models/lightglue/checkpoints/
python research/phase45/search.py data/p4/images data/p45/old --device mps
python research/phase45/align.py data/p45/old
python research/phase45/matrix.py data/p4 data/p45/old
python research/phase45/fit.py data/p45/old data/p4/images data/p45/fitted
curl -fL https://huggingface.co/datasets/detection-datasets/coco/resolve/cf0b22332314a937e9dc8a1957b21725430bb41d/data/train-00000-of-00040-67e35002d152155c.parquet -o data/p45/input.parquet
python research/phase45/holdout.py data/p45/input.parquet data/p4/images data/p45/images
python research/phase4/control.py data/p45/images data/p45/base --device mps
python research/phase4/keypoints.py data/p45/images data/p45/kp
python research/phase4/retrieve.py data/p45/kp --base data/p45/base --device mps
python research/phase4/match.py data/p45/kp sift
python research/phase4/match.py data/p45/kp lightglue --device mps
python research/phase45/search.py data/p45/images data/p45/new --device mps
python research/phase45/align.py data/p45/new
python research/phase45/matrix.py data/p45 data/p45/new
python research/phase45/evaluate.py data/p45 data/p45/new data/p45/fitted reports/p45
```

运行 python research/phase45/report.py 从随包提供的原始统计重新生成看板。复现实验不会覆盖打包模型。
