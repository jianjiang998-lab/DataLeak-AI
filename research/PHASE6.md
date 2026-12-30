# 第 6 阶段 · 万张图库候选检索与真实误报

[交互看板](../docs/retrieval.html) · [候选召回](results/phase6/retrieval.csv) · [逐条正例](results/phase6/queries.csv) · [几何验证](results/phase6/geometry.csv) · [完整扫描](results/phase6/scores.csv) · [逐对结果](results/phase6/pairs.csv) · [训练曲线](results/phase6/fit.json)

## 本地使用

在已配置的 Mac 上双击「扫描图片.command」，选择「实验 · 密集局部检索」。命令行使用 `dataleak /path/to/dataset --encoder retrieve --out reports/retrieve01`，旧模式为 `rectify`。新模式支持总计最多 12,000 张输入，按分组依次检索。扫描期间在临时目录缓存密集特征，11,694 张图约需 2.14 GiB 临时磁盘。建议复核近似场景、截图和低纹理图。默认模式未改变。

封存 v0.5.5 的 154 个文件，原包 SHA-256 为 `52f75e8ff59cf4158faf4c6bfe09bf69d5e1356873c42e0a9fc9c58c86241187`。训练的描述网络参数随包提供。外部权重需按[第 5.5 阶段](PHASE55.md)配置 DINOv2、CLIP 和 LightGlue，并另外下载下列两份文件。运行时检查 SHA-256。请遵守 [LightGlue / SuperPoint](https://github.com/cvg/LightGlue)、[DISK](https://github.com/cvlab-epfl/disk) 和各数据集的使用条款。

```sh
mkdir -p .models/points/checkpoints
curl -fL https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_v1.pth -o .models/points/checkpoints/superpoint_v1.pth
curl -fL https://huggingface.co/kornia/disk/resolve/14c67d3efe7859535775a66453e0de6e197cae81/depth-save.safetensors -o .models/points/depth-save.safetensors
```

## 万张候选实验

固定 10,000 张图库图和 1,694 张查询。1,294 张查询有已知来源，另有 400 张无对应查询。历史组复用上一阶段的混合图库和真实场景组。新增 8,200 张图库图、400 张复合及普通裁剪副本和 40 张无对应查询取自 Flowers 102 与 DTD，沿用第 5.5 阶段的四组编辑与面积区间。全部 11,694 张图片解码 RGB 各不相同，与本轮训练用的 COCO 原图无完全相同像素。检查不能排除连拍、缩放版本或底座预训练重叠。

| 候选方法 | 历史裁剪 / 800 | 新裁剪 / 400 | 历史真实 / 94 | 总召回 | 需核对配对 |
|---|---:|---:|---:|---:|---:|
| v0.5.5 的 RootSIFT、DINOv2 近邻与 RGB 分块候选 | 507 | 258 | 94 | 66.38% | 12,529 |
| 单用融合前 8 名 | 627 | 320 | 94 | 80.45% | 13,552 |
| 对照与融合候选取并集 | 646 | 333 | 94 | 82.92% | 20,659 |

增加的 214 张是进入候选池的原图。相应代价是几何核对量增加 64.9%。在相同的局部配准流程下，对照候选检出 698 对、误报 70 对。扩展后检出 850 对、误报 91 对，加入细节与竞争候选筛选后仍检出 850 对、误报 74 对。万张实验只比较这些检索和几何环节，未运行全部 CLIP、旧评分和旋转补查。下方完整扫描采用较小图库。

六路检索分别保留前 32 名。融合列表依次纳入 RGB 分块、局部 DINOv2 和全图 DINOv2 的首位，去重后以各路权重除以从零开始的名次加 2，再求和补足 8 名。权重见 [retrieval.py](../src/dataleak/retrieval.py)。融合首位固定等于 RGB 首位。

- 从冻结的 [DINOv2](https://github.com/facebookresearch/dinov2) 提取 16 × 16 个 384 维空间 token。直接检索时，图库汇聚为 8 × 8，查询汇聚为 4 × 4。每个查询描述子取图库中最高余弦相似度，再对有效描述子求均值。
- 自研局部描述网络用 384 → 160 → 64 的非线性投影训练。360 张 COCO 原图按来源分为 300 张训练、60 张开发，各生成四个已知变换，以逆变换定位对应 token。训练 19,182 个点对、开发 3,837 个点对。使用双向对比损失，每批 300 个不同训练来源。20 轮中第 5 轮开发集 60 选 1 正确率最高，达到 86.18%。推理用 256 个图库描述子和 16 个查询描述子。该网络只学习局部投影，未微调底座。
- SuperPoint 和 DISK 使用 160 × 160 缩略图，每张最多 48 个点，查询取前 16 个，空位不计入均值。此配置测量检索能力，不直接衡量作为几何匹配器的质量。
- 固定前 8 名时，局部 DINOv2 找回 887 张，全图找回 724 张，自研投影找回 670 张，SuperPoint 和 DISK 分别为 156 和 83 张。融合共找回 1,041 张。单独移除 RGB 分块、局部 DINOv2、自研投影分别少找回 152、79、5 张，单独移除 SuperPoint 或 DISK 总数不变。尚不能确认两种稀疏特征的独立收益。

## 完整扫描与真实误报

| 查询组 | v0.5.5 找回 / 误报 | v0.6 找回 / 误报 | F1 变化 |
|---|---:|---:|---:|
| 历史混合裁剪 800 张 | 587 / 39 | 632 / 27 | 82.33% → 86.63% |
| 历史真实 94 张 | 93 / 14 | 92 / 1 | 92.54% → 98.40% |
| 转传开发 A | 48 / 11 | 48 / 2 | 89.72% → 97.96% |
| 转传开发 B | 48 / 13 | 48 / 1 | 88.07% → 98.97% |
| 转传最终复验 | 48 / 8 | 48 / 1 | 92.31% → 98.97% |

历史混合图库只增加候选时可找回 654 对、误报 39 对。收紧复核后减少 12 对误报，但少找回 22 对。历史真实组额外漏掉一张截图。新模式保留完全相同的文件。投影面积达到 30% 时要求灰度与细节相关均不低于 0.90。若存在面积为原图 80%–120% 且两项相关均至少 0.985 的近乎相同整图，其他大面积候选也需达到 0.965。允许多个真实匹配。缺少配准证据时保留旋转命中和旧评分至少 0.80 的匹配。

转传数据来自 Phan 等人 ICASSP 2019 的 [V-SMUD](https://loki.disi.unitn.it/~rvsmud/)。归档按 FB 目录顺序取第 49–120、121–192、193–264 张及对应转传版本。A 为 FB-FL-TW，B 和最终复验为 FB-TW-FB。每组 600 张图库图、48 张转传副本和 120 张无对应查询，其中 24 张为图库外的转传图，其余为花卉和纹理干扰图。三组各自使用不同来源，干扰图取自万张图库未配对部分。B 组 7 对同源图像素未变。A、B 和历史组参与策略开发。核对竞争候选的规则在 B 组观察到连拍误报后引入，最终复验使用新的来源，像素未变的副本为零。最终组只扩展候选时误报仍为 8 对，细节和回退阈值筛选后降至 1 对，竞争候选筛选未进一步改变本组结果。

最终组 F1 差值的 [95% 区间](results/phase6/intervals.csv) 为 +1.96 至 +12.00 个百分点，按固定图库下的查询配对重采样 2,000 次。样本量和分享路径有限。不能直接外推到其他平台、设备或所有截图。

## Mac 复现

Apple M5、16 GB。MPS 上 DINOv2 提取 135.27 秒，SuperPoint 与 DISK 合计 190.47 秒。读取缓存后五路特征排序进程用时 19.06 秒，峰值常驻内存约 3.27 GiB。另行运行的 RGB 分块检索约 39.5 秒，扩展池几何核对约 189.35 秒。部分工作并发执行，以上分项不代表完整扫描总时间。开发 B 和最终复验均用两版程序各实扫 768 张，零跳过，输出配对与记录一致。

先按[上一阶段](PHASE55.md)准备 data/p5 和 data/p55 图库、缓存及权重。从项目根目录运行，使用空的 data/p6。下例假设原压缩包位于项目目录外。对照从旧版解压目录加载，已有历史组缓存沿用旧版。重训不会覆盖打包的网络参数。

```sh
export TORCH_HOME="$PWD/data/p4/torch"
p="$PWD/data/p6"
mkdir -p "$p/frozen"
unzip ../DataLeak-AI-v0.5.5.zip -d "$p/frozen"
old="$p/frozen/DataLeak-AI-v0.5.5"
python -m research.phase6.prepare "$p" data/p5 data/p55
python -m research.phase6.train data/p5 "$p/train"
python -m research.phase6.dino "$p"
python -m research.phase6.points "$p"
python -m research.phase6.rank "$p"
PYTHONPATH="$old/src" python "$old/research/phase4/keypoints.py" "$p/images" "$p/kp"
bash research/phase6/retrieve55.sh "$p" "$old"
python -m research.phase6.verify "$p"
python -m research.phase6.replay "$p" data/p55
python -m research.phase6.field "$p"
python -m research.phase6.field "$p" --confirm
python -m research.phase6.field "$p" --holdout
for name in social confirm holdout; do
  bash research/phase6/control.sh "$p/$name" "$old"
  for step in dino points rank verify; do
    python -m "research.phase6.$step" "$p/$name"
  done
done
python -m research.phase6.audit "$p" data/p5
python -m research.phase6.evaluate "$p" data/p55 "$old/src/dataleak/generalize.json" reports/phase6
python -m research.phase6.report
```

最后一条命令使用随包统计重建公开看板。照片与外部权重不随包分发。在图片内容和顺序与原记录一致时，可运行 `python -m research.phase6.report --photos data/p6 --output ../private.html` 创建本地案例页。
