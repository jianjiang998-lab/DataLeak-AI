# 第 6.5 阶段 · 候选排序和截图定位

[交互结果](../docs/efficiency.html) · [逐条新查询](results/phase65/queries.csv) · [固定名次消融](results/phase65/budgets.csv) · [真实样本配对](results/phase65/pairs.csv) · [万张实扫](results/phase65/full_pairs.csv)

## 使用方式

Mac 上选择「实验 · 候选排序与截图定位」。命令行用 `dataleak /path/to/images --encoder efficient --out reports/efficient01`。需安装 `.[local]`，首次获取 DINOv2 权重可加 `--download`。排序器和局部投影随包提供。此模式不加载 CLIP、SuperPoint、DISK 或 LightGlue。默认模式和 `retrieve` 保持原样，v0.6.0 的源码包 SHA-256 为 `4ef2e775a6359eadf21f12e5a7bd8840660ff7321053add15544dcf799bc49e1`。

最多 12,000 张输入。按 train、val、test 的顺序两两处理，左侧作图库、右侧作查询。若截图出现在图库侧，或同一查询对应多个来源，可能漏检。完全相同的文件始终保留。其余配对须通过几何验证或截图定位。此模式不沿用旧版的旋转搜索和评分回退，后两者对部分特定编辑仍有价值。

## 排序实验

在第 6 阶段的万张图库上，DINOv2 全图、局部 token、自研投影和 RGB 分块分别取前 32 名。取并集后，每路提供分数、与首位的差、归一化位置、倒数排名、对数排名和分差范围，再加入命中的路数。使用历史混合与真实组查询训练 25 → 32 → 12 → 1 的 MLP，112,958 对中有 827 对标注同源。训练 20 轮。沿用固定图库，新查询的原图可能作为过往训练的负候选出现。评分只用于排序，未做概率校准。

根据上一阶段样本选定规则。首位评分高于 0.60 时验证前 2 对，其他查询验证前 12 对。在参加开发的 1,694 张查询上，原有并集候选找回 1,073 个来源，需验证 20,659 对。动态排序找回 1,077 个来源，需验证 14,038 对。

### 新查询复验

沿用同一图库，选择未出现在第 6 阶段查询中的 600 个来源，包含花卉 384 张、纹理 216 张。每个面积档 200 张，每档平均分配至仿射、透视、复合、多次压缩四组。最小档先随机裁切约 40% 面积并恢复尺寸，再保留 2%–5%，二次插值也会影响图像质量。另加 80 张图库外宠物照片。实际面积受像素取整影响。图库和新旧查询共 12,374 张，解码像素摘要无重复。

| 保留面积 | v0.6 候选 / 验证 | v0.6.5 候选 / 验证 |
|---|---:|---:|
| 约 0.8%–2% | 75 / 29 | 76 / 30 |
| 2%–5% | 137 / 100 | 139 / 99 |
| 5%–10% | 182 / 161 | 182 / 161 |
| 合计 | 394 / 290 | 397 / 290 |

两组对候选并集共用一次配准，再分别筛选。候选从 8,321 对降至 5,620 对，减少 32.5%，误报从 12 对降至 7 对。按 600 张正查询配对重采样 5,000 次，候选召回差值的 95% 区间为 −1.67 至 +2.67 个百分点，验证召回差值为 −1.50 至 +1.50 个百分点。当前结果支持减少核验次数，无法确认召回率改善。固定前 8 名时为 5,440 对、命中 388 个来源，固定前 12 名时为 8,160 对、命中 405 个来源。误报按来源 ID 计算，相似画面仍需逐对复核。

另用新模式从原文件实扫 10,680 张，零跳过，命中 290 对，误报 7 对，漏检 310 对。Apple M5、16 GB，MPS，墙钟时间 250.52 秒，进程峰值常驻内存约 3.99 GiB，DINOv2 提取用时 95.00 秒。期间另有实验运行。万张对照仅比较候选与几何环节，未测旧版完整扫描加速倍数。

## 截图与转传

查询图中单一灰度的平坦像素超过 7% 时，尝试将全图检索的前三名按原比例嵌入查询图。在两级分辨率上搜索位置和尺寸，检查局部对比度、灰度相关至少 0.96、细节相关至少 0.80。网页坐标只用于事后评估。定位框可在扫描报告中放大。

| 完整扫描 | v0.6 命中 / 误报 | v0.6.5 命中 / 误报 |
|---|---:|---:|
| 新网页截图，24 对 | 23 / 4 | 24 / 0 |
| 历史真实样本，94 对 | 92 / 1 | 94 / 1 |
| 历史转传复验，48 对 | 48 / 1 | 48 / 0 |

新样本使用 [NASA HQ](https://www.flickr.com/photos/nasahqphoto/) 与 [ESA](https://www.flickr.com/photos/europeanspaceagency/) 各 16 个公开网页，Chrome 未登录，1120 × 850。每账号 12 张保留原图，另 4 张只放入查询侧。图库另有 576 张干扰图，查询另有 112 张无关照片。24 个定位框的平均交并比为 98.76%，最低 97.04%。只有两个账号和一种桌面布局，零误报不能外推到其他平台。历史样本有开发复用。完整模式同时改变了候选、回退和验证方式，无法将效果归因于单一模块。

## 复现

先按[第 6 阶段](PHASE6.md)准备图库、特征缓存和旧版权重。网页与外部数据不随源码分发，网页内容可能随时间变化。重训参数写至实验目录，扫描默认用随包冻结的参数。数据顺序和缓存应一致，空目录起步。

```sh
p="$PWD/data/p65"
o="$PWD/data/p6"
mkdir -p "$p/frozen"
unzip ../DataLeak-AI-v0.6.0.zip -d "$p/frozen"
python -m research.phase65.train "$o" "$p"
python -m research.phase65.capture "$p"
python -m research.phase65.prepare "$p" "$o" data/p55/pets
python -m research.phase6.dino "$p/probe"
python -m research.phase6.points "$p/probe"
python -m research.phase65.probe "$p/probe" "$o"
PYTHONPATH="$p/frozen/DataLeak-AI-v0.6.0/src" python -m dataleak.cli "$p/screens/images" --encoder retrieve --out "$p/control-scan"
dataleak "$p/screens/images" --encoder efficient --out "$p/live"
dataleak data/p55/field/images --encoder efficient --out "$p/field"
dataleak "$o/holdout/images" --encoder efficient --out "$p/resend"
python -m research.phase65.full "$p/probe" "$o" "$p/full"
dataleak "$p/full" --encoder efficient --out "$p/full-scan"
python -m research.phase65.evaluate "$p" "$o" data/p55 reports/phase65
python -m research.phase65.report
```

最后一条命令从随包结果重建交互页面。新计算的统计保存在 reports/phase65，可与 research/results/phase65 比较。
