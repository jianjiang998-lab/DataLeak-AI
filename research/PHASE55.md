# 第 5.5 阶段 · 几何校正与真实样本验证

[交互看板](../docs/geometry.html) · [全部成绩](results/phase55/scores.csv) · [逐对记录](results/phase55/pairs.csv) · [区间估计](results/phase55/intervals.csv) · [真实样本来源与摘要](results/phase55/sources.json) · [训练记录](results/phase55/fit.json)

## 如何使用

双击 Mac 启动器「扫描图片.command」，选择「实验 · 几何校正与局部匹配」。也可运行 `dataleak /path/to/dataset --encoder rectify --out reports/geometry01`。依赖、权重及缓存位置沿用[第 4.5 阶段](PHASE45.md)的 LightGlue 完整版。报告可筛选「几何校正新增」，绿色轮廓是右图边界在左图上的投影。复核导出保留匹配方式、内点数、细节相关和变换矩阵。矩阵从左图映到右图，使用方向校正后、长边最多 512 像素的工作图坐标。原图不会被改写。

v0.5.0 的 `generalize-angle` 为对照。源码归档 SHA-256 为 `f00ea3f53585603c1aeda2e2179d844e29fdf1f572f985ecaaab8226d6dd681d`。对照保留原评分网络、0.225 阈值和四角度搜索。新版保留其全部命中，只对未命中的原始候选追加核对，不能撤销旧误报。需要减少人工复核量时，可继续选用旧模式。

## 结论

| 测试 | 方法 | 找回 | 误报 | 精确率 | 召回率 | F1 |
|---|---|---:|---:|---:|---:|---:|
| 首轮三套独立图库 | v0.5 | 746 / 1,200 | 66 | 91.87% | 62.17% | 74.16% |
| 首轮三套独立图库 | v0.5.5 | 868 / 1,200 | 68 | 92.74% | 72.33% | 81.27% |
| 新来源混合图库 | v0.5 | 491 / 800 | 38 | 92.82% | 61.38% | 73.89% |
| 新来源混合图库 | v0.5.5 | 587 / 800 | 39 | 93.77% | 73.38% | 82.33% |
| 真实样本及干扰图 | v0.5 | 92 / 94 | 12 | 88.46% | 97.87% | 92.93% |
| 真实样本及干扰图 | v0.5.5 | 93 / 94 | 14 | 86.92% | 98.94% | 92.54% |

首轮使用 [Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)、[DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/) 和 [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) 三个图库，各含 600 张图库图、400 张副本、120 张无对应查询。宠物集从归档的前 800 个有效 JPEG 条目抽样，类别未均衡。首轮结果用于决定合并传统和学习式两条匹配路径。

随后换用未参与首轮的花卉、纹理照片，混合建库。1,200 张图库图与 1,040 张查询形成 1,248,000 个可能配对。按来源编号判定图片对，未召回候选也计漏检。2,000 次查询级配对重采样中，F1 增量为 8.44 个百分点，95% 区间为 +6.87 至 +10.24。区间以固定图库和已训练模型为条件。混合图库复验检验了新来源和更大索引，但仍沿用两种已见的图像分布及同一套编辑程序。

| 混合图库变换 | v0.5 找回 | v0.5.5 找回 |
|---|---:|---:|
| 仿射 | 89 / 200 | 127 / 200 |
| 透视 | 162 / 200 | 178 / 200 |
| 仿射、透视、调色、三次压缩 | 60 / 200 | 95 / 200 |
| 三次 JPEG 压缩 | 180 / 200 | 187 / 200 |
| 仅保留 2%–5% 面积，跨变换合计 | 220 / 400 | 269 / 400 |
| 仅保留 5%–10% 面积，跨变换合计 | 271 / 400 | 318 / 400 |

所有合成副本先随机裁剪，放大到原尺寸。四类编辑各半取两个面积段，取整会产生微小边界差异。仿射包含 9°–32° 正负旋转、剪切和单轴缩放。透视随机扰动四个角点，每个维度最多 11.5%。边缘使用反射填充。前两组 JPEG 质量为 55，后两组依次为 83、57、37，每次重新解码。混合复验的 213 对漏检中，144 对未进入几何候选池，69 对进入后未通过验证。后续优先改善检索覆盖率。

## 真实样本

真实样本单独建库，94 张参照图外加 506 张花卉和纹理干扰图、94 张对应查询、120 张无对应查询。每张参照与查询的解码 RGB 均不同。所有样本均来自公开页面或研究数据，不涉及私人账号或用户相册。

- **网页截图**。在未登录的 Chrome 会话访问 [NASA on The Commons](https://www.flickr.com/photos/nasacommons/)，保留 1120 × 850 网页视口内的导航、正文和图片，以实际渲染的 Flickr JPEG 作参照。截图保存为 JPEG 92。23 个帖子有一个主图加载超时，纳入 22 个。找回数从 20 提高到 21。此组只覆盖一个账号的桌面网页。
- **屏幕翻拍**。使用 Yu 等人 ECCV 2022 的 [UHDM](https://xinyu-andy.github.io/uhdm-page/) 在[固定镜像](https://huggingface.co/datasets/leegwang/uhdm/tree/9b06328be55fbc609c6bb1d60ddc3fdab179c4b2)的测试对 0000–0023，使用随数据提供的参考图和真实摩尔纹图。两版都找回 24 对。已配准样本不能代表自由角度翻拍。
- **多平台转传**。使用 Phan 等人 ICASSP 2019 的 [V-SMUD](https://loki.disi.unitn.it/~rvsmud/) 归档中 FB 目录前 48 张 JPEG，与 FB-TW-FB 的同名文件配对。参照图已经经过 Facebook。两版均找回 48 对，同一查询匹配到其他编号的误报从 5 增至 7。43 对 JPEG 量化表不同。平台转传次数不等同于已证实的重编码次数。可控的三次重编码另列在合成组。

无对应查询另产生 7 对误报，两版相同。不同照片即使是同场景连拍也计为不同来源。真实组 F1 变化为 −0.39 个百分点，95% 区间为 −1.95 至 +1.19。尚无证据支持真实流量总体精度提升。部分来源可能出现在底座模型预训练中。

[来源检查](results/phase55/audit.json)比较 EXIF 方向校正后的原图 RGB 字节。首轮与复验曾各抽到一张内容完全相同的 DTD 图片，编号 1281 和 1311。冻结方法后以同一排列的下一张图替换复验中的 1311，重新建库并从头提取。最终 4,320 个新来源互不重复，与之前 10,009 个唯一来源无完全相同的原图。此检查不能排除近重复。

## 局部对应点学习与消融

取第 5 阶段 augment 图库的 360 张 COCO 原图。按文件名排序，前 300 张训练，后 60 张开发，均在旧开发池内。利用已知变换标注投影误差小于 4 像素的点对，另配错源图。逻辑回归学习 8 个特征，包括描述子相似度、比率、正反向差距、互为近邻、尺度与邻近匹配的几何支持。训练 57,532 个点对，其中正例 13,528 个。开发集 11,520 个点对，平均精度 AP 为 0.9966，单用距离比率排序为 0.9787。点对 AP 不能替代整图查重结果。

图库与查询分别最多取 768、384 个 RootSIFT 关键点，每对图保留前 96 个候选对应。传统路径使用互为近邻和距离比率小于 0.8。学习式路径使用概率至少 0.35。两条路径分别用 RANSAC 估计仿射和单应矩阵，检查内点数、分布、退化与有效重叠。把图库图映射到查询坐标，要求灰度相关至少 0.74，细节相关至少 0.43。实扫时传统路径通过即可跳过学习式路径，研究脚本跑全量用于消融。

| 混合图库，在 v0.5 基础上追加 | 找回 | 误报 | F1 |
|---|---:|---:|---:|
| 仅仿射，两种匹配 | 555 | 39 | 79.63% |
| 仅透视，两种匹配 | 582 | 39 | 81.91% |
| 仅传统匹配，两种校正 | 585 | 39 | 82.16% |
| 仅学习式匹配，两种校正 | 584 | 39 | 82.08% |
| 两种匹配与两种校正 | 587 | 39 | 82.33% |

传统路径基础上加入学习式匹配多找回 2 对，F1 增量区间为 0 至 +0.42 个百分点，独立收益有限。Mac M5、16 GB，MPS 运行编码和 LightGlue，CPU 完成点对训练、几何估计和像素核对。冻结版本和新版分别实扫 814 张真实场景测试图片，零跳过，104 对和 107 对结果都与各自离线记录逐对一致。并发任务影响耗时，未作速度对比。

## 复现

用 Python 3.12 在根目录执行。先按[第 5 阶段](PHASE5.md)准备依赖、旧数据目录和权重。复用 data/p5 的原始压缩包。首次运行用空的 data/p55，确保 Chrome 已安装。下载脚本按固定字节范围和摘要读取两套公开数据。截图以实时页面为准，页面变化可能影响结果。可对照随包 sources.json 的哈希，页面失效时应记录缺失。源码包不含第三方照片、截图和外部模型。

```sh
export TORCH_HOME="$PWD/data/p4/torch"
python -m pip install playwright
mkdir -p data/p55
curl -fL -r 0-99999999 https://thor.robots.ox.ac.uk/pets/images.tar.gz -o data/p55/pets.tar.gz
python -m research.phase55.download data/p55
python -m research.phase55.capture data/p55/social
python -m research.phase55.train data/p5 data/p55/model
cmp data/p55/model/correspondence.json src/dataleak/correspondence.json
for g in flowers textures pets; do
  python -m research.phase55.prepare "$g" data/p55 data/p5
done
python -m research.phase55.real data/p55 data/p5
python -m research.phase55.mixed data/p55 data/p5
python -m research.phase55.audit data/p4 data/p45 data/p5 data/p55
for g in flowers textures pets field mixed; do
  bash research/phase5/extract.sh "data/p55/$g" mps
  python -m research.phase5.angles "data/p55/$g"
  python -m research.phase55.match "data/p55/$g"
done
python -m research.phase55.evaluate data/p55 src/dataleak/generalize.json reports/phase55
python -m research.phase55.report
```

训练导出的参数保存在 data/p55/model，扫描和消融使用随包参数。同一环境能逐字节复现，跨平台浮点差异可能影响 cmp。复跑数据在 reports/phase55，最后一行从随包的 research/results/phase55 记录重建无照片看板。仅在图片和顺序一致时，可用 `python -m research.phase55.report --photos data/p55 --output ../review.html` 生成本地缩略图复核页。
