# 研究记录与进阶模式

[DataLeak AI](../README.md) · [中文](../README.zh-CN.md) · [Research index](index.html)

## v0.25.5 高分辨率局部定位

安装本地视觉依赖后，运行 `dataleak "/path/to/dataset" --encoder native --download --out reports/native01`。Mac 启动器中选择「实验 · 高分辨率局部定位」。针对剩余面积 0.10% 至 0.20% 的模拟编辑，在原有候选中细化位置。新增结果需人工核对。[交互对照](localization.html) · [验证与限制](../research/PHASE21.md)

最新版增加相邻位置核验。新场景组正确定位 19 → 41 / 120，仍有 2 对错误来源和 1 对同源错位。[完整扫描及限制](../research/PHASE25.md)

对未命中的查询，全库补查最多 5 个新来源。COCO 实际面积组正确定位从 67 升至 115 / 240，同源错位从 5 增至 7 对。[补查与实际面积验证](../research/PHASE23.md)

[空间核验](../research/PHASE24.md)在单独的 COCO 压力测试中定位正确 150 / 360，错误来源 2 对。

native 增加弱纹理核验。对照 v0.19.5，场景组正确定位从 42 增至 71 / 240，错误来源从 1 增至 2 对。[压力测试](../research/PHASE22.md)

v0.19.5 按原图分组处理局部窗口，减少重复解码。[性能验证](../research/PHASE195.md) · [真实场景对照](../research/PHASE17.md)

## v0.18.0 错切校正检索

安装本地视觉依赖后，运行 `dataleak "/path/to/dataset" --encoder shear --download --out reports/shear01`。Mac 启动器可选「实验 · 错切校正检索」。未匹配的查询最多重试 12 个来源，补报列入额外核对。合成编辑组在 288 个正样本中多找回 14 个，候选量增加 12.9%。请逐对复核。[交互对照](scale.html) · [协议](../research/PHASE18.md) · [误报审计](../research/PHASE19.md)

## v0.16.0 多角度重试

使用 `--encoder footprint` 可在原有候选中重新对齐。新增匹配进入额外核对组。[交互对照](scale.html) · [复现与限制](../research/PHASE16.md)

[v0.15.5 严格版](../research/PHASE155.md) 在新一轮测试中少找回 3 张，误报未减少。

v0.15.0 是低对比度补报实验版。新增 3 个正确匹配和 1 对误报，需人工复核。[实验说明](../research/PHASE15.md)

## v0.14.5 原图尺度核验

使用 `python -m pip install ".[local]"` 后，运行 `dataleak "/path/to/dataset" --encoder footprint --download --out reports/footprint01`。首次准备 DINOv2 后可去掉 `--download`。Mac 启动器中选择「实验 · 原图尺度核验」。此模式按裁剪覆盖的实际像素数复核图块，补充匹配仍需人工确认。[对照与限制](../research/PHASE145.md)

## v0.12.0 局部一致性核验

运行 `dataleak "/path/to/dataset" --encoder consensus --download --out reports/consensus01`。先按下文安装本地视觉依赖，或从 Mac 启动器选择「实验 · 局部一致性核验」。它会复用截图定位和联合检索，对齐后再比较边缘和颜色分块。新增结果放入额外核对组。仍会漏检或误报，请勿自动删除原图。

[分组比较与消融实验](verification.html) · [实验和复现](../research/PHASE12.md)

## v0.11.5 截图与局部复核

安装下节的本地视觉依赖后，运行 `dataleak "/path/to/dataset" --encoder precise --download --out reports/precise01`。该模式针对带纯色边框的网页截图增加照片定位，在局部核验中补充高分候选。请复核全部结果，特别是额外核对组。[独立测试与局限](../research/PHASE115.md)

## v0.11.0 联合排序与极端裁剪

[交互对照](joint.html) · [实验与复现](../research/PHASE11.md) · [早期离线排序研究](../research/PHASE10.md)

使用 `python -m pip install ".[local]"` 安装本地视觉依赖，再运行 `dataleak "/path/to/dataset" --encoder joint --download --out reports/joint01`。首次准备好 DINOv2 后可以去掉 `--download`。也可在 Mac 启动器里选择联合排序。可选的 `--cache-dir` 目录须在图库之外。默认模式不变。

联合模式对尚未找到来源的查询追加两种局部描述器、联合排序与更细的窗口搜索，耗时会增加。复核时请同时查看额外核对组。排序分数只用来比较候选，不能当作同源概率。

## v0.9.5 窗口检索提速

继续用 `robust` 或 `micro`。新版本跳过已经匹配的查询，只存储每张图得分最高的方向。离线报告可按检索方式筛选。[配对计时和复现](../research/PHASE95.md)

## v0.9 复合裁剪与色偏

[切换测试集查看结果](robust.html) · [第 9 阶段复现说明](../research/PHASE9.md)

使用 Mac 启动器的「实验 · 复合裁剪与色偏检索」或 `dataleak /path/to/dataset --encoder robust --download --out reports/robust`。安装 `.[local]` 后使用，可添加 `--cache-dir`。先查找普通和极小裁剪，再对未匹配的查询补查颜色变化。

新的复合变换组从 116 提至 170 / 480，误报均为 5 对。回到上一阶段的测试集，v0.8、v0.8.5、v0.9 分别找回 160、242、289 张。保留约 0.25%–0.75% 面积的子组分别找回 11、63、77 / 160。

## v0.8.5 极端裁剪检索

[交互结果](micro.html) · [训练、消融与复现](../research/PHASE85.md)

在 Mac 启动器选择「实验 · 极端裁剪检索」，或用 `dataleak /path/to/dataset --encoder micro --download --out reports/micro`。安装 `.[local]` 后使用。新模式会过滤部分歧义结果，原来的 `priority` 保留作对照。

万张图库的 624 张模拟裁剪测试中，正确找回从 160 提至 242 / 480，误报从 11 对降至 5 对。目标面积仅 0.25%–0.75% 时，从 11 提至 63 / 160。候选量增加约 50%，仍会漏掉大部分复合变换。

## v0.8 增量复扫

在 Mac 上选择「复扫 · 误报分层（本地缓存）」。首次使用需安装局部匹配依赖并准备 DINOv2 权重。命令行可用同一个缓存目录运行两次，第二次扫描会重新读取源文件并检查内容变化。

```sh
python -m pip install ".[local]"
dataleak "/path/to/dataset" --encoder priority --cache-dir .cache-local --download --out reports/first
dataleak "/path/to/dataset" --encoder priority --cache-dir .cache-local --out reports/recheck
```

缓存目录须位于数据集外。缓存包含局部特征与核验结果，请按原始数据的敏感程度保管。省略 `--cache-dir` 即不启用持久缓存。[复扫实验与数据](../research/PHASE8.md)

| 目标 | 模式 | 注意事项 |
|---|---|---|
| 无外部权重的基础检查 | `classic` | 默认命令行模式 |
| 低开销候选排序、截图定位 | `efficient` | 截图宜放在查询侧 |
| 极小裁剪 | `tiny` | 核验量和误报可能增加 |
| 按证据分组复核 | `priority` | 需检查额外核对列表，真匹配也可能进入该组 |
| 研究 SuperPoint、DISK 和 DINOv2 | `retrieve` | 按[第 6 阶段](../research/PHASE6.md)配置外部权重 |

<details>
<summary>历次实验和保留的旧版模式</summary>

## v0.7.5 同类干扰与分层复核

[交互结果](priority.html) · [安装与复现](../research/PHASE75.md)

双击「扫描图片.command」选择「实验 · 误报分层复核」，或用 `--encoder priority`。独立复验中的 960 张查询有 768 张缺少原图，完整列表 109 对命中、33 对误报，常规列表 103 对命中、12 对误报。另 6 对真匹配位于“需要额外核对”列表。所有配对仍可查看和导出。

## v0.7 极小裁剪搜索

[交互结果](tiny.html) · [使用与复现](../research/PHASE7.md)

双击「扫描图片.command」选择「实验 · 极小裁剪搜索」，或用 `--encoder tiny`。新查询复验中，仅保留约 0.8%–2% 面积时找回 82/200，旧版为 42/200。全组 600 张裁剪的找回数从 316 提高到 379，误报由 6 对增至 11 对。可在报告中放大来源区域，逐对核对相似场景。

## v0.6.5 候选排序与截图定位

[交互结果](efficiency.html) · [安装与复现](../research/PHASE65.md)

双击「扫描图片.command」选择「实验 · 候选排序与截图定位」，或用 `--encoder efficient`。仅需 DINOv2 外部权重。在万张图库的新查询上，几何核验减少 32.5%，两种策略均找回 290/600。极小裁剪仍容易漏检。新截图组 24 张有原图的查询全部定位，另有 8 张缺少来源的截图和 112 张无关照片，本组未发现误报。

## v0.6 万张图库与密集局部检索

[交互结果](retrieval.html) · [模型安装与复现](../research/PHASE6.md)

双击「扫描图片.command」选择「实验 · 密集局部检索」，或使用 `--encoder retrieve`。需额外配置 SuperPoint 和 DISK 权重。保留 `rectify` 作为 v0.5.5 对照。万张图库的候选召回从 66.38% 提高到 82.92%，核对量增加约 65%。另一次完整转传复验中两版均找回 48 对，误报由 8 对降到 1 对。建议逐对检查相似场景和大幅裁剪图。

## v0.5.5 几何校正与真实样本验证

[交互对照](geometry.html) · [实验、来源与复现](../research/PHASE55.md)

双击「扫描图片.command」选择「实验 · 几何校正与局部匹配」，或使用 `--encoder rectify`。沿用 [LightGlue 安装方式](../research/PHASE45.md)，旧版对照为 `generalize-angle`。混合图库的 800 张合成裁剪副本中，新版多找回 96 张，增加 1 对误报。94 张真实网页截图、翻拍与转传副本中，多找回 1 张截图，增加 2 对误报。建议在扫描报告中筛选「几何校正新增」逐对复核。

## v0.5 跨数据集泛化与极端裁剪

[交互结果](transfer.html) · [训练、消融与复现](../research/PHASE5.md)

双击「扫描图片.command」选择「实验 · 跨域评分」或「实验 · 跨域评分和旋转搜索」。命令行分别用 `--encoder generalize` 和 `--encoder generalize-angle`，均需配置 LightGlue。在花卉和纹理两套新图库的 600 张合成裁剪副本上，加入旋转搜索后找回 477 张，v0.4.5 LightGlue 找回 461 张，两者各误报 44 对。保留旧版两个模式供对照。

## v0.4.5 自适应特征融合

[查看极端裁剪实验](adaptive.html) · [训练、安装与复现](../research/PHASE45.md)

双击「扫描图片.command」，选择「实验 · 自适应轻量版」或「实验 · 自适应 LightGlue」。建议从轻量版开始。命令行使用 `--encoder adaptive` 或 `--encoder adaptive-glue`。旧版 `hybrid` 仍可单独运行。

## v0.4 复合变换匹配

[查看交互对照报告](generalization.html) · [实验方法与复现](../research/PHASE4.md) · [分项数据](../research/results/phase4/edits.csv)

双击「扫描图片.command」，选择「实验 · 复合变换匹配」。报告的「几何新增」会列出 RootSIFT 新找回的配对，并显示符合相同几何变换的点数。对照组请选择「实验 · 局部裁剪匹配」。旧版结果全部保留，扫描器不会删除原图。LightGlue 在研究脚本中单独运行，日常扫描不需要它。

本轮使用 7,138 张图片，v0.4 找回 1,613/2,029 对，误报 39 对。v0.3.5 找回 539 对，误报 30 对。只剩 5% 至 10% 面积的裁剪仍然困难，召回率为 36%。不同阶段的图库和编辑程度不同，请在同一实验内对比。

在新环境中按下文建立虚拟环境，从项目根目录运行以下命令。模型已缓存时去掉 `--download`。

```sh
python -m pip install ".[local]"
dataleak "/path/to/dataset" --encoder hybrid --download --out reports/hybrid01
```

## v0.3.5 局部裁剪匹配

[打开交互对照报告](local.html) · [算法与复现步骤](../research/LOCAL.md) · [逐对漏检记录](../research/results/phase35/misses.csv)

双击「扫描图片.command」，选择「实验 · 局部裁剪匹配」。在离线报告中筛选「局部新增」，查看绿色定位框，点击「放大匹配区域」对照局部细节。原来的「实验 · 融合查重」仍可单独运行。两个模式都保留传统查重结果，局部模式还会保留融合模式的全部配对，包括误报。

在 250 对新的大幅方形裁剪图上，找回数量从 55 对提升到 238 对。四类合计找回 936/1,000 对，比 v0.3 多找回 629 对，误报由 30 对增至 33 对。主要提升来自局部定位和图像细节比对。测试使用 96 像素的 STL-10 原图和程序生成的裁剪图，真实数据仍需人工复核。

本机环境已配置。新环境中先按下文建立虚拟环境，再在项目根目录运行以下命令。已有权重时去掉 `--download`。

```sh
python -m pip install ".[local]"
dataleak "/path/to/dataset" --encoder local --download --out reports/crops01
```

## v0.3 融合查重

[打开第三阶段交互实验报告](fusion.html) · [实验设计和复现步骤](../research/FUSION.md) · [原始结果](../research/results/phase3/scores.csv)

本机已配置模型。双击「扫描图片.command」，选择数据集后点「实验 · 融合查重」。启动器默认保留原有的照片模式。新模式先用传统方法查重，再用 DINOv2、CLIP 和灰度结构从两边各找八个近邻。分类器根据相似度和与其他候选的分差判断哪些图片值得复核。点击报告里的「与其他候选的分差」可以展开查看。分数不是泄漏概率。

在 3,600 张 STL-10 图片上，融合模型找回了 800 对中的 770 对，误报 48 对。大幅裁剪只找回 100 对中的 21 对。测试图片只有 32 或 96 像素见方，全部衍生图由程序生成。对大量连拍、同一原图有多份副本、极小文件夹等情况仍需人工核验。

若在新环境中使用，请先按照下文创建虚拟环境，在项目根目录安装视觉依赖。首次允许下载两个权重，已有权重时去掉 `--download`。

```sh
python -m pip install ".[vision]"
dataleak "/path/to/dataset" --encoder fusion --download --out reports/fusion01
```

融合模式采用随包提供的固定分类器，两个余弦阈值选项仅用于旧版视觉模式。

</details>

## v0.2 本地视觉模型

按下方命令安装依赖和模型后使用。双击启动器后，先选择含有数据集划分的目录，再选择模式。下表中的基础视觉模式保留传统配对。研究模式会重新筛选近似匹配，文件完全相同的配对始终保留。报告里的「模型新增」筛选项只显示深度学习额外找到的候选。

| 启动器模式 | 适用场景 | 新增候选所需余弦相似度 |
|---|---|---|
| 照片 · DINOv2 | 本次自然图像实验表现最好，建议先试 | DINOv2 ≥ 0.746 |
| 照片 · DINOv2 + CLIP | 需要两种特征共同支持 | DINOv2 ≥ 0.746 且 CLIP ≥ 0.875 |
| 照片 · CLIP | 独立查看 CLIP 贡献 | CLIP ≥ 0.950 |
| 通用 · 严格双模型 | 仅补充高相似度候选 | 两者均 ≥ 0.980 |
| 快速 · 传统查重 | 手写数字、无需模型的基础检查 | 不运行视觉模型 |

照片预设由少量 CIFAR-10 图像校准。换到其他数据集时，请先小规模验证。相似物体、同一类别的不同实例都可能误报。检测结果不会自动修改数据集。

首次在其他机器上配置时，先完成上面的基础安装，再按需下载两个模型。权重合计约 693 MB，放在项目下的 `.models/`，不会提交到 GitHub。

```sh
python -m pip install ".[vision]"
dataleak "/path/to/dataset" --encoder both --dino-min 0.746 --clip-min 0.875 --download --out reports/dual
```

之后去掉 `--download` 就可以离线运行。命令行省略 `--encoder` 时使用传统查重，未指定的模型阈值为 0.98。自动选择设备时优先使用 Apple MPS，其次为 CUDA 和 CPU。内存紧张时可传入 `--batch-size 4`，也可用 `--device cpu`。本机批量大小 16 已经跑通。

## 如何读报告

- 「完全相同」表示文件摘要一致。「待复核」表示算法找到了相似证据。形状相似的不同对象可能误报，重复的数字、标志和模板尤其需要人工判断。
- 查看原图，选择「确认同源」或「不同来源」。相关系数不能当成概率。复核结果保存在当前页面内，刷新或关闭前请点击「导出复核清单」。
- 导出的 review.json 中，suggested_exclusions 只包含完全相同或已确认配对的低优先级图片，按 test、val、train 的顺序优先保留。相同文件只列一次。工具不会改动图片。若存在连锁配对，请整体检查来源关系，并复核各类别的数量。
- 发现跨集合副本后，应先固定评估集，再清理训练数据并重新训练。若同一人、同一视频或同一拍摄序列有多张图，还需要按来源编号分组。本工具无法从图片证明身份或来源。
- reports 里的 HTML 含缩略图，JSON 含相对路径。请勿把私人数据报告一并上传到公开仓库。

## 当前能力与边界

传统检查使用文件摘要、感知哈希和灰度相关性，检查镜像、近似 ±10° 旋转与中心裁剪。只比较不同集合，无法可靠识别任意角度、严重遮挡或不同视角。支持 JPEG、PNG、WebP、BMP、TIFF，多帧文件只读取第一帧。忽略符号链接和不支持的扩展名。超过 4000 万像素的图片会跳过。传统及较早模式最多输入 10,000 张，包含 `native` 在内的检索模式最多输入 12,000 张。扫描至多输出 5,000 对。

## 实验复现

```sh
python -m pip install -c research/constraints.txt ".[research,test]"
python -m pytest -q
python research/experiment.py --out reports/replication
```

[实验记录](../research/PROTOCOL.md)说明了开发集与复测集如何分离，以及为什么要保留第三组图片作为对照。查重实验基于手写数字，不能直接推断真实照片的识别效果。

[视觉实验记录](../research/VISION.md)包含复现实验的完整命令。[全部评测数据](../research/results/vision.csv)与[本机用时](../research/results/speed.csv)可直接查看。新一组 CIFAR-10 验证中，传统方法找回 80 对，加入 DINOv2 后找回 108 对，启用分别校准的双模型后找回 104 对。两种照片扩展各误报 1 对。这个实验只覆盖 32 × 32 小图与六种构造变换。
