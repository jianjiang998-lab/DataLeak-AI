# 第 8.5 阶段 · 极端裁剪检索与误报过滤

[切换裁剪范围查看结果](../docs/micro.html) · [逐对结果](results/phase85/pairs.csv) · [训练记录](results/phase85/fit.json) · [候选召回](results/phase85/retrieval.csv) · [消融](results/phase85/verified.csv)

## 使用

在 Mac 上双击「扫描图片.command」，选择「实验 · 极端裁剪检索」。把较完整的来源图放在 train，查询图放在 test。新模式保留精确重复，可能过滤有歧义的多来源和低对比度匹配。需要检查所有旧结果时可在另一目录运行原版 priority。两种模式均可单独使用本地缓存。

```sh
python -m pip install ".[local]"
dataleak /path/to/dataset --encoder micro --download --out reports/micro
dataleak /path/to/dataset --encoder priority --out reports/control
```

首次准备 DINOv2 需要下载，已有本地权重时可省略 `--download`。新描述器的权重随安装包提供。缓存目录必须位于数据集之外，具体隐私和失效规则见[第 8 阶段](PHASE8.md)。

## 固定图库与盲测

第 6 阶段的 10,000 张图库保持顺序。开发和测试各有 624 个新查询。每组 480 个正例、144 个同类无来源干扰，Flowers 102 与 DTD 平分，每个来源只生成一个查询。候选构建、几何校正和推理不读取来源标注。按来源排除历史查询，核对 RGB 像素摘要。不同来源仍可能是重复纹理、同一花朵或邻近拍摄，表中按原始文件来源判断。

在原图上一次裁剪并放大，按指定面积范围均匀采样，像素取整可能越过边界。随后施加仿射、透视、复合变换或多次 JPEG 压缩，各 120 个正例和 36 个干扰。开发集用于筛选规则，测试集只用于报告。两版均计算所有输出，包括额外核对列表。

|目标保留面积|进入候选 v0.8 → v0.8.5|验证找回 v0.8 → v0.8.5|误报对数|
|---|---:|---:|---:|
|0.25%–0.75%|44 → 107 / 160|11 → 63 / 160|3 → 0|
|0.8%–2%|98 → 112 / 160|53 → 74 / 160|4 → 3|
|2%–5%|132 → 139 / 160|96 → 105 / 160|4 → 2|
|合计|274 → 358 / 480|160 → 242 / 480|11 → 5|

召回率 33.33% → 50.42%，精确率 93.57% → 97.98%。按查询配对并按有无来源分层做 3,000 次 bootstrap，召回差的 95% 区间为 +13.54 至 +20.63 个百分点，精确率差为 +1.40 至 +7.87 个百分点。144 个无来源查询中，触发误报的从 3 张降至 1 张，差值区间上界仍为 0。[区间数据](results/phase85/intervals.json)

候选数从 8,630 增至 12,984，对旧通道的 8,630 对仍进行特征点几何配准。额外的窗口使用光度对齐。候选总预算增加约 50%，下面另设相同窗口数的对照。复合变换依然困难，120 个来源只有 60 个进入候选，26 个通过核验。极小裁剪保留的纹理不足时可能无法辨认来源。

## 自研描述器与消融

- 用 360 张 COCO 来源图，前 300 张产生 96,000 对局部窗口，后 60 张产生 19,200 对验证窗口。模拟子像素偏移、缩放、角度、透视、颜色与噪声。4×4 RGB 经局部对比度归一化后，经过 48 → 96 → 48 的两层网络和 L2 归一化。9,360 个参数，用批内跨来源负样本和双向交叉熵训练 24 轮。按验证集前 8 命中选择第 22 轮。1,600 次验证查询的前 8 命中率为 75.56%，原始描述器为 66.06%。
- 扫描时用 72、56、44、34、26、20 六个网格和 0°、±22° 三个方向，按图库图片取最佳位置，选前 8 张。万张测试图库中单通道前 8 命中从未经训练的同尺度 RGB 的 251/480 提至 285/480。
- 先过滤竞争差距较大、光度证据较弱的结果。对于覆盖原图较多且相关性未达到 0.96 的配准结果，要求投影区域与原图的交集至少占两者较小面积的 90%。对仍未匹配的查询尝试仿射对齐及局部单应性校正。使用多频段灰度相关性和颜色残差复核，重复尺度只算一个来源，得分过近时放弃补回。
- 另训一个 384 → 160 → 64 的 DINOv2 局部投影，以 2,400 个裁剪训练、480 个验证。万张图库前 8 命中只有 80/480，低于旧的多点投票描述器 99/480。该试验同时改变了池化和训练策略，无法单独归因，未接入扫描器。[日志](results/phase85/token_fit.json)

|测试集配置|找回 / 480|误报对数|
|---|---:|---:|
|旧版 priority 全部|160|11|
|仅对旧版过滤|153|4|
|新增学习窗口，沿用旧对齐判定|218|16|
|相同新网格与验证器，使用未训练 RGB|230|7|
|完整 micro|242|5|
|仅看 micro 常规列表|235|3|

过滤可能丢掉正确来源。两种完整模式的常规列表分别产生 3 个误报，主要变化是常规列表多找回 82 张。若需保留所有弱匹配供人工判断，继续用 priority 作对照。

## 真实场景

每组图库为 1,000 张，包含来自旧图库的独立干扰。FB 参照图已经过平台处理，转传链路无法确认每一步是否重编码。FB 系列来自第 5.5 阶段使用的 V-SMUD 转传数据，UHDM 为数据集提供的屏幕翻拍与参考图。下载时核对分段摘要、压缩条目和 CRC。截图在退出登录的 Chrome 里采集，四个公开 Flickr 账号各 24 张，窗口从 930×1050 到 1440×900，含窄版和宽版。按网页图像框对中心区域校验相关性，替换一个不合格页面。扫描器只收到打乱命名的照片与截图。第三方照片、浏览器数据及外部模型不随包提供。页面内容可能变更。[截图来源 ID](phase85/posts.json) · [分组结果](results/phase85/real.csv)

|分组|查询 / 有来源|v0.8 正确 / 误报|v0.8.5 正确 / 误报|
|---|---:|---:|---:|
|转传与翻拍开发组|288 / 192|190 / 1|190 / 0|
|四个账号的网页截图|96 / 64|62 / 0|62 / 0|
|转传与翻拍独立复验|216 / 108|98 / 2|98 / 2|

开发组用于检查相似场景过滤。独立复验包括 28 张 FB-FL-TW 转传、188 张翻拍，各留出一半原图。两例误报是 UHDM 0209 与 0239 双向交叉匹配，查询同时找到了各自正确的参考图。按来源编号计错。独立真实数据没有证明误报改善。开发组与截图组的 384 条缓存复扫均未重新编码，匹配及证据逐对相同。

在同一台 Mac 上，两版各扫描一遍相同的 10,624 张图片，均无跳过。v0.8 为 343.51 秒，v0.8.5 为 341.84 秒。各自输出与离线评估逐对一致。运行时还有其他本机实验，不能将这一次的时间差解释为提速。[命令行核对记录](results/phase85/cli.csv)

### 复现流程

在项目根目录运行。先按第 5、5.5、6、6.5、7、7.5 阶段生成相应数据和历史来源表。以下示例假设它们位于同一工作目录下的 p5、p55、p6、p65、p7、p75 中。需安装本项目的 local 依赖，并准备 DINOv2 权重。浏览器采集另需 Playwright 与 Chrome。报告中的运行时间用 Mac 的 /usr/bin/time -l 采集，可能受并行任务影响。

```sh
export B=/path/to/work
export W="$B/p85"
export OLD=/path/to/unpacked/DataLeak-AI-v0.8.0/src
mkdir -p "$W"
python -m research.phase85.prepare "$W" "$B"
python -m research.phase85.train "$B/p5" "$W"
python -m research.phase85.token "$B" "$W"
PYTHONPATH="$OLD" python -m research.phase85.control "$W" "$B/p6"
python -m research.phase85.project "$B" "$W"
python -m research.phase85.search "$W" "$B/p6"
python -m research.phase85.evaluate "$W" "$B/p6"
python -m research.phase65.full "$W/test" "$B/p6" "$W/full"
PYTHONPATH="$OLD" /usr/bin/time -l python -m dataleak.cli "$W/full" --encoder priority --out "$W/full80" > "$W/full80.log" 2>&1
/usr/bin/time -l python -m dataleak.cli "$W/full" --encoder micro --out "$W/full-scan" > "$W/full.log" 2>&1
python -m research.phase85.reconcile "$W" "$B/p6"
python -m research.phase85.real "$W" "$B/p6"
python -m research.phase85.screens "$W" "$B/p6" --fetch
python -m research.phase85.real "$W" "$B/p6" --confirm
python -m research.phase85.sources "$B" "$W"
for name in real screens confirm
do
    PYTHONPATH="$OLD" python -m dataleak.cli "$W/$name/images" --encoder priority --out "$W/${name}80"
    python -m dataleak.cli "$W/$name/images" --encoder micro --out "$W/${name}85" --cache-dir "$W/cache"
    if [ "$name" != confirm ]
    then
        python -m dataleak.cli "$W/$name/images" --encoder micro --out "$W/${name}85-warm" --cache-dir "$W/cache"
    fi
done
python -m research.phase85.evaluate "$W" "$B/p6" --real real screens confirm
python -m research.phase85.report
```

复现对照时从冻结目录加载扫描器，实验驱动代码来自当前项目。训练命令将权重写到工作目录。检索使用发行包中冻结的 micro.npz，重新训练后如要替换它，请在项目副本中进行并使用独立结果目录。MPS 和 CPU 的排序在分数接近时可能存在差异。冻结源码包的 SHA-256 为 `d600e4eed52c4182324462049ebd37a8de604e072119007a5e79dfe22c26c6ce`。
