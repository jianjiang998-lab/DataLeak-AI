# 第 22 阶段 · 弱纹理与重复图案核验

[交互报告](../docs/localization.html) · [场景分组](results/phase22/scenes/verified.csv) · [逐对记录](results/phase22/scenes/pairs.csv) · [区间](results/phase22/scenes/summary.json)

只对 native 模式启用。复用第 21 阶段的九点定位指标和 0.10% 至 0.20% 面积档。v0.19.5 运行 shear，后两个版本运行 native。

|数据和指标|v0.19.5|v0.21.0|v0.22.0|
|---|---:|---:|---:|
|场景组来源正确 / 240|43|73|73|
|场景组定位正确 / 240|42|71|71|
|场景组错误来源 / 同源错位|1 / 1|2 / 2|2 / 2|
|[花卉](results/phase22/flowers/verified.csv)定位正确 / 240|69|81|81|
|花卉错误来源 / 同源错位|1 / 1|1 / 1|0 / 0|
|[宠物](results/phase22/pets/verified.csv)定位正确 / 180|29|53|53|
|宠物错误来源 / 同源错位|1 / 1|1 / 2|0 / 0|

## 解释

花卉和宠物参与规则开发，末列是对第 21 和 21.5 阶段输出的回放。共去掉两个错误来源和三个同源错位，因此仅计正确来源时也会损失三对。新场景组的三个版本均在相同 21,040 对候选上运行完整扫描，后两版的核验前记录一致。缓存复扫复用 480 张查询，逐对结果一致。场景组新增 29 个正确定位，定位召回增加 12.08 个百分点，配对重采样 95% 区间为 7.92 至 16.67 个百分点。新规则在这组没有改变输出，不能据开发集推断误报普遍下降。场景组两个错误来源中有一个来自库外查询，另一个来自库内查询。

对 soft 分支中细节分低于 0.16 的匹配，检查颜色残差和两个方向的重复峰。其他分支只复核细节分低于 0.90 的 tiny 匹配。分区支持不足时，结合残差、平移重复度和局部得分的集中程度作判断。阈值与分支见 [guard.py](../src/dataleak/guard.py)。剪除后不自动递补，仍须检查原图。

## 场景压力测试

复用第 17 阶段来源，重新模拟 216 个转传、144 个截图、120 个翻拍来源的极端裁剪，图库 800 张。每组一半来源在库、一半不在库。每组一半取首个合格窗口，另一半从三个窗口取亮度标准差最小者。跳过中心标准差低于 1 的 115 个近常量窗口。早期试跑的纯色查询按像素颜色去重后有 3 种，其中一种重复 9 次。单独以 v0.22.0 在相同图库测试这三种颜色，没有返回匹配，未并入指标。场景数据是旧来源上的新变换，不能当作新收集的真实裁剪。

## 复现

准备 [第 17 阶段](PHASE17.md) 与 [第 21 阶段](PHASE21.md) 工作目录。V195 和 V21 指向保留源码包中的 src。使用 v0.22.0 环境运行以下命令。

```sh
P="$B/p22"
python -m research.phase22.prepare "$P" "$B"
PYTHONPATH="$V195" TRACE="$P/base.json" python -m research.phase21.observe "$P/test/images" --encoder shear --out "$P/base"
PYTHONPATH="$V21" TRACE="$P/ref.json" python -m research.phase21.record "$P/test/images" --encoder native --out "$P/ref"
TRACE="$P/new.json" python -m research.phase21.record "$P/test/images" --encoder native --cache-dir "$P/cache" --out "$P/new"
python -m dataleak.cli "$P/test/images" --encoder native --cache-dir "$P/cache" --out "$P/warm"
python -m research.phase22.evaluate "$B"
python -m research.phase21.report
```
