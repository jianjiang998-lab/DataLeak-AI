# 第 15 阶段 · 低对比度补报实验

[逐组数据](results/phase15/verified.csv) · [配对](results/phase15/pairs.csv) · [区间及候选数](results/phase15/summary.json)

在第 14.5 阶段独立裁剪组中，最小面积档有 18 个真值通过窗口定位后未进入细化检查。部分窗口的灰度和轮廓一致性很高，但细节对比度不足 1。第 15 阶段将这批历史数据转为开发用途，为 `footprint` 设计仅对尚无匹配的查询启用的补报规则。限定对比度在 (0.25, 1]，同时要求灰度、细节和外缘相似度至少为 0.94、0.38 和 0.85。经过透视微调、颜色残差和多尺度细节核验，每个来源保留一个位置，首位须领先至少 0.12。新增结果均归入额外核对组。

## 独立验证

在 2,000 张图库上分别执行冻结的 v0.14.5 和试验版 v0.15.0。查询来自此前未参与裁剪测试的 600 个历史图库来源，300 个有原图，300 个无原图。真值由来源编号决定，不因图像近似重新标注。

- 原有 171 对匹配及证据全部保留。两版的候选数均为 21,247。
- 正确匹配从 169 增至 172，误报从 2 增至 3。4 个补报中仅 3 个正确。极小裁剪从 36/100 提高到 38/100，同时多报 1 对。复扫时 600 个查询全部复用。
- 配对重采样的召回增量 95% 区间为 0 至 2.33 个百分点。双侧精确检验 p = 0.25。该分支不适合自动剔除样本，仅作为研究对照。

## 复现

按[第 14.5 阶段](PHASE145.md)准备历史数据。以下 V145 指向已解压的 v0.14.5 的 src。用 v0.15.0 运行新版扫描，工作目录需全新。

```sh
export P="$B/p15"
python -m research.phase15.prepare "$P" "$B"
PYTHONPATH="$V145" TRACE="$P/baseline.json" python -m research.phase145.observe "$P/test/images" --encoder footprint --out "$P/baseline"
for name in new warm; do
  python -m dataleak.cli "$P/test/images" --encoder footprint --cache-dir "$P/cache" --out "$P/$name"
done
python -m research.phase15.evaluate "$P"
```
