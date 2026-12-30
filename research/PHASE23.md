# 第 23 与 23.5 阶段 · 补查未入围的原图

[交互对照](../docs/localization.html) · [COCO 分组](results/phase235/coco/verified.csv) · [逐对核对](results/phase235/coco/pairs.csv) · [配对区间](results/phase235/coco/summary.json)

## 先固定补查数量

在原有候选经过局部核验后，尚未命中的查询在 192 × 192 缩略图上搜索所有 6 × 6 窗口。将四个角度和两种错切组合，按相关性及颜色、对比度差异筛选新来源。排除已试过的来源，按得分从高到低补查。候选交给原图尺度核验，保留首轮其他来源的分数参与竞争。遇到已命中的查询不再补查。最后运行弱纹理检查。输出中 alignment.supplemental 标记额外命中，离线报告支持单独筛选。

下表重放同一批记录，列出正确定位数量。每组图库有 800 张图。这三组参与过预算选择。区域指标沿用[第 21 阶段](PHASE21.md)，来源与位置都正确才计入。

|开发组|v0.19.5|不补查|1 张|3 张|5 张|10 张|
|---|---:|---:|---:|---:|---:|---:|
|[花卉](results/phase23/flowers/verified.csv) / 240|69|81|91|94|100|101|
|[宠物](results/phase23/pets/verified.csv) / 180|29|53|72|77|78|79|
|[场景](results/phase23/scenes/verified.csv) / 240|42|71|83|87|90|91|

选用 5 张。相对不补查，多找到 63 个正确区域，错误来源仍为 2 对，宠物新增 1 个同源错位。10 张再增加 3 个正确区域，同时新增 1 对场景错误来源。场景回放以 v0.22.0 已过滤的输出决定待查集合，该组过滤未改变输出。上述各档都是目标面积，取整会影响实际面积。花卉有 2 张、宠物有 4 张查询略超出 0.10% 至 0.20% 的范围。

## 实际像素面积验证

COCO 使用第 4 阶段库外负样本池中的原图，查询变换为新生成。对照准备脚本中的历史集合按来源和像素去重。这些原图曾作负样本。先取整到像素，再要求裁剪宽高乘积与原图面积之比落在各档左闭右开区间，随后施加复合变换。每档有 80 个库内和 80 个库外来源。

|方法|候选对|正确来源入围|正确来源|正确位置 / 240|错误来源|同源错位|
|---|---:|---:|---:|---:|---:|---:|
|v0.19.5|21,986|127|72|67|0|5|
|去掉补查|21,986|127|98|92|0|6|
|v0.23.5|23,896|157|122|115|0|7|

首尾在相同数据上实际扫描，中间一行移除补查结果。逐对重放与缓存复扫均一致。新增 48 个正确定位，配对重采样 95% 区间为增加 15.00 至 25.42 个百分点。0.10% 至 0.13% 档定位正确 10 → 29 / 80。仍有 83 张正确来源未入围。没有观察到错误来源，同源错位有增加。该测试只覆盖程序生成的裁剪。

## 复现

在 v0.23.5 运行。准备 [第 22 阶段数据](PHASE22.md)及[早期 COCO 数据](PHASE4.md)。V195 指向保留版本的 src。

```sh
python -m research.phase23.dense "$B" mps p21 p215 p22
python -m research.phase23.evaluate "$B"
P="$B/p235"
python -m research.phase235.prepare "$P" "$B"
PYTHONPATH="$V195" TRACE="$P/base.json" python -m research.phase21.observe "$P/test/images" --encoder shear --out "$P/base"
TRACE="$P/new.json" python -m research.phase21.record "$P/test/images" --encoder native --out "$P/new" --cache-dir "$P/cache"
python -m dataleak.cli "$P/test/images" --encoder native --out "$P/warm" --cache-dir "$P/cache"
python -m research.phase235.evaluate "$P"
python -m research.phase235.examples "$P" COCO "$P/check.html"
python -m research.phase21.report
```
